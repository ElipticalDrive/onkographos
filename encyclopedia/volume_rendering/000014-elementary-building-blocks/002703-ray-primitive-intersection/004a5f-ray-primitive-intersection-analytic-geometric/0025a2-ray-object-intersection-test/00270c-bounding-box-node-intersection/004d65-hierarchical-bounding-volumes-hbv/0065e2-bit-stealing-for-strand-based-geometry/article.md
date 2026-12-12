# Bit-stealing for Strand-Based Geometry

Also called: Mixed Bounding Volume Strategy, Woop et al. mixed BVH

## Overview
Bit-stealing for strand-based geometry is a heterogeneous Bounding Volume Hierarchy (BVH) representation designed for hair and fur, which combines Axis-Aligned Bounding Boxes (AABBs) near the root for fast traversal with Oriented Bounding Boxes (OBBs) at deeper levels for tighter volume fits [S1]. It distinguishes itself from standard BVHs by using bit-field exploitation to encode node type, primitive counts, and offsets within a single 64-bit index, while leveraging a merged-parent quantization frame for OBB children to reduce memory footprint [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of Bezier segments representing hair/fur strands [S1].
*   **Output:** A BVH tree stored in a compact, bit-packed layout using indirect addressing [S1].

**Data Structures:**
The BVH is defined by the type `BVHm`, which supports three node variants: `AABBNode`, `OBBNode`, and `Leaf` [S1].

1.  **Index Layout (`I`):** A 64-bit unsigned integer (`u64`) serves as the node identifier [S1]. The bits are partitioned as follows [S1]:
    *   **Bits 0–1:** Node type discriminator [S1].
    *   **Bits 1–4:** Primitive count (`nprims`) for `Leaf` nodes; unused for interior nodes [S1].
    *   **Bits 5–63:** Offset. For `Leaf` nodes, this is the primitive offset into the primitive buffer [S1]. For interior nodes, this is the offset into the respective interior node buffer (AABBs or OBBs) [S1].

2.  **Node Variants:**
    *   **AABBNode:** Stores uncompressed 32-bit floating-point bounds (`low: f32x3x4`, `high: f32x3x4`) and four child pointers (`C: u64x4`) [S1].
    *   **OBBNode:** Stores a merged-parent bounding volume (`mlo: f32x3`, `mex: f32x3`), per-child quantized offsets (`qlo: u8x3x4`, `qhi: u8x3x4`), a shared quantized orientation matrix (`qo: i8x4x3`), and four child pointers (`C: u64x4`) [S1].
    *   **Leaf:** Stores a primitive count (`nprims: u4`) and an array of `BezierSegment` data [S1].

**Algorithm Steps:**
1.  **Construct Tree:** Build a BVH where the top levels use AABBs and deeper levels transition to OBBs [S1].
2.  **Encode Index:** For each node, compute the 64-bit index `I` by setting bits 0–1 to the node type code, bits 1–4 to the primitive count (if leaf), and bits 5–63 to the memory offset [S1].
3.  **Store Interior Nodes:** If `AABBNode`, store `low`, `high`, and `C` in the AABB indirect group [S1]. If `OBBNode`, store `mlo`, `mex`, `qlo`, `qhi`, `qo`, and `C` in the OBB indirect group [S1].
4.  **Store Primitives:** Store `BezierSegment` data in the primitive buffer, indexed by the leaf offset [S1].
5.  **Traverse:** Decode `I` to determine node type and offset [S1]. If `Leaf`, access primitives using the offset [S1]. If `AABBNode`, access bounds and children from the AABB buffer [S1]. If `OBBNode`, access merged bounds and quantized data from the OBB buffer [S1]. Dequantize child bounds using `mlo`, `mex`, `qlo`, `qhi`, and `qo` to perform intersection tests [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decode_index(I: int) -> dict:
    return {'type': I & 0x3, 'nprims': (I >> 1) & 0xF, 'offset': I >> 5}

def traverse(node_index: int, ray_origin: tuple, ray_direction: tuple, 
             prim_buf: list, aabb_buf: list, obb_buf: list) -> bool:
    info = decode_index(node_index)
    
    if info['type'] == 2: # LEAF_TYPE
        primitives = prim_buf[info['offset']:info['offset'] + info['nprims']]
        for prim in primitives:
            # Standard ray-Bezier intersection test [G]
            pass 
        return False
        
    elif info['type'] == 0: # AABB_TYPE
        aabb_data = aabb_buf[info['offset']]
        # Standard ray-AABB slab test [G]
        for i in range(3):
            if ray_origin[i] < aabb_data.low[i] or ray_origin[i] > aabb_data.high[i]:
                return False
        for child_idx in aabb_data.C:
            if traverse(child_idx, ray_origin, ray_direction, prim_buf, aabb_buf, obb_buf):
                return True
        return False
        
    elif info['type'] == 1: # OBB_TYPE
        obb_data = obb_buf[info['offset']]
        # Dequantize child bounds using merged parent frame
        # Note: Exact dequantization formulas are not provided in sources [S1]
        for i in range(4):
            child_low = dequantize(obb_data.mlo, obb_data.mex, obb_data.qlo[i], obb_data.qo)
            child_high = dequantize(obb_data.mlo, obb_data.mex, obb_data.qhi[i], obb_data.qo)
            # Standard ray-OBB intersection test [G]
            pass
        return False
    return False

def dequantize(mlo, mex, q, qo):
    # Standard dequantization logic [G]
    return [0.0, 0.0, 0.0]
```

**Parameters and Edge Cases:**
*   **Quantization:** OBB bounds are quantized to 8-bit integers (`u8`) relative to a merged parent frame [S1].
*   **Orientation:** The orientation matrix `qo` is quantized to 8-bit signed integers (`i8`) and shared among all four children of an OBB node [S1].
*   **Pitfall:** The specific dequantization functions for OBB bounds and orientation are not defined in the source specification [S1]. Implementers must derive these from Woop et al. [105, Sec 3.5] [S1].

## Operating characteristics
*   **Memory:** Reduces memory footprint by using quantized 8-bit offsets and shared orientation matrices for OBBs, compared to storing full 32-bit floats for every child bound [S1].
*   **Performance:** AABBs at the root provide fast, simple traversal, while OBBs at deeper levels offer tighter bounds for complex strand geometry, improving culling efficiency [S1].
*   **Complexity:** Not given in the sources.
*   **Strengths:** Compact representation for high-primitive-count hair/fur; flexible layout decoupling [S1].
*   **Limitations:** Requires complex dequantization logic for OBBs; bit-stealing requires careful index management [S1].

## Background
The method is based on the mixed bounding volume strategy from Woop et al. [105], which addresses the challenges of ray tracing hair and fur, such as high primitive counts and poor spatial coherence [S1]. It is implemented in the Scion language to demonstrate decoupling data layouts from BVH structures [S1].

## Sources
[S1] Decoupling Data Layouts from Bounding Volume Hierarchies, https://arxiv.org/pdf/2511.15028, fetched 2026-10-29
