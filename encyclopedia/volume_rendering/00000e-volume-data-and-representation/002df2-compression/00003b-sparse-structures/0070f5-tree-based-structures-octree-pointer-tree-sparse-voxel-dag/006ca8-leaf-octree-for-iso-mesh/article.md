# Leaf Octree for Iso Mesh

Also called: leafoctree

## Overview
The Leaf Octree is a compact spatial data structure for storing iso-surface mesh elements (quads and points) within the leaf nodes of an octree [S1, unofficial]. It distinguishes itself from general volume rendering octrees by explicitly storing geometric primitives rather than scalar field values, and by packing node metadata into a single 32-bit word to minimize memory overhead [S1, unofficial].

## How it works
**Inputs and Outputs:**
The structure is built from a set of iso-surface primitives (points and quads) extracted from a scalar field or signed distance field [S1, unofficial]. The output is a hierarchical tree where internal nodes point to children or leaf nodes, and leaf nodes contain the compressed mesh data [S1, unofficial].

**Data Structures:**

1.  **Node Entry (`u32`):**
    Each node in the octree is represented by a 32-bit unsigned integer containing a 30-bit unsigned integer `idx`, a 1-bit boolean `isleaf`, and a 1-bit boolean `empty` [S1, unofficial]. The layout packs `idx` into bits 0–29, `isleaf` into bit 30, and `empty` into bit 31 [S1, unofficial]. In internal nodes, `idx` serves as an index into a children array [G]. In leaf nodes, it references mesh data or remains unused [G].

2.  **Quad Structure:**
    Represents a face on the iso-surface [S1, unofficial]. It consists of a 3-component signed char array `index[4]` for vertex indices, and a 32-bit unsigned integer `matindex` [S1, unofficial]. The notation `index[4]` denotes an array of four signed char elements storing vertex indices [S1, unofficial].

3.  **Point Structure (Iso Surface Octree variant):**
    Contains a `vec3f pos` field for the world position, a `u32 ownerlo` field for the low 32 bits of the parent leaf or collapsed point pointer, and an optional `u32 ownerhi` field for the high 32 bits if 64-bit pointers are used [S1, unofficial]. The lowest bit of `ownerlo` indicates whether the point is merged [S1, unofficial].

4.  **Node Structure (Iso Surface Octree variant):**
    Contains a union of `node *children` and `leafoctree<point> *leaf`, a `ref<rt::intersector> bvh`, a `vec3i org`, a 30-bit `level`, a 1-bit `isleaf`, a 1-bit `empty`, and a 32-bit `flag` [S1, unofficial].

**Algorithm Steps:**

1.  **Spatial Segmentation:** Divide the 3D domain into subgrids using the constant `SUBGRID = 16` [S1, unofficial].
2.  **Iso-surface Extraction:** Extract points and quads from the underlying scalar field within each subgrid [S1, unofficial].
3.  **Tree Construction:** Recursively subdivide the space. Mark `empty = 0` if a node contains geometry. Store mesh primitives in leaf nodes. Store children pointers in internal nodes [S1, unofficial].
4.  **Compression/Packing:** Pack `idx`, `isleaf`, and `empty` into a single `u32` node entry [S1, unofficial].
5.  **BVH Acceleration:** Attach a BVH intersector to leaf nodes in the Iso Surface Octree variant to accelerate ray tracing against the stored primitives [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Node packing: bits 0-29 = idx, bit 30 = isleaf, bit 31 = empty
def pack_node(idx: int, isleaf: bool, empty: bool) -> int:
    return (int(empty) << 31) | (int(isleaf) << 30) | (idx & 0x3FFFFFFF)

# Quad structure: 4 signed chars for vertex indices, 1 u32 for material index
class Quad:
    def __init__(self, indices: list[int], matindex: int):
        self.index = [indices[i] & 0xFF for i in range(4)]  # 4 signed chars
        self.matindex = matindex

# Point structure (Iso Surface Octree variant)
class Point:
    def __init__(self, pos: tuple[float, float, float], ownerlo: int, ownerhi: int | None = None, is_merged: bool = False):
        self.pos = pos
        self.ownerlo = ownerlo | (1 if is_merged else 0)
        self.ownerhi = ownerhi
```

**Parameters:**
*   `SUBGRID`: 16. Used for spatial segmentation of the domain [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Pointer Size:** The `ownerlo`/`ownerhi` structure in the Iso Surface Octree variant depends on pointer width. If 64-bit pointers are required, `ownerhi` must be provided [S1, unofficial].
*   **Merged Points:** The lowest bit of `ownerlo` is reserved for the merge flag. Implementers must ensure this bit is preserved when storing or retrieving pointers [S1, unofficial].
*   **Quad Indexing:** The source notation "3-component signed char array `index[4]`" is syntactically ambiguous but denotes an array of four signed char vertex indices [S1, unofficial].

## Subtopics

### Iso Surface Octree
An octree structure specifically for spatial segmentation used in iso-surface extraction [S1, unofficial]. It supports merged points and includes a BVH acceleration structure within leaf nodes for efficient ray tracing [S1, unofficial]. It differs from the basic Leaf Octree by explicitly storing point structures with owner pointers and BVH intersector references, making it more suitable for ray-traced rendering of iso-surfaces [S1, unofficial]. Choose this variant when ray tracing iso-surfaces is the primary rendering goal and BVH acceleration is needed [G].

## Operating characteristics
*   **Memory:** Highly compact due to 32-bit node packing and signed char vertex indices [S1, unofficial].
*   **Performance:** Ray tracing performance is accelerated by the optional BVH in leaf nodes [S1, unofficial]. Traversal is efficient due to the sparse nature of the octree [G].
*   **Strengths:** Low memory overhead, fast ray tracing for iso-surfaces, compact storage [S1, unofficial].
*   **Limitations:** Specific to iso-surface rendering; not a general-purpose volume rendering structure [G].

## Background
The Leaf Octree and its variants are described in the `mini.q` project by bsegovia [S1, unofficial]. The project focuses on efficient data structures for rendering [S1, unofficial].

## Sources
[S1] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
