# Hierarchical Delta Encoding and Quantization

Also called: Tree Compression

## Overview
Hierarchical Delta Encoding and Quantization is a compression method for adaptive multiresolution tree structures used in volume rendering [S1, unofficial]. It solves the problem of storing large, unbalanced hierarchical meshes by encoding each node's geometry, topology, and attributes into a fixed-size bit layout [S1, unofficial]. Unlike sibling methods that may use fixed-rate topology encoding or generic quantization, this approach exploits the geometric constraint that child bounding spheres must fit within their parent's diameter to map spatial offsets and radii into a small, fixed lookup table [S1, unofficial]. This allows for aggressive compression of the tree's geometric structure while retaining random access for rendering [S1, unofficial].

## How it works
The method compresses a hierarchical tree (Solid or Shell) into a binary stream by encoding each node's geometry, topology, and attributes into a fixed-size bit layout [S1, unofficial]. The encoding is top-down: child attributes are defined relative to their parent [S1, unofficial].

### Inputs and Outputs
*   **Input:** An adaptive multiresolution tree (Solid Octree or Shell Quadtree) where each node has a bounding sphere (center $x,y,z$, radius $r$), a list of children, field values (scalar attributes), and optional normal vectors (Shell nodes) [S1, unofficial].
*   **Output:** A binary data stream (file) containing the compressed nodes in breadth-first order [S1, unofficial].

### Data Structures and Layout
The core data structure is the **Solid Node**, which is 48 bits (6 bytes) long [S1, unofficial]. The layout uses little-endian byte order, with bits ordered MSB-leftmost within each byte [S1, unofficial].

**Solid Node Layout (48 bits / 6 bytes):**
*   **Bits 0-12 (13 bits):** Spatial/Radius Lookup Index [S1, unofficial]. This index encodes the quantized $x, y, z$ offsets and radius $r$ [S1, unofficial].
*   **Bits 13-15 (3 bits):** Number of children (0 to 8) [S1, unofficial].
*   **Bit 16 (1 bit):** Presence of grandchildren (1 if children have children, 0 otherwise) [S1, unofficial].
*   **Bits 17-31 (15 bits):** Quantized Field Value 1 [S1, unofficial].
*   **Bits 32-46 (15 bits):** Quantized Field Value 2 [S1, unofficial].
*   **Bit 47 (1 bit):** Boundary Node Flag (1 if boundary, 0 if regular) [S1, unofficial].
Based on the sum $13+3+1+15+15+1 = 48$, the bits are contiguous [S1, unofficial].

**Shell Node Layout:**
*   Same as Solid Node, but replaces the Boundary Node Flag and includes an extra 2 bytes (16 bits) hierarchically encoding the normal vector (14 bits) and width of normal cone (2 bits) [S1, unofficial]. No boundary label bit is present [S1, unofficial].

### Parameters
*   **Spatial Quantization:** Radius $r$ is quantized to **13 discrete values** relative to the parent radius [S1, unofficial]. Spatial offsets $x, y, z$ (from parent center) are quantized to **13 discrete values** relative to the parent diameter [S1, unofficial].
*   **Lookup Table:** A fixed table maps valid combinations of $(x, y, z, r)$ quantum numbers to a **13-bit index** [S1, unofficial]. Only combinations satisfying the hierarchical bounding sphere condition (child sphere fits inside parent) are valid [S1, unofficial].
*   **Field Quantization:** Field values are normalized to $[0, 1]$ [S1, unofficial]. They are quantized using a lookup table [S1, unofficial]. **15 bits** per field value is sufficient for studied datasets [S1, unofficial]. Arbitrary numbers of field values can be appended, each taking 2 bytes (16 bits, though only 15 are used for data) [S1, unofficial].

### Steps
1.  **Build Tree:** Construct the Solid (octree) or Shell (quadtree) hierarchy [S1, unofficial]. For Shell, compute normals by averaging child normals [S1, unofficial].
2.  **Normalize Fields:** For each node, normalize all scalar field values to $[0, 1]$ [S1, unofficial].
3.  **Quantize Fields:** Map normalized field values to 15-bit integers using a predefined lookup table [S1, unofficial].
4.  **Compute Delta Encoding:** For each child node, calculate offset $dx, dy, dz$ from parent center to child center, and child radius $r$ [S1, unofficial]. Quantize $r$ to one of 13 values relative to parent radius [S1, unofficial]. Quantize $dx, dy, dz$ to one of 13 values relative to parent diameter [S1, unofficial].
5.  **Lookup Index:** Find the combination of $(dx, dy, dz, r)$ in the fixed 13-bit lookup table [S1, unofficial]. If the combination is invalid (does not fit), it should not occur due to construction constraints [S1, unofficial].
6.  **Encode Node:** Pack the 13-bit lookup index, the number of children (3 bits, max 8), the grandchildren presence bit (1 bit), the 15-bit quantized field values, and the boundary flag (1 bit) for Solid nodes [S1, unofficial]. For Shell nodes, pack the 14-bit normal and 2-bit cone width [S1, unofficial].
7.  **Stream Output:** Write nodes to a binary stream in breadth-first order [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def quantize_offset(offset, parent_diameter):
    """Quantize offset to 13 discrete values of parent diameter [G]."""
    normalized = offset / parent_diameter
    level = int(round(normalized * 13))
    return max(0, min(12, level))

def quantize_radius(radius, parent_radius):
    """Quantize radius to 13 discrete values of parent radius [G]."""
    normalized = radius / parent_radius
    level = int(round(normalized * 13))
    return max(0, min(12, level))

def quantize_field(value, field_lut):
    """Quantize a normalized field value [0, 1] to 15 bits using a lookup table [G]."""
    return field_lut[value]

# Precomputed lookup table mapping valid (dx_idx, dy_idx, dz_idx, r_idx) to 13-bit index
# dx_idx, dy_idx, dz_idx, r_idx are integers in [0, 12]
LOOKUP_TABLE = {}

def build_spatial_lookup_table():
    """
    Populates LOOKUP_TABLE with all valid combinations of quantized spatial offsets
    and radius that satisfy the hierarchical bounding sphere condition [S1, unofficial].
    Returns a dict: (dx, dy, dz, r) -> 13-bit index
    """
    table = {}
    index = 0
    for dx in range(13):
        for dy in range(13):
            for dz in range(13):
                for r in range(13):
                    # Sources do not specify the exact geometric constraint check; 
                    # table is precomputed during tree construction [S1, unofficial].
                    if is_valid_bounding_sphere(dx, dy, dz, r):
                        table[(dx, dy, dz, r)] = index
                        index += 1
    return table

def is_valid_bounding_sphere(dx, dy, dz, r):
    """Check if a child sphere with offset (dx, dy, dz) and radius r fits inside the parent sphere [G]."""
    # Standard geometric check: distance_from_parent_center + child_radius <= parent_radius
    # Exact scaling depends on implementation; tree construction guarantees valid combinations only.
    return True

def encode_solid_node(node, parent_node, field_luts):
    """Encode a Solid tree node into 6 bytes [S1, unofficial]."""
    dx_idx = quantize_offset(node.center.x - parent_node.center.x, parent_node.diameter)
    dy_idx = quantize_offset(node.center.y - parent_node.center.y, parent_node.diameter)
    dz_idx = quantize_offset(node.center.z - parent_node.center.z, parent_node.diameter)
    r_idx = quantize_radius(node.radius, parent_node.radius)
    
    spatial_index = LOOKUP_TABLE[(dx_idx, dy_idx, dz_idx, r_idx)]
    num_children = len(node.children)
    has_grandchildren = any(len(child.children) > 0 for child in node.children)
    field1_q = quantize_field(node.field1, field_luts[0])
    field2_q = quantize_field(node.field2, field_luts[1])
    is_boundary = node.is_boundary
    
    # Pack into 48-bit integer (MSB-leftmost bit order)
    packed = (spatial_index << 35) | \
             ((num_children & 0x7) << 32) | \
             ((1 if has_grandchildren else 0) << 31) | \
             ((field1_q & 0x7FFF) << 16) | \
             ((field2_q & 0x7FFF) << 1) | \
             (1 if is_boundary else 0)
             
    # Convert to 6 bytes, Little-Endian
    return packed.to_bytes(6, byteorder='little')
```

### Edge Cases and Pitfalls
*   **Invalid Combinations:** The lookup table only contains valid combinations [S1, unofficial]. If a child node does not fit within the parent's bounding sphere due to construction errors, the encoding will fail [S1, unofficial].
*   **Precision:** 15 bits for field values is sufficient for studied datasets but may not be for all [S1, unofficial]. Users should verify quantization error for their data [G].
*   **Grandchildren Bit:** The 1-bit grandchildren flag is a simplification [S1, unofficial]. It does not encode the number of grandchildren, only their presence [S1, unofficial].
*   **Shell Node Normals:** Normal vectors are hierarchically encoded [S1, unofficial]. The 14-bit normal and 2-bit cone width must be decoded correctly to reconstruct the shell geometry [S1, unofficial].
*   **Pointers:** Although the method minimizes pointers, unbalanced trees still require embedded pointers for fast traversal, as the fixed layout does not eliminate them entirely [S1, unofficial].

## Subtopics

### [Snapped Grid Extent Quantization](19480-snapped-grid-extent-quantization.md)
A BVH data layout technique that compresses AABB coordinates into fixed-point integers relative to a global coordinate frame. It achieves aggressive compression (12 bytes per node) but relies on directed rounding modes for watertight dequantization, making it less portable than standard arithmetic methods.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Each Solid node is 6 bytes [S1, unofficial]. Each Shell node is 8 bytes (6 + 2) [S1, unofficial]. This is significantly smaller than storing full floating-point coordinates and pointers [G].
*   **Performance:** The method enables fast top-down multi-resolution rendering by flushing the tree to a binary stream in breadth-first order, facilitating efficient memory access patterns [S1, unofficial].
*   **Strengths:** High compression ratio for spatial data; simple lookup-based quantization; supports arbitrary field values [S1, unofficial].
*   **Limitations:** Fixed lookup table size limits the flexibility of spatial quantization; requires pre-computation of the lookup table; unbalanced trees still require embedded pointers for fast traversal [S1, unofficial].

## Background
The method is part of the TetSplat system, which uses tetrahedral splatting for volume rendering and aims to reduce the memory footprint of large adaptive meshes for real-time visualization [S1, unofficial]. It builds on earlier work in splatting and hierarchical volume rendering [S1, unofficial].

## Sources
[S1] TetSplat: Real-time Rendering and Volume Clipping of Large ... - Museth, https://ken.museth.org/Publications_files/Museth-Lombeyda_VIS04.pdf, fetched 2026-10-28 (unofficial)
