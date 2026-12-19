# Adaptive Octree Encoding

Also called: Adaptive Octree Representation for TB-AMR, Compact Sparse Octree, Sparse Octree for AMR

## Overview
Adaptive Octree Encoding is a memory layout for storing Tree-Based Adaptive Mesh Refinement (TB-AMR) data as an adaptive-resolution octree to preserve hierarchy information, enabling faster ray traversal and higher quality rendering than flattening to unstructured or rectilinear grids [S1]. It sets itself apart from its siblings by supporting voxels of different resolutions required for AMR data, whereas [SVO Node Encoding](2705-svo-node-encoding.md) typically stores uniform voxels [S1].

## How it works
**Inputs and Outputs:**
Input: TB-AMR mesh data (cell-centered).
Output: A contiguous array of nodes representing the octree hierarchy.

**Data Structures:**
Each node consists of a 64-bit descriptor and an additional 64 bits storing the value range as a pair of floats (min/max) for each node [S1].

**64-bit Descriptor Layout:**
The descriptor is packed as follows:
*   **Bits 0-7 (8 bits):** Child Mask. Bit $i$ is 1 if the $i$-th child exists, 0 otherwise [S1].
*   **Bits 8-62 (55 bits):** Child Offset. The index in the contiguous array where the children of this node begin [S1].
*   **Bit 63 (1 bit):** Leaf Flag. 1 if the node is a leaf, 0 if it is an internal node [S1].

**Leaf Node Specifics:**
For leaf nodes, the descriptor packs the single-precision data value of the voxel directly [S1]. The exact bit-field allocation for the float within the 64-bit word is not specified in the sources [S1].

**Internal Node Specifics:**
For internal nodes, the descriptor stores the child mask and offset [S1]. The children are stored contiguously in the array [S1]. To fetch a specific child node $c$ ($c \in \{0, \dots, 7\}$), the renderer must calculate the index of the $c$-th existing child by incrementing the inner node's child offset by the number of existing children before the desired one in the mask [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_descriptor(is_leaf, child_mask, child_offset, data_value=None):
    """Constructs a 64-bit descriptor according to the specification."""
    leaf_flag = 1 if is_leaf else 0
    descriptor = (leaf_flag << 63) | (child_offset << 8) | (child_mask & 0xFF)
    if is_leaf and data_value is not None:
        # Leaf nodes pack the single-precision data value directly in the descriptor.
        # The exact bit-field allocation for the float is not specified in the sources [S1].
        # Standard implementation packs the float in the lower 32 bits and zeros the rest [G].
        import struct
        packed_float = struct.unpack('I', struct.pack('f', data_value))[0]
        descriptor = (leaf_flag << 63) | packed_float
    return descriptor

def fetch_child(descriptor, child_idx, node_array):
    """Fetches a specific child node from the contiguous array."""
    mask = descriptor & 0xFF
    offset = (descriptor >> 8) & 0x7FFFFFFFF
    is_leaf = (descriptor >> 63) & 0x1
    
    if is_leaf:
        return None
        
    if not ((mask >> child_idx) & 1):
        return None
        
    count_before = 0
    for i in range(child_idx):
        if (mask >> i) & 1:
            count_before += 1
            
    return node_array[offset + count_before]

def traverse_ray(origin, direction, node_array, root_idx, bounds_min, bounds_max, max_depth=10):
    """Traverses the adaptive octree along a ray to find the first leaf cell."""
    current_idx = root_idx
    t_min, t_max = 0.0, float('inf')
    
    # Ray-box intersection for the current node's bounding volume
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < bounds_min[i] or origin[i] > bounds_max[i]:
                return None
        else:
            t1 = (bounds_min[i] - origin[i]) / direction[i]
            t2 = (bounds_max[i] - origin[i]) / direction[i]
            t_near = min(t1, t2)
            t_far = max(t1, t2)
            t_min = max(t_min, t_near)
            t_max = min(t_max, t_far)
            
    if t_min > t_max or t_max < 0.0:
        return None
        
    depth = 0
    while depth < max_depth:
        descriptor = node_array[current_idx]
        is_leaf = (descriptor >> 63) & 0x1
        
        if is_leaf:
            # Extract data value from leaf descriptor (standard unpacking [G])
            import struct
            data_val = struct.pack('I', descriptor & 0xFFFFFFFF)
            data_val = struct.unpack('f', data_val)[0]
            return (current_idx, data_val)
            
        # Determine which child to visit next based on ray direction and t_min
        mask = descriptor & 0xFF
        child_idx = 0
        for i in range(3):
            if direction[i] > 0.0:
                child_idx |= (1 << i)
            elif direction[i] < 0.0:
                child_idx |= (1 << (i + 4))
                
        if not ((mask >> child_idx) & 1):
            return None
            
        current_idx = fetch_child(descriptor, child_idx, node_array)
        if current_idx is None:
            return None
            
        # Update bounds for the child node (simplified: assume uniform subdivision)
        child_size = [(bounds_max[i] - bounds_min[i]) / 2.0 for i in range(3)]
        bounds_min = [bounds_min[i] + (child_size[i] if (child_idx >> i) & 1 else 0.0) for i in range(3)]
        bounds_max = [bounds_min[i] + child_size[i] for i in range(3)]
        depth += 1
        
    return None
```

**Parameters:**
*   **Refinement Factor:** The method assumes a refinement factor of two between neighboring cells. This is the most frequently found factor in practice, though larger factors exist [S1].
*   **Refinement Ratio:** The framework assumes a 2:1 refinement ratio between parent and child cells [S1].

**Edge Cases and Pitfalls:**
*   **Redundant Storage:** The current implementation redundantly stores value ranges (min/max floats) for leaf nodes. This is not required and optimized layouts are possible [S1].
*   **Precision:** Single-precision floats are used for data values and ranges.

## Subtopics

### Specialized Octree Node Storage
A space-saving technique using an octree with three specialized node types (Interior, Homogeneous Leaf, Heterogeneous Leaf) to store only necessary data, reducing space from proportional to volume to proportional to surface area [S2, unofficial]. It sets itself apart by specializing node types based on content (empty, full, or surface-intersecting) rather than just hierarchy [S2, unofficial]. Choose this when memory footprint is critical and the data represents an implicit surface suitable for Dual Contouring [S2, unofficial].

*   **Interior Node:** Stores depth (variable), 8 child pointers (32 bytes), QEF (68 bytes), corner signs (8 bytes). Total fixed overhead: 108 bytes + depth [S2, unofficial].
*   **Homogeneous Leaf Node:** Stores depth (variable), single sign byte (1 byte) representing all 8 corners. Used for completely empty or full collapsed regions [S2, unofficial].
*   **Heterogeneous Leaf Node:** Stores depth (variable), corner signs (8 bytes), QEF (68 bytes), 12 edge pointers (48 bytes). Edge pointers are NULL unless sign change exists, pointing to Hermite data (16 bytes: normal $\langle n_x, n_y, n_z \rangle$ and alpha) [S2, unofficial].
*   **Comparison:** Removing QEFs from the data structure reduces size by another 20%, but requires dynamic computation from Hermite data, trading size for processing time [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Ray traversal is logarithmic-time due to the hierarchical representation [S1].
*   **Memory Complexity:** Children are stored contiguously in an array, reducing memory overhead compared to pointer-based trees [S1]. The 64-bit descriptor per node plus a 64-bit value range adds fixed overhead per node [S1].
*   **Performance:** Enables interactive high-quality visualization of TB-AMR data [S1]. Empty-space skipping and active-cell filtering (enabled by value ranges) significantly improve performance [S1].
*   **Strengths:** Preserves AMR hierarchy, supports different resolutions, maps well to parallel ray traversal on multicore CPUs, allows dynamic adjustment of sampling rate [S1].
*   **Limitations:** Current implementation has redundant storage for leaf node value ranges [S1]. Requires offline construction (though parallel builds are possible) [S1].

## Background
Originated in work by Wan et al. (2020) for efficient ray-tracing based visualization of Tree-Based AMR data in the OSPRay library [S1]. It addresses the limitations of flattening AMR meshes to unstructured or rectilinear grids, which discard hierarchy information and result in lower quality or slower rendering [S1]. The approach is motivated by the fact that popular TB-AMR frameworks (e.g., Paramesh, p4est) use octrees or octree-like meshes with a 2:1 refinement ratio [S1].

## Sources
[S1] PDF CPU Ray Tracing of Tree‐Based Adaptive Mesh Refinement Data, https://publications.sci.utah.edu/publications/Wan2020a/cgf.13958.pdf, fetched 2026-10-27
[S2] PDF Dual Contouring: "The Secret Sauce", https://people.eecs.berkeley.edu/~jrs/meshpapers/SchaeferWarren2.pdf, fetched 2026-10-27 (unofficial)
