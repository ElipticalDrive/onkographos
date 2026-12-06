# Adaptive Octree Encoding

Also called: Adaptive Octree Representation for TB-AMR, Compact Sparse Octree, Sparse Octree for AMR

## Overview
Adaptive Octree Encoding is a memory layout for storing Tree-Based Adaptive Mesh Refinement (TB-AMR) data as an adaptive-resolution octree to preserve hierarchy information, enabling faster ray traversal and higher quality rendering than flattening to unstructured or rectilinear grids [S1]. It sets itself apart from its siblings by supporting voxels of different resolutions required for AMR data, whereas [SVO Node Encoding](2705-svo-node-encoding.md) typically stores uniform voxels [S1].

## How it works
**Inputs and Outputs:**
Input: TB-AMR mesh data (cell-centered).
Output: A contiguous array of nodes representing the octree hierarchy.

**Data Structures:**
The structure consists of two main components per node:
1.  **64-bit Descriptor:** Encodes the node type, existence of children, and offset to children.
2.  **Value Range (Optional/Implementation Dependent):** An additional 64 bits (two single-precision floats) storing the minimum and maximum data values for the node's domain. This enables empty-space skipping and active-cell filtering [S1].

**64-bit Descriptor Layout:**
The descriptor is packed as follows:
*   **Bits 0-7 (8 bits):** Child Mask. Bit $i$ is 1 if the $i$-th child exists, 0 otherwise.
*   **Bits 8-62 (55 bits):** Child Offset. The index in the contiguous array where the children of this node begin.
*   **Bit 63 (1 bit):** Leaf Flag. 1 if the node is a leaf, 0 if it is an internal node.

**Leaf Node Specifics:**
For leaf nodes, the descriptor packs the single-precision data value of the voxel directly. The sources do not specify the exact bit-field allocation for the float within the 64-bit word, only that it is packed directly [S1].

**Internal Node Specifics:**
For internal nodes, the descriptor stores the child mask and offset. The children are stored contiguously in the array. To fetch a specific child node $c$ (where $c \in \{0, \dots, 7\}$), the renderer must calculate the index of the $c$-th existing child. This is done by incrementing the inner node's `child_offset` by the number of existing children before the desired one in the mask [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fetch_child(node_descriptor, child_index, node_array):
    """
    Fetches a specific child node from the contiguous array.
    
    Args:
        node_descriptor (int): The 64-bit descriptor of the parent node.
        child_index (int): The index of the child to fetch (0-7).
        node_array (list): The contiguous array of all nodes.
        
    Returns:
        int: The index of the child node in node_array.
    """
    # Extract fields from 64-bit descriptor
    # Assuming little-endian bit packing as described:
    # Bits 0-7: Mask
    # Bits 8-62: Offset
    # Bit 63: Leaf Flag
    
    mask = node_descriptor & 0xFF
    offset = (node_descriptor >> 8) & 0x7FFFFFFFF
    is_leaf = (node_descriptor >> 63) & 0x1
    
    if is_leaf:
        raise ValueError("Cannot fetch child of a leaf node.")
    
    # Count existing children before the desired child_index
    # This requires iterating through the mask bits 0 to child_index-1
    count_before = 0
    for i in range(child_index):
        if (mask >> i) & 1:
            count_before += 1
            
    # Calculate the actual index in the array
    child_array_index = offset + count_before
    
    return node_array[child_array_index]

def build_descriptor(is_leaf, child_mask, child_offset, data_value=None):
    """
    Constructs a 64-bit descriptor.
    
    Args:
        is_leaf (bool): Whether the node is a leaf.
        child_mask (int): 8-bit integer representing child existence.
        child_offset (int): Offset to children in the array.
        data_value (float, optional): Single precision value for leaf nodes.
        
    Returns:
        int: The 64-bit descriptor.
    """
    if is_leaf:
        # Note: Exact bit-packing of float into 64-bit word is not specified in sources.
        # This is a placeholder for the implementation detail [G].
        # Typically, one might store the float in the lower 32 bits and mask/offset in upper,
        # or use a union. The source states it is "packed directly".
        # For the purpose of this implementation, we assume a standard layout where
        # the float occupies the lower 32 bits and the upper 32 bits store metadata,
        # but this contradicts the 8-bit mask/55-bit offset split for internal nodes.
        # Given the ambiguity, we return a placeholder structure or assume the 
        # descriptor format changes for leaves. 
        # However, the source implies a single 64-bit descriptor format.
        # We will assume the mask/offset fields are repurposed or zeroed for leaves,
        # and the float is stored in the remaining bits.
        # Since the exact layout for leaves is not given, we cannot implement this 
        # fully without guessing [G].
        return 0 # Placeholder
    else:
        leaf_flag = 1 if is_leaf else 0
        descriptor = (leaf_flag << 63) | (child_offset << 8) | (child_mask & 0xFF)
        return descriptor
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
*   **Memory Complexity:** Children are stored contiguously in an array, reducing memory overhead compared to pointer-based trees [S1]. The 64-bit descriptor per node plus optional 64-bit value range adds fixed overhead per node [S1].
*   **Performance:** Enables interactive high-quality visualization of TB-AMR data [S1]. Empty-space skipping and active-cell filtering (enabled by value ranges) significantly improve performance [S1].
*   **Strengths:** Preserves AMR hierarchy, supports different resolutions, maps well to parallel ray traversal on multicore CPUs, allows dynamic adjustment of sampling rate [S1].
*   **Limitations:** Current implementation has redundant storage for leaf node value ranges [S1]. Requires offline construction (though parallel builds are possible) [S1].

## Background
Originated in work by Wan et al. (2020) for efficient ray-tracing based visualization of Tree-Based AMR data in the OSPRay library [S1]. It addresses the limitations of flattening AMR meshes to unstructured or rectilinear grids, which discard hierarchy information and result in lower quality or slower rendering [S1]. The approach is motivated by the fact that popular TB-AMR frameworks (e.g., Paramesh, p4est) use octrees or octree-like meshes with a 2:1 refinement ratio [S1].

## Sources
[S1] PDF CPU Ray Tracing of Tree‐Based Adaptive Mesh Refinement Data, https://publications.sci.utah.edu/publications/Wan2020a/cgf.13958.pdf, fetched 2026-10-27
[S2] PDF Dual Contouring: "The Secret Sauce", https://people.eecs.berkeley.edu/~jrs/meshpapers/SchaeferWarren2.pdf, fetched 2026-10-27 (unofficial)
