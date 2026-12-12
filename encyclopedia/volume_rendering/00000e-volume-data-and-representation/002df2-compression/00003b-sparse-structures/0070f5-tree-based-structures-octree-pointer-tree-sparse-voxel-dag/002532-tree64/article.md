# Tree64
Also called: Sparse 64-trees, contree, wide 4³ trees

## Overview
Tree64 is a sparse voxel tree structure with a 4³ (64-way) branching factor, designed to reduce tree depth and memory overhead compared to standard octrees [S1, unofficial][S2]. It achieves higher traversal throughput by skipping more voxels per node visit and storing nodes in a compact 12-byte layout [S1, unofficial][S2]. It is distinct from its siblings by its specific wide branching factor and the trade-off of reduced deduplication capability compared to DAGs [S2].

## How it works
**Inputs:** A set of voxels (density/color) in a 3D grid.
**Outputs:** A hierarchical tree structure of nodes, where leaves store voxel data and internal nodes store occupancy masks and child pointers.

**Data Structures:**
Each node is 12 bytes (96 bits) [S2]:
1.  **Child Mask:** 64 bits. A bitmask where the $i$-th bit is set if the $i$-th child (in Morton/Z-order) exists [S2].
2.  **Leaf Flag:** 1 bit. Indicates if the node is a leaf (stores data) or an internal node (stores children) [S2].
3.  **Child Pointer:** 31 bits. If not a leaf, this points to the first child node in memory [S2].
    *   *Note:* The sources describe "relative pointers" that are "backwards" (parent appears after children) to allow building without intermediate buffers, and "far pointers" signaled by a reserved upper range [S1, unofficial]. However, the exact bit-field layout for relative vs. absolute addressing and the reserved range value is not explicitly defined in the provided text [G].

**Traversal Algorithm:**
1.  **Coordinate Mirroring:** The coordinate system is mirrored to the negative ray octant to simplify intersection calculations and node bounds clamping [S1, unofficial].
2.  **Ray Marching:** The traversal uses a ray marching algorithm optimized for bitmasks, which allows longer ray steps and reduces divergence compared to recursive DDA [S1, unofficial].
3.  **Stack Management:** Ancestor node stacks are stored in group-shared memory on GPU to improve performance [S1, unofficial].
4.  **Step:**
    *   Start at root.
    *   Check intersection of ray with current node's bounding box.
    *   If leaf: sample voxel data.
    *   If internal: use the child mask to determine which of the 64 children to visit. The mask allows skipping empty subtrees efficiently.
    *   Recurse/Iterate to the next child.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Assuming a simplified node structure for traversal logic
# Node: { mask: uint64, is_leaf: bool, ptr: uint32 }

def traverse_ray(root_node, ray_origin, ray_direction, max_depth):
    # Apply coordinate mirroring to ray_origin and ray_direction [S1, unofficial]
    ray_origin = mirror_coordinates(ray_origin)
    ray_direction = mirror_coordinates(ray_direction)
    
    current_node = root_node
    depth = 0
    
    while current_node is not None and depth < max_depth:
        # Check intersection with current node bounds
        if not ray_intersects_node(ray_origin, ray_direction, current_node.bounds):
            return None # Missed this subtree
            
        if current_node.is_leaf:
            # Sample voxel data from leaf
            return sample_voxel(current_node.data, ray_origin, ray_direction)
        
        # Get child mask
        mask = current_node.mask
        
        # Find first child index using bit manipulation
        # This skips empty children efficiently
        child_index = find_first_set_bit(mask)
        
        if child_index == -1:
            # No children exist (should not happen if not leaf)
            return None
            
        # Calculate child pointer
        # Note: Exact pointer arithmetic (relative/absolute) is implementation-specific [G]
        child_ptr = current_node.ptr + (child_index * node_size)
        current_node = get_node_at(child_ptr)
        
        depth += 1
        
    return None
```

**Parameters:**
*   **Branching Factor:** 64 (4x4x4) [S1, unofficial].
*   **Node Size:** 12 bytes [S2].

**Edge Cases:**
*   **Empty Regions:** Represented by nodes with zero bits in the child mask [S2].
*   **Large Worlds:** Suggested to use many smaller trees in a top-level grid for streaming [S2].

## Subtopics

### [Voxtree](4994-voxtree.md)
A Rust implementation of a sparse voxel tree with a 64-way branching factor, focusing on CPU performance and dynamic updates via address-shifting.

## Operating characteristics
**Time Complexity:**
*   **Traversal:** Faster than standard octrees because each level skips $4^3$ cells and the tree is half as deep [S2].
*   **Editing:** Approximately $O(\log m)$ due to path copying capabilities [S1, unofficial]. Edits with compressed nodes are complicated and require a pool allocator [S2].

**Memory Complexity:**
*   **Density:** ~0.19 bytes per voxel when fully populated, nearly 3x less than SVOs [S2].
*   **Real-world:** Bistro scene (8K resolution) used 224 MB (0.62 bytes/voxel) vs 368 MB for ESVO [S2].

**Performance:**
*   **Eco House 2k:** 107.5 Mrays/s (primary), 93.9 Mrays/s (primary + 1 bounce) [S1, unofficial].
*   **Bistro 4k:** 109.7 Mrays/s (primary), 92.6 Mrays/s (primary + 1 bounce) [S1, unofficial].
*   **Forest Lake 2k:** 112.1 Mrays/s (primary), 99.5 Mrays/s (primary + 1 bounce) [S1, unofficial].
*   **Sponza 2k:** 182.6 Mrays/s (primary), 124.2 Mrays/s (primary + 1 diffuse bounce) [S1, unofficial].

**Strengths:**
*   Shallower trees than octrees [S1, unofficial].
*   Lower memory overhead per voxel [S2].
*   Fast traversal due to wide branching factor [S2].

**Limitations:**
*   Deduplicates less well than DAGs because the node layout cannot represent complete leaf paths [S2].
*   Editing is more complex than simple octrees [S2].
*   Performance claims are scene-dependent and may vary by hardware [S2].

## Background
Tree64 was introduced as part of the VoxelRT project by dubiousconst282 [S1, unofficial]. It is described as a "wide 4³ tree" or "contree" [S1, unofficial]. The structure was designed to improve upon standard sparse voxel octrees (SVOs) by reducing depth and memory usage [S1, unofficial][S2].

## Sources
[S1] dubiousconst282/VoxelRT, https://github.com/dubiousconst282/VoxelRT, fetched 2026-10-24 (unofficial)
[S2] https://github.com/theHimanshuShekhar/bhayanakvoxel/blob/research/voxel-data-structures/docs/research/voxel-data-structures.md, fetched 2026-10-28
