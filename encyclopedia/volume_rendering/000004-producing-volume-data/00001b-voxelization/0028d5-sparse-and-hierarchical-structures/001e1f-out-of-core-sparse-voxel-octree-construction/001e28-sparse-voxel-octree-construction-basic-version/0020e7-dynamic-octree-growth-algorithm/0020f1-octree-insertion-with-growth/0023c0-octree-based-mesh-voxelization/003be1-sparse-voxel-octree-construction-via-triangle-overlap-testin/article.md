# Sparse Voxel Octree Construction via Triangle Overlap Testing

Also called: SG Voxel Octree Construction, Voxelization into Octree

## Overview
This method constructs a sparse voxel octree (SVO) from a triangle mesh by parallelizing the voxelization process across triangles on the GPU [S1]. It differs from its parent, [Octree-based Mesh Voxelization](3071-octree-based-mesh-voxelization.md), by using a hierarchical two-level overlap testing strategy in the yz-plane to identify affected tiles and columns, rather than a uniform grid or simple bounding box checks. It sets itself apart from its sibling, [Mesh to Octree Conversion with Standard Attributes](11170-mesh-to-octree-conversion-with-standard-attributes.md), by focusing on the specific "SG" (Sparse Grid) voxel structure and atomic propagation of solid bits [S1].

## How it works
**Inputs:** A triangle mesh; an existing sparse octree structure (typically level-0 nodes representing tiles).
**Outputs:** A solid sparse voxel octree where leaf nodes corresponding to mesh interiors are marked as active (solid).

**Data Structures:**
*   **Octree Nodes:** Each node contains pointers to children and neighbors. Specifically, x-neighbor pointers are maintained for fast navigation within a tile [S1].
*   **SG Voxel Columns:** Level-0 nodes (tiles) contain a $4 \times 4$ sub-grid of SG voxel columns [S1].
*   **Morton Codes:** Used to derive common ancestors for navigation [S1].

**Parameters:**
*   **Tile Size:** Level-0 nodes correspond to tiles containing $4 \times 4$ SG voxel columns [S1].
*   **Atomic Operation:** `atomic_xor` is used to flip voxel bits [S1].

**Steps:**

1.  **Thread Allocation:** Allocate one GPU thread per triangle in the input mesh [S1].
2.  **Bounding Box & YZ Overlap:** Determine the triangle's bounding box. Check if it overlaps any SG voxel center in the yz-plane [S1].
3.  **Tile Range Derivation:** If overlap exists, derive the yz-range of level-0 voxels (tiles) that contain the overlapped SG voxel centers [S1].
4.  **Edge Functions:** Set up edge functions for overlap testing, similar to 2D rasterization in the yz-plane [S1].
5.  **Tile Loop:** Loop over the identified tiles. For each tile, check for triangle overlap using the edge functions [S1].
6.  **Column Loop:** If an active tile is identified, loop over its $4 \times 4$ SG voxel columns. Test the centers of these columns for overlap with the triangle [S1].
7.  **X-Index Derivation:** If a column center overlaps, project the center along the x-axis onto the triangle's plane. Derive the x-index $\bar{q}$ of the first SG voxel in that column that needs to be flipped [S1].
8.  **Node Identification:** Identify the level-0 node containing the voxel at index $\bar{q}$ [S1].
9.  **Atomic Flip:** Flip all voxels in the corresponding column of the node's voxel sub-grid within the local x-index range $(\bar{q} \mod 4), \dots, 3$ to 3 (solid) via an `atomic_xor` operation [S1].
10. **Node Access & Navigation:**
    *   To access a node, initially perform a full descent in the octree from the top level [S1].
    *   Within a tile, utilize x-neighbor pointers for fast navigation [S1].
    *   When entering a new tile, derive the common ancestor node of the previous and desired node from their Morton codes [S1].
    *   Depending on the ancestor's level, either ascend to this node and then descend, or perform a full descent [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxelize_triangle(triangle, octree_root, atomic_xor):
    # Step 1: Determine bounding box and check yz overlap
    bbox = get_triangle_bounding_box(triangle)
    yz_centers = get_sg_voxel_centers_yz()
    
    # Check if bbox overlaps any SG voxel center in yz plane
    if not overlaps_yz(bbox, yz_centers):
        return

    # Step 2: Derive yz range of level-0 tiles
    tile_range_yz = derive_tile_range_yz(bbox, yz_centers)
    
    # Step 3: Set up edge functions for overlap testing
    edge_funcs = setup_edge_functions(triangle)
    
    # Step 4: Loop over tiles
    for tile_y, tile_z in tile_range_yz:
        tile = get_tile_at(tile_y, tile_z)
        
        # Check for triangle overlap in this tile
        if not is_tile_overlapped(tile, edge_funcs):
            continue
            
        # Step 5: Loop over 4x4 SG voxel columns in the tile
        for col_x_local in range(4):
            for col_z_local in range(4):
                col_center = get_column_center(tile, col_x_local, col_z_local)
                
                # Test column center for overlap
                if not is_column_overlapped(col_center, triangle):
                    continue
                
                # Step 6: Project center along x-axis to derive x index q_bar
                plane = get_triangle_plane(triangle)
                q_bar = project_and_derive_x_index(col_center, plane)
                
                # Step 7: Identify level-0 node containing the voxel
                # Note: q_bar is the global x index or relative to the column start
                node = get_node_containing_voxel(q_bar, tile)
                
                # Step 8: Flip voxels in the column
                # Local x-index range: (q_bar mod 4) to 3
                start_local_x = q_bar % 4
                for local_x in range(start_local_x, 4):
                    voxel_index = get_voxel_index_in_subgrid(node, local_x, col_x_local, col_z_local)
                    atomic_xor(voxel_index, 3) # Flip to solid

def get_node_at_morton(morton_code, octree_root):
    # Step 10: Node Access
    # Initial full descent
    current_node = octree_root
    for level in range(max_depth, 0, -1):
        child_index = get_child_index_from_morton(morton_code, level)
        if current_node.has_child(child_index):
            current_node = current_node.children[child_index]
        else:
            # Node does not exist, create or handle missing
            break
    return current_node

def navigate_to_tile(prev_node, target_tile_morton, octree_root):
    # Derive common ancestor from Morton codes
    ancestor = find_common_ancestor(prev_node.morton, target_tile_morton)
    
    # Ascend to ancestor if necessary
    if ancestor.level < prev_node.level:
        current = ascend_to_level(prev_node, ancestor.level)
    else:
        current = prev_node
        
    # Descend to target
    target_node = descend_from(current, target_tile_morton)
    return target_node
```

**Edge Cases and Pitfalls:**
*   **Precision:** Projecting centers onto triangle planes requires careful handling of floating-point precision to avoid incorrect $\bar{q}$ derivation [S1].
*   **Boundaries:** The atomic XOR operation assumes the voxel sub-grid boundaries are correctly handled; flipping indices outside the $0..3$ range must be prevented [S1].
*   **Missing Nodes:** If a node does not exist during descent, the algorithm must handle this gracefully (e.g., by creating the node or skipping) [S1].

## Subtopics

### [Sparse Voxel Octree Construction via Triangle-Box SAT Voxelization](24700-sparse-voxel-octree-construction-via-triangle-box-sat-voxeli.md)
Uses explicit geometric SAT tests against axis-aligned voxel boxes rather than hierarchical triangle overlap checks, providing a direct spatial mapping for subsequent raycasting.

## Operating characteristics
*   **Time Complexity:** Parallelized over triangles, with logarithmic overhead for octree navigation [S1].
*   **Memory Complexity:** Depends on the sparsity of the voxelization and the octree structure [S1].
*   **Strengths:** Efficient parallel voxelization; hierarchical navigation reduces redundant checks [S1].
*   **Limitations:** Requires complex navigation logic for tile transitions; atomic operations may cause contention [S1].
*   **When to Use:** When constructing solid SVOs from triangle meshes on GPUs with high parallelism requirements [S1].
*   **When Not to Use:** For non-triangle meshes or when hierarchical navigation overhead is prohibitive [S1].

## Background
This method was introduced by Zhou et al. in the paper "Fast Parallel Surface and Solid Voxelization on GPUs" [S1]. It builds on the concept of sparse grid (SG) voxelization and extends it to hierarchical octree structures for efficient solid voxelization [S1].

## Sources
[S1] Fast Parallel Surface and Solid Voxelization on GPUs, https://www.michael-schwarz.com/research/publ/files/vox-siga10.pdf, fetched 2026-10-27
