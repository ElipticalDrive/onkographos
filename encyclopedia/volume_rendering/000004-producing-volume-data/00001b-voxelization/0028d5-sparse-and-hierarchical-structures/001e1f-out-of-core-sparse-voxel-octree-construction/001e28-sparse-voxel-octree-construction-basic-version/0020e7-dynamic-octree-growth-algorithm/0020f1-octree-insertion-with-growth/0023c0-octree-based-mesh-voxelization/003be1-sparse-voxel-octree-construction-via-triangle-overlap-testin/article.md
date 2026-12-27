# Sparse Voxel Octree Construction via Triangle Overlap Testing

Also called: SG Voxel Octree Construction, Voxelization into Octree

## Overview
This method constructs a sparse voxel octree (SVO) from a triangle mesh by parallelizing the voxelization process across triangles on the GPU [S1]. It differs from its parent, [Octree-based Mesh Voxelization](3071-octree-based-mesh-voxelization.md), by using a hierarchical two-level overlap testing strategy in the yz-plane to identify affected tiles and columns [S1]. It sets itself apart from its sibling, [Mesh to Octree Conversion with Standard Attributes](11170-mesh-to-octree-conversion-with-standard-attributes.md), by focusing on the specific "SG" (Sparse Grid) voxel structure and atomic propagation of solid bits [S1].

## How it works
**Inputs:** A triangle mesh and an existing sparse octree structure (typically level-0 nodes representing tiles) [S1].
**Outputs:** A solid sparse voxel octree where leaf nodes corresponding to mesh interiors are marked as active (solid) [S1].

**Data Structures:**
*   **Octree Nodes:** Each node contains pointers to children and neighbors [S1]. Specifically, x-neighbor pointers are maintained for fast navigation within a tile [S1].
*   **SG Voxel Columns:** Level-0 nodes (tiles) contain a $4 \times 4$ sub-grid of SG voxel columns [S1].
*   **Morton Codes:** Used to derive common ancestors for navigation [S1].

**Parameters:**
*   **Tile Size:** Level-0 nodes correspond to tiles containing $4 \times 4$ SG voxel columns [S1].
*   **Atomic Operation:** `atomic_xor` is used to flip voxel bits to 3 (solid) [S1].

**Steps:**

1.  **Thread Allocation:** Allocate one GPU thread per triangle in the input mesh [S1].
2.  **Bounding Box & YZ Overlap:** Determine the triangle's bounding box and check if it overlaps any SG voxel center in the yz-plane [S1].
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
    # Step 1: One thread per triangle (implicit in GPU launch)
    
    # Step 2: Determine bounding box and check yz overlap
    xs = [v.x for v in triangle.vertices]
    ys = [v.y for v in triangle.vertices]
    zs = [v.z for v in triangle.vertices]
    bbox_min = (min(xs), min(ys), min(zs))
    bbox_max = (max(xs), max(ys), max(zs))
    
    # Derive tile range from bbox [G]
    TILE_SIZE = 16.0  # Example tile dimension
    tile_min_y = floor(bbox_min[1] / TILE_SIZE)
    tile_max_y = floor(bbox_max[1] / TILE_SIZE)
    tile_min_z = floor(bbox_min[2] / TILE_SIZE)
    tile_max_z = floor(bbox_max[2] / TILE_SIZE)
    
    # Step 4: Set up edge functions for overlap testing [G]
    # Standard 2D edge function setup for triangle projection onto yz plane
    e0, e1, e2 = compute_2d_edge_functions(triangle.yz_vertices)
    
    prev_node = None
    # Step 5: Loop over tiles
    for ty in range(tile_min_y, tile_max_y + 1):
        for tz in range(tile_min_z, tile_max_z + 1):
            # Navigation: derive common ancestor from Morton codes [G]
            target_morton = compute_morton(ty, tz)
            if prev_node is None:
                current_node = full_descent(octree_root, target_morton)
            else:
                ancestor_level = compute_common_ancestor_level(prev_node.morton, target_morton)
                if ancestor_level < prev_node.level:
                    current_node = ascend_to_level(prev_node, ancestor_level)
                    current_node = descend_from(current_node, target_morton)
                else:
                    current_node = descend_from(prev_node, target_morton)
            prev_node = current_node
                
            # Check for triangle overlap in this tile using edge functions [G]
            if not is_tile_overlapped(ty, tz, e0, e1, e2):
                continue
                    
            # Step 6: Loop over 4x4 SG voxel columns in the tile
            for cy in range(4):
                for cz in range(4):
                    # Map tile+column index to world coordinates [G]
                    col_center_y = (ty + (cy + 0.5) / 4) * TILE_SIZE
                    col_center_z = (tz + (cz + 0.5) / 4) * TILE_SIZE
                    
                    # Test column center for overlap [G]
                    if not is_point_in_triangle_yz(col_center_y, col_center_z, e0, e1, e2):
                        continue
                        
                    # Step 7: Project center along x-axis to derive x index q_bar
                    # Derive plane from triangle vertices [G]
                    v0, v1, v2 = triangle.vertices
                    n = cross(sub(v1, v0), sub(v2, v0))
                    d = dot(n, v0)
                    x_intersect = (d - n.y * col_center_y - n.z * col_center_z) / n.x
                    q_bar = floor(x_intersect / VOXEL_SIZE) # [G]
                    
                    # Step 8: Identify level-0 node containing the voxel (already have current_node)
                    
                    # Step 9: Flip voxels in the column
                    start_local_x = q_bar % 4
                    for local_x in range(start_local_x, 4):
                        # Address calculation within sub-grid [G]
                        voxel_addr = get_voxel_address(current_node, local_x, cy, cz)
                        atomic_xor(voxel_addr, 3)
```

**Edge Cases and Pitfalls:**
*   **Precision:** Projecting centers onto triangle planes requires careful handling of floating-point precision to avoid incorrect $\bar{q}$ derivation [S1].
*   **Boundaries:** The atomic XOR operation assumes the voxel sub-grid boundaries are correctly handled; flipping indices outside the $0..3$ range must be prevented [S1].
*   **Missing Nodes:** If a node does not exist during descent, the algorithm must handle this gracefully (e.g., by creating the node or skipping) [S1].

## Subtopics

### [Sparse Voxel Octree Construction via Triangle-Box SAT Voxelization](24700-sparse-voxel-octree-construction-via-triangle-box-sat-voxeli.md)
This method constructs a sparse voxel octree (SVO) from a triangle mesh by iterating over the bounding box of the mesh, dividing it into a grid of voxel-sized boxes, and testing each box against every triangle using the Separating Axis Theorem (SAT). If a triangle overlaps a voxel box, the corresponding leaf node in the octree is marked as solid. It differs from its parent, [Sparse Voxel Octree Construction via Triangle Overlap Testing](9070-sparse-voxel-octree-construction-via-triangle-overlap-testin.md), by using explicit geometric SAT tests against axis-aligned voxel boxes rather than hierarchical triangle overlap checks, providing a direct spatial mapping for subsequent raycasting.

## Operating characteristics
*   **Time Complexity:** Parallelized over triangles, with logarithmic overhead for octree navigation [S1].
*   **Memory Complexity:** Depends on the sparsity of the voxelization and the octree structure [S1].
*   **Strengths:** Efficient parallel voxelization; hierarchical navigation reduces redundant checks [S1].
*   **Limitations:** Requires complex navigation logic for tile transitions; atomic operations may cause contention [S1].
*   **When to Use:** When constructing solid SVOs from triangle meshes on GPUs with high parallelism requirements [S1].

## Background
This method was introduced in the paper "Fast Parallel Surface and Solid Voxelization on GPUs" [S1]. It builds on the concept of sparse grid (SG) voxelization and extends it to hierarchical octree structures for efficient solid voxelization [S1].

## Sources
[S1] Fast Parallel Surface and Solid Voxelization on GPUs, https://www.michael-schwarz.com/research/publ/files/vox-siga10.pdf, fetched 2026-10-27
