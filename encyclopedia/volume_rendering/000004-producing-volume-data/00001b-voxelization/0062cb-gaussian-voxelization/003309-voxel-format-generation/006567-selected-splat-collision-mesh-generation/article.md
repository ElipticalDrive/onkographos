# Selected-splat Collision Mesh Generation

Also called: Lichtfeld Collision Mesh, Smooth remesh

## Overview
Selected-splat Collision Mesh Generation converts a user-selected subset of 3D Gaussian splats into a watertight collision mesh featuring perimeter walls and a ceiling, solving the problem of creating navigable or collidable geometry from sparse, non-manifold neural radiance field data [S1, unofficial]. It differs from sibling methods by rasterizing only the selected splat centers into a sparse 3D grid to preserve floating blobs and overhangs, then explicitly constructing solid boundary walls and a unified ceiling over the horizontal footprint, rather than relying solely on implicit surface extraction [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A scene containing Gaussian splat nodes; a binary selection mask identifying specific splats (typically ground/footprint and floating objects); parameters for mesh detail, wall height, smoothing, and opacity filtering [S1, unofficial].
*   **Output:** A collision mesh in OBJ, GLB, or PlayCanvas voxel format (.voxel.json + .voxel.bin) [S1, unofficial].

**Data Structures**
*   **Selection Mask:** A boolean array matching the total count of Gaussian splats in the scene nodes [S1, unofficial].
*   **Sparse 3D Grid:** A dictionary mapping 3D voxel coordinates $(x, y, z)$ to occupancy status [S1, unofficial].
*   **Voxel Format (PlayCanvas):**
    *   `.voxel.json`: Metadata including version '1.1', grid bounds, scene bounds, voxel resolution, leaf size (4), tree depth, node counts, and leaf data counts [S1, unofficial].
    *   `.voxel.bin`: A binary array of 32-bit integers representing an octree; nodes store pointers to children or leaf masks, and leaves store 64-bit occupancy masks packed into two 32-bit integers [S1, unofficial].

**Parameters**
*   **Mesh Detail:** Presets in meters: 0.05, 0.1 (default), 0.2, 0.5, 1.0 [S1, unofficial].
*   **Wall Height:** Default 3.0 meters [S1, unofficial].
*   **Smoothing Amount:** Default 0.35 voxels, range 0.0 to 0.45 [S1, unofficial].
*   **Minimum Splat Opacity:** Default 0.15 [S1, unofficial].
*   **Ignore Transparent Splats:** Boolean, enabled by default [S1, unofficial].
*   **Scene Units:** Meters, with native -Y up [S1, unofficial].

**Steps**
1.  **Scene Validation:** Verify a scene is loaded and training is paused [S1, unofficial].
2.  **Selection Aggregation:** Retrieve all splat nodes and apply the global selection mask to identify active splats [S1, unofficial]. For each node, extract the raw means ($\mathbf{xyz}$) and raw opacity logits [S1, unofficial]. If `Ignore transparent splats` is enabled, filter splats where the individual opacity (derived from raw logits via a stable threshold comparison) is below `Minimum splat opacity` [S1, unofficial]. This uses per-splat opacity rather than accumulated rendered opacity, and does not identify floaters by connectivity [S1, unofficial]. Transform the remaining selected centers to world coordinates using the node's world transform matrix $\mathbf{M}$: $\mathbf{p}_{world} = \mathbf{p}_{local} \mathbf{M}_{3\times3}^T + \mathbf{M}_{3\times1}$ [S1, unofficial].
3.  **Voxelization:** Rasterize the world-space centers into a sparse 3D grid, preserving separate height layers for floating blobs and overhangs [S1, unofficial]. The generator samples selected centers rather than each Gaussian's full ellipsoid [S1, unofficial].
4.  **Boundary Construction:** Determine the horizontal footprint (unique $(x, z)$ pairs) [S1, unofficial]. Identify the perimeter of the horizontal footprint [S1, unofficial]. For each $(x, z)$ in the footprint, determine the vertical extent $[y_{min}, y_{max}]$ based on the selected splat centers at that location [S1, unofficial]. If $(x, z)$ is on the perimeter (adjacent to an empty cell in the footprint), fill the voxel column from $y_{min}$ up to $y_{ceiling}$ [S1, unofficial]. If $(x, z)$ is internal, fill from $y_{min}$ to $y_{max}$ [S1, unofficial]. Perimeter walls occupy the inside boundary voxel column [S1, unofficial]. Calculate $y_{ceiling}$: the maximum $y$ coordinate of any selected splat center plus `Wall Height`, measured upward along the native -Y axis [S1, unofficial]. Disconnected footprint components remain separate [S1, unofficial].
5.  **Mesh Generation (Smooth Remesh):** Apply a light Gaussian filter to the 3D occupancy field with sigma `Smoothing Amount` [S1, unofficial]. Extract the surface using Lewiner's Marching Cubes algorithm on the filtered field [S1, unofficial]. Smoothing applies to OBJ/GLB/preview geometry, while voxel export retains the underlying occupancy grid (binary format remains solid/empty voxels) [S1, unofficial].
6.  **Export:** OBJ/GLB output the generated mesh; GLB defaults to Lichtfeld world coordinates (native -Y up) [S1, unofficial]. Voxel export quantizes the ceiling to voxel size; binary roofs may extend less than one voxel beyond the exact mesh ceiling [S1, unofficial]. Encode the occupancy grid into the PlayCanvas voxel format [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import struct
from collections import deque
import math

def generate_collision_mesh(scene, selection_mask, params):
    """
    Generate collision mesh from selected splats.
    params: dict with keys 'detail_idx', 'wall_height', 'smoothing', 
            'ignore_transparent', 'opacity_cutoff'
    """
    # 1. Validate Scene
    if scene is None or scene.is_training:
        raise ValueError('Load a scene and pause training first.')

    # 2. Aggregate Selected Centers
    nodes = [n for n in scene.get_nodes() if n.type == 'SPLAT']
    total_gaussians = sum(n.gaussian_count for n in nodes)
    if len(selection_mask) != total_gaussians:
        raise ValueError('Selection layout does not match this scene.')

    world_centers = []
    offset = 0
    for node in nodes:
        if not scene.is_node_effectively_visible(node.id):
            offset += node.gaussian_count
            continue
        count = node.gaussian_count
        node_mask = selection_mask[offset:offset+count]
        offset += count
        if not node_mask.any():
            continue

        data = node.splat_data()
        means_raw = np.asarray(data.means_raw.cpu().numpy()).reshape(-1, 3)
        opacity_logits_raw = np.asarray(data.opacity_raw.cpu().numpy()).reshape(-1)

        if data.has_deleted_mask():
            deleted = np.asarray(data.deleted.cpu().numpy()).reshape(-1).astype(bool)
            node_mask &= ~deleted

        if params['ignore_transparent']:
            candidates = np.flatnonzero(node_mask)
            logits = opacity_logits_raw[candidates]
            cutoff = params['opacity_cutoff']
            if 0 < cutoff < 1:
                threshold = math.log(cutoff / (1 - cutoff))
                keep = logits >= threshold
            else:
                keep = np.ones_like(logits, dtype=bool)
            node_mask[candidates[~keep]] = False

        if not node_mask.any():
            continue

        selected_means = means_raw[node_mask]
        matrix = np.asarray(node.world_transform).reshape(4, 4)
        transformed = selected_means @ matrix[:3, :3].T + matrix[:3, 3]
        world_centers.append(transformed)

    if not world_centers:
        raise ValueError('No selected splats remain. Lower the opacity cutoff or disable the transparent-splat filter.')

    all_centers = np.concatenate(world_centers, axis=0)
    if len(all_centers) == 0:
        raise ValueError('No centers to voxelize.')

    # 3. Voxelization and Boundary Construction
    details = [0.05, 0.1, 0.2, 0.5, 1.0]
    voxel_size = details[params['detail_idx']]
    wall_height = params['wall_height']

    # Quantize centers to grid indices
    grid_coords = np.floor(all_centers / voxel_size).astype(int)
    footprint = {}
    for x, y, z in grid_coords:
        key = (x, z)
        if key not in footprint:
            footprint[key] = {'min_y': y, 'max_y': y}
        else:
            footprint[key]['min_y'] = min(footprint[key]['min_y'], y)
            footprint[key]['max_y'] = max(footprint[key]['max_y'], y)

    # Calculate Ceiling Height
    global_max_y = np.max(all_centers[:, 1])
    ceiling_height_world = global_max_y + wall_height
    ceiling_grid_y = int(math.floor(ceiling_height_world / voxel_size))

    # Identify Perimeter and Generate Voxels
    voxels = set()
    max_voxels = 5000000
    for (x, z), bounds in footprint.items():
        neighbors = [(x-1, z), (x+1, z), (x, z-1), (x, z+1)]
        is_perimeter = not any(n in footprint for n in neighbors)
        low_y = bounds['min_y']
        high_y = ceiling_grid_y if is_perimeter else bounds['max_y']
        for y in range(low_y, high_y + 1):
            voxels.add((x, y, z))
        if len(voxels) > max_voxels:
            raise ValueError('Voxel export exceeds 5 million solid voxels. Choose coarser mesh detail.')

    # 4. Export (Voxel Format)
    if not voxels:
        raise ValueError('No collision voxels to export.')

    origin = [min(p[a] for p in voxels) for a in range(3)]
    maximum = [max(p[a] for p in voxels) for a in range(3)]
    origin_q = [v // 4 * 4 for v in origin]
    maximum_q = [(v // 4 + 1) * 4 for v in maximum]

    blocks = {}
    for p in voxels:
        q = tuple(p[a] - origin_q[a] for a in range(3))
        key = tuple(v // 4 for v in q)
        bit = q[0]%4 + (q[1]%4)*4 + (q[2]%4)*16
        blocks[key] = blocks.get(key, 0) | (1 << bit)

    depth = max(1, (max((maximum_q[a]-origin_q[a])//4 for a in range(3))-1).bit_length())
    root = {}
    for key, mask in blocks.items():
        node = root
        for shift in range(depth-1, 0, -1):
            octant = ((key[0]>>shift)&1)|(((key[1]>>shift)&1)<<1)|(((key[2]>>shift)&1)<<2)
            node = node.setdefault(octant, {})
        octant = (key[0]&1)|((key[1]&1)<<1)|((key[2]&1)<<2)
        node[octant] = mask

    octree_nodes, leaf_data = [0], []
    queue = deque([(root, 0)])
    interiors = mixed = 0
    while queue:
        node, index = queue.popleft()
        if isinstance(node, int):
            if node == (1 << 64)-1:
                octree_nodes[index] = 0xFF000000
            else:
                if len(leaf_data)//2 >= 1 << 24:
                    raise ValueError('Voxel format leaf limit exceeded.')
                octree_nodes[index] = len(leaf_data)//2
                leaf_data.extend([node & 0xFFFFFFFF, node >> 32])
                mixed += 1
        else:
            if len(octree_nodes)+len(node) > 1 << 24:
                raise ValueError('Voxel format node limit exceeded.')
            first = len(octree_nodes)
            octree_nodes[index] = (sum(1<<octant for octant in node)<<24)|first
            interiors += 1
            for octant in sorted(node):
                queue.append((node[octant], len(octree_nodes)))
                octree_nodes.append(0)

    meta = dict(version='1.1', asset={'generator':'Lichtfeld Collision Mesh 0.4.0'},
                gridBounds={'min':[v*voxel_size for v in origin_q],'max':[v*voxel_size for v in maximum_q]},
                sceneBounds={'min':list(np.min(all_centers, axis=0)), 'max':list(np.max(all_centers, axis=0))},
                voxelResolution=voxel_size, leafSize=4, treeDepth=depth,
                numInteriorNodes=interiors, numMixedLeaves=mixed,
                nodeCount=len(octree_nodes), leafDataCount=len(leaf_data))
    binary = struct.pack(f'<{len(octree_nodes)+len(leaf_data)}I', *(octree_nodes+leaf_data))
    return meta, binary, all_centers
```

**Pitfalls**
*   Sparse selection can leave floor gaps; select dense ground or use coarser spacing [S1, unofficial].
*   Dense low-opacity surfaces may be excluded by the transparency filter, while high-opacity floating objects remain [S1, unofficial].
*   The smooth mesher limits its dense grid to 32 million samples and its surface to two million triangles; select a smaller area or coarser detail if it exceeds that budget [S1, unofficial].
*   Thin shapes and edges can change slightly during smoothing [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of selected splats for rasterization; marching cubes complexity depends on the volume of the dense grid (capped at 32 million samples) [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of solid voxels (capped at 5 million) and the resulting mesh triangles (capped at 2 million for smooth mode) [S1, unofficial].
*   **Performance:** The method is fast for sparse selections but can hit the 5 million voxel limit on dense, large-area ground selections [S1, unofficial]. Coarser mesh detail (e.g., 0.5m or 1.0m) reduces voxel count quadratically [S1, unofficial].
*   **Strengths:** Handles floating objects and overhangs correctly by preserving vertical layers; explicit ceiling generation ensures watertight enclosures for navigation; smooth remeshing produces clean, manifold geometry suitable for physics engines [S1, unofficial].
*   **Limitations:** Sparse selection can leave floor gaps; the transparency filter may exclude dense low-opacity surfaces while keeping high-opacity floaters; thin geometry may distort during smoothing [S1, unofficial].
*   **When to use:** When a watertight collision mesh is required for navigation or physics in a game engine, specifically for environments with distinct ground and floating elements [S1, unofficial].
*   **When not to use:** When high-fidelity surface detail of the original splats is required (use raw splats or different voxelization); when the scene exceeds the 5 million voxel or 2 million triangle limits [S1, unofficial].

## Background
Selected-splat Collision Mesh Generation is a plugin for Lichtfeld Studio, developed by MisterE123 [S1, unofficial]. It was released as an unofficial extension to facilitate the creation of collision geometry for 3D Gaussian Splat scenes [S1, unofficial]. It builds on the concept of voxelizing Gaussian splats but adds specific logic for boundary wall and ceiling generation to create enclosed spaces [S1, unofficial]. The smooth remeshing component uses Lewiner's Marching Cubes implementation from scikit-image [S1, unofficial].

## Sources
[S1] MisterE123/lichtfeld-collision-mesh, https://github.com/MisterE123/lichtfeld-collision-mesh, fetched 2026-10-27 (unofficial)
