# Distance-based Chunk Culling

Also called: Chunk Update & Render Culling, Distance-based Culling for Chunk Updates, HiddeRemoveChunk, HideRemoveChunk

## Overview
Distance-based Chunk Culling manages memory and rendering load by deactivating or destroying chunks based on their distance from the player [S1, unofficial]. It complements Frustum Culling & Distance Sorting by handling the lifecycle of chunks outside the view frustum, specifically optimizing update costs for distant geometry [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Player position ($P$), chunk dictionary ($ChunkDict$), chunk geometry parameters ($CHUNK\_SIDE$, $CHUNK\_SZ\_X$, $CHUNK\_SZ\_Z$), view distance parameter ($chunkViewDistance$), and modification state flags [S1, S2, unofficial].
- Output: Updated chunk states (Active, Deactivated, Destroyed) and modified mesh update flags [S1, S2, unofficial].

**Data Structures:**
- `ChunkDict`: A map or dictionary storing active chunks, keyed by chunk identifier [S1, unofficial].
- `Chunk Object`: Contains `transform.position` (world coordinates), `isModified` flag, `meshUpdated` flag, and `needRenderUpdate` counter [S1, S2, unofficial].

**Parameters:**
- $CHUNK\_SIDE$: The physical side length of a chunk in world units [S1, unofficial].
- $chunkViewDistance$: A multiplier defining the visible range in chunks [S1, unofficial].
- $hideDistance$: Threshold for deactivating chunks, calculated as $hideDistance = CHUNK\_SIDE \times chunkViewDistance$ [S1, unofficial].
- $removeDistance$: Threshold for destroying chunks, calculated as $removeDistance = hideDistance + (hideDistance \times chunkMantainDistance)$ [S1, unofficial].
- $minRenderUpdate$: Border ignore threshold for update culling, defaulting to 0 and increasing to 1 or 2 if the chunk is on a map border [S2, unofficial].
- $renderDist$: Rendering distance parameter used to calculate the camera's effective range [S2, unofficial].
- $CHUNK\_SZ\_X$, $CHUNK\_SZ\_Z$: Chunk dimensions in the X and Z axes [S2, unofficial].
- $startX$, $startZ$: Camera range start coordinates in the X and Z axes [S2, unofficial].

**Steps:**
1. Iterate over all chunks in $ChunkDict$ [S1, unofficial].
2. Calculate the Euclidean distance in the XZ plane from the player position $P$ to the chunk position $C$: $d = \sqrt{(P_x - C_x)^2 + (P_z - C_z)^2}$ [S1, unofficial].
3. If $d > hideDistance$ and the chunk is active, deactivate it [S1, unofficial].
4. If $d > removeDistance$, destroy the chunk and remove it from $ChunkDict$ [S1, unofficial].
5. For update processing, check `_data.isModified` [S2, unofficial].
6. If `_data.isModified` is false, skip further update logic for this chunk [S2, unofficial].
7. If true, set `_data.isModified` to false, regenerate the mesh via `calcGreedyChunk()`, and set `_meshUpdated` to true [S2, unofficial].
8. Calculate `minRenderUpdate` (default 0) [S2, unofficial].
9. Check if the chunk's X position is outside the camera range $[startX, startX + ((renderDist - 1) \times 2) \times CHUNK\_SZ\_X]$; if outside, increment `minRenderUpdate` [S2, unofficial].
10. Apply the same boundary check for the Z position using $startZ$ and $CHUNK\_SZ\_Z$; if outside, increment `minRenderUpdate` [S2, unofficial].
11. If `_needRenderUpdate > minRenderUpdate`, set `_data.isModified` to true to trigger a mesh regeneration in the next frame [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def process_chunk_culling(player_pos, chunk_dict, chunk_side, chunk_view_distance, chunk_maintain_distance, render_dist, chunk_sz_x, chunk_sz_z, start_x, start_z):
    hide_distance = chunk_side * chunk_view_distance
    remove_distance = hide_distance + (hide_distance * chunk_maintain_distance)
    
    chunks_to_remove = []
    
    for chunk_id, chunk in chunk_dict.items():
        # 1. Calculate XZ distance
        dx = player_pos.x - chunk.transform.position.x
        dz = player_pos.z - chunk.transform.position.z
        distance_xz = math.sqrt(dx * dx + dz * dz)
        
        # 2. Culling based on distance
        if distance_xz > hide_distance and chunk.is_active:
            chunk.deactivate()
            
        if distance_xz > remove_distance:
            chunks_to_remove.append(chunk_id)
            
        # 3. Update logic
        if chunk.data.is_modified:
            chunk.data.is_modified = False
            chunk.calc_greedy_chunk()
            chunk.mesh_updated = True
            
            # 4. Render Update Culling Logic
            min_render_update = 0
            
            # Check X bounds
            x_min = start_x
            x_max = start_x + ((render_dist - 1) * 2 * chunk_sz_x)
            if not (x_min <= chunk.transform.position.x <= x_max):
                min_render_update += 1
                
            # Check Z bounds
            z_min = start_z
            z_max = start_z + ((render_dist - 1) * 2 * chunk_sz_z)
            if not (z_min <= chunk.transform.position.z <= z_max):
                min_render_update += 1
                
            if chunk.need_render_update > min_render_update:
                chunk.data.is_modified = True
                
    for chunk_id in chunks_to_remove:
        del chunk_dict[chunk_id]
```

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point errors in distance calculations may cause jittering at the boundary of $hideDistance$ or $removeDistance$ [G]. Implement a small epsilon or hysteresis for boundary checks.
- **Y-Axis Ignored:** The distance calculation uses only the XZ plane, which may incorrectly cull or retain chunks in highly vertical scenes [S1, unofficial].
- **Map Border Handling:** `minRenderUpdate` must be incremented by 1 or 2 when a chunk resides on a map border to prevent premature update skipping [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Reduces rendering and update load by skipping distant chunks [S1, S2, unofficial].
- **Strengths:** Effective memory management in large worlds by deactivating and destroying distant chunks [S1, unofficial].
- **Limitations:** The distance calculation ignores the Y-axis, which may be insufficient for vertical scenes [S1, unofficial]. Tuning $hideDistance$ and $removeDistance$ is required to balance memory usage and visibility [S1, unofficial].

## Background
Distance-based Chunk Culling originates from community-driven voxel rendering projects using Unity and C++ [S1, S2, unofficial]. It is integrated into chunk-based world streaming pipelines to manage out-of-core data and optimize mesh regeneration costs [S1, S2, unofficial].

## Sources
[S1] Javier-Garzo/Marching-cubes-on-Unity-3D, https://github.com/Javier-Garzo/Marching-cubes-on-Unity-3D, fetched 2026-10-26 (unofficial)
[S2] zer0nim/ft_vox, https://github.com/zer0nim/ft_vox, fetched 2026-10-27 (unofficial)
