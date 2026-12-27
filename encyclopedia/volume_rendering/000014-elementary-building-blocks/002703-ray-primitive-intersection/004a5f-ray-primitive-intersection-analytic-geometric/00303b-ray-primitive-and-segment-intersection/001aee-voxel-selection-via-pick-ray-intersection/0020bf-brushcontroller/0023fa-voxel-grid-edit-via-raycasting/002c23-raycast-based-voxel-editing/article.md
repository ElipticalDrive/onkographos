# Raycast-based Voxel Editing

Also called: Chunk Noise Modification, Marching Cubes Voxel Sculpting

## Overview
This method modifies voxel density values in a local radius around a raycast hit point and triggers chunk regeneration [S1, unofficial]. Unlike grid-iteration editing, it uses a camera-aligned pick ray to target specific spatial coordinates for sculpting [G].

## How it works
**Inputs and Outputs:**
- **Input:** Camera screen coordinates (mouse position), current voxel chunk grid state, edit parameters (radius, edit value) [S1, unofficial].
- **Output:** Modified voxel density values in affected chunks, regenerated mesh geometry for those chunks [S1, unofficial].

**Data Structures:**
- **Chunk Grid:** A 3D array of `ChunkMatrix` objects indexed by global chunk coordinates [S1, unofficial].
- **Hit Point:** A `Vector3` position in world space where the ray intersects a mesh [S1, unofficial].
- **Chunk Indices:** A 3-tuple `(cx, cy, cz)` identifying the chunk containing the hit point, computed via `GetCurrentChunkFromPos` [S1, unofficial].
- **Local Voxel Indices:** A 3-tuple `(vx, vy, vz)` identifying the specific voxel within the chunk, computed via `GetCurrentCubeInChunkFromPos` [S1, unofficial].

**Steps:**
1. **Ray Casting:** Cast a ray from the camera through the mouse screen position with a maximum distance of 20 units [S1, unofficial].
2. **Hit Validation:** Check if the ray hits a transform tagged "Mesh" [S1, unofficial].
3. **Position Conversion:** Extract the world-space hit point and compute the global chunk indices using `GetCurrentChunkFromPos(hitPos)` [S1, unofficial].
4. **Local Index Calculation:** Compute the local voxel indices within the identified chunk using `GetCurrentCubeInChunkFromPos(hitPos)` [S1, unofficial].
5. **Direction Determination:** Determine the edit direction: `dir = 1` for left mouse button (add), `dir = -1` for right mouse button (subtract) [S1, unofficial].
6. **Voxel Modification:** Call `SetNoiseValues` on the hit chunk, passing the local voxel indices, `dir * editValue`, and radius to modify noise in the affected area [S1, unofficial].
7. **Mesh Regeneration:** Call `UpdateSurroundingChunks` with the hit chunk's global indices to regenerate affected meshes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def handle_voxel_edit(screen_pos, camera, chunks, edit_value, radius, mouse_button, chunk_size, voxel_size):
    # Step 1: Cast ray
    ray_origin, ray_direction = compute_camera_ray(screen_pos, camera)
    max_distance = 20.0
    # [G] Standard ray-mesh intersection query
    hit = cast_ray_to_mesh(ray_origin, ray_direction, max_distance)

    # Step 2: Hit validation
    if hit is None or hit.get("tag") != "Mesh":
        return

    hit_pos = hit["point"]

    # Step 3: Position to chunk indices
    cx = int(hit_pos[0] // chunk_size)
    cy = int(hit_pos[1] // chunk_size)
    cz = int(hit_pos[2] // chunk_size)

    # Step 4: Position to local voxel indices
    vx = int(((hit_pos[0] - cx * chunk_size) / voxel_size) % chunk_size)
    vy = int(((hit_pos[1] - cy * chunk_size) / voxel_size) % chunk_size)
    vz = int(((hit_pos[2] - cz * chunk_size) / voxel_size) % chunk_size)

    # Step 5: Direction
    dir = 1 if mouse_button == "left" else -1

    # Step 6: Modify voxels
    hit_chunk = chunks[cx, cy, cz]
    set_noise_values(hit_chunk, vx, vy, vz, dir * edit_value, radius, voxel_size)

    # Step 7: Regenerate meshes
    update_surrounding_chunks(chunks, cx, cy, cz)

def compute_camera_ray(screen_pos, camera):
    # Standard perspective projection ray generation [G]
    ndc_x = (2.0 * screen_pos[0] / camera.width) - 1.0
    ndc_y = (2.0 * screen_pos[1] / camera.height) - 1.0
    ray_dir = [ndc_x * camera.aspect, ndc_y, -1.0]
    ray_dir = normalize(ray_dir)
    return camera.position, ray_dir

def cast_ray_to_mesh(origin, direction, max_dist):
    # [G] Standard physics engine raycast; returns hit dict with 'point' and 'tag' or None
    pass

def set_noise_values(chunk, center_vx, center_vy, center_vz, value, radius, voxel_size):
    half_r = int(radius / voxel_size)
    for dx in range(-half_r, half_r + 1):
        for dy in range(-half_r, half_r + 1):
            for dz in range(-half_r, half_r + 1):
                x, y, z = center_vx + dx, center_vy + dy, center_vz + dz
                if not (0 <= x < chunk.width and 0 <= y < chunk.height and 0 <= z < chunk.depth):
                    continue
                dist_sq = dx*dx + dy*dy + dz*dz
                if dist_sq <= (radius / voxel_size) ** 2:
                    chunk.noise_matrix[x, y, z] += value

def update_surrounding_chunks(chunks, cx, cy, cz):
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            for dz in range(-1, 2):
                nx, ny, nz = cx + dx, cy + dy, cz + dz
                if 0 <= nx < len(chunks) and 0 <= ny < len(chunks[0]) and 0 <= nz < len(chunks[0][0]):
                    regenerate_mesh(chunks[nx, ny, nz])

def regenerate_mesh(chunk):
    # [G] Standard Marching Cubes or similar geometry generation from noise matrix
    pass
```

**Parameters:**
- **Max Ray Distance:** 20 units [S1, unofficial].
- **Edit Value:** Not given in the sources. [G] Typical values depend on density scale.
- **Radius:** Not given in the sources. [G] Typical values are 1-5 voxels.
- **Chunk Size & Voxel Size:** Not given in the sources. [G] Values depend on the underlying grid layout.

**Edge Cases:**
- **Ray Miss:** If the ray does not hit a "Mesh" tagged object, the function returns immediately without modifying data [S1, unofficial].
- **Chunk Boundaries:** Local voxel indices must be clamped to `[0, chunk_size)` to prevent out-of-bounds access when the hit point lies exactly on a chunk edge [G].
- **Precision:** Floating-point precision in `hit.point` and subsequent index calculations can lead to jitter if not handled carefully [G]. Rounding or epsilon checks may be needed [G].

## Operating characteristics
- **Time Complexity:** Raycasting is $O(1)$ per interaction [G]. Voxel modification is $O(r^3)$ where $r$ is the brush radius [G]. Mesh regeneration is $O(v)$ where $v$ is the number of voxels in the affected chunk and its immediate neighbors [G].
- **Memory Complexity:** $O(1)$ auxiliary memory for the edit operation, assuming in-place modification of the chunk's noise matrix [G].
- **Strengths:** Interactive, immediate feedback. Simple to implement [G].
- **Limitations:** Limited to local edits. Performance may degrade if many chunks are regenerated simultaneously [G].
- **When to Use:** Interactive voxel sculpting tools [G].
- **When Not to Use:** Large-scale, non-interactive terrain generation [G].

## Background
This method is described in an unofficial voxel sculpting implementation that modifies noise density values based on raycast hits and regenerates chunks [S1, unofficial].

## Sources
[S1] millerc3/Marching-Cubes, https://github.com/millerc3/Marching-Cubes, fetched 2026-10-26 (unofficial)
