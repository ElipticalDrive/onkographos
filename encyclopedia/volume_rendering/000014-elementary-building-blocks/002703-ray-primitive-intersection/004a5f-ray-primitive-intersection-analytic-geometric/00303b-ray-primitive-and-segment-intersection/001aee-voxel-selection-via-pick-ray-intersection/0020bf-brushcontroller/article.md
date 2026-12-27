# BrushController

Also called: BrushController::DDAVoxelRaycast, BrushController::UpdateFromMouse

## Overview
A CPU-side controller for voxel painting and erasing that uses DDA raycasting to determine brush position and normal on the voxel grid, with a fallback to ray-AABB intersection if voxel data is unavailable [S1, unofficial]. It solves the problem of translating 2D user input into precise 3D spatial edits (addition or removal of voxels) within a discrete volumetric representation [S1, unofficial].

## How it works
**Inputs:**
- Mouse screen coordinates in NDC space, range $[-1, 1]$ [S1, unofficial].
- Camera state: `cameraPos` (vec3), `cameraForward` (vec3), `cameraRight` (vec3), `cameraUp` (vec3) [S1, unofficial].
- Camera parameters: `fov` (field of view in radians), `aspectRatio` [S1, unofficial].
- Voxel grid data: `voxelGridData` (pointer/array), `voxelGridSize` (vec3), `gridMin` (vec3), `gridMax` (vec3) [S1, unofficial].
- Interaction state: `leftButtonDown` (bool), `rightButtonDown` (bool), `scrollDelta` (float) [S1, unofficial].
- `is_erasing` (bool): True if right mouse button is down [S1, unofficial].

**Outputs:**
- `m_brushPosition` (vec3): World-space position of the brush center, clamped to grid bounds [S1, unofficial].
- `m_isPainting` (bool): True if left mouse button is down [S1, unofficial].
- `m_isErasing` (bool): True if right mouse button is down [S1, unofficial].
- `m_radius` (float): Brush radius, adjusted by scroll wheel [S1, unofficial].

**Data Structures:**
The `BrushConstants` struct passes state to shaders or internal logic. Fields are: `positionX`, `positionY`, `positionZ` (float), `radius` (float), `material` (uint32_t), `mode` (uint32_t), `shape` (uint32_t), `strength` (float), `gridSizeX`, `gridSizeY`, `gridSizeZ` (uint32_t), `seed` (uint32_t) [S1, unofficial].

**Parameters:**
- `m_radius`: Default 5.0f. Adjustable via scroll wheel [S1, unofficial].
- `m_material`: Default 3 (Stone). 0 is used for erasing (air) [S1, unofficial].
- `maxDist`: Maximum raycast distance, constant 1024.0f [S1, unofficial].
- `maxSteps`: Maximum DDA steps, constant 512 [S1, unofficial].
- `epsilon`: Small value for safe inverse direction calculation, 1e-6f [S1, unofficial].

**Steps:**
1. **Initialize Brush State:** Set `m_brushPosition` to (64.0f, 64.0f, 64.0f), `m_material` to 3, `m_radius` to 5.0f, `m_mode` to Paint, `m_shape` to Sphere [S1, unofficial].
2. **Update Input State:** Set `m_isPainting = leftButtonDown` and `m_isErasing = rightButtonDown` [S1, unofficial].
3. **Adjust Radius:** If `scrollDelta != 0.0f`, call `SetRadius(m_radius + scrollDelta)` [S1, unofficial].
4. **Calculate Ray Direction:** Compute `rayDir` from NDC coordinates:
   $$ \text{tanHalfFov} = \tan(\text{fov} \times 0.5) $$
   $$ \text{rayDir} = \text{normalize}(\text{cameraForward} + \text{cameraRight} \times \text{mouseNDC}.x \times \text{tanHalfFov} \times \text{aspectRatio} + \text{cameraUp} \times \text{mouseNDC}.y \times \text{tanHalfFov}) $$
   [S1, unofficial]
5. **Raycast:** If `voxelGridData` is not null and size > 0, perform DDA raycast from `cameraPos` along `rayDir`. If hit, set `targetVoxel`: if erasing, `targetVoxel = hitVoxel`; if painting, `targetVoxel = hitVoxel + hitNormal` [S1, unofficial]. If `voxelGridData` is null, fallback to ray-AABB intersection. If hit, set $t = \max(t_{\text{min}}, 0.0) + 10.0$, `hitPos = cameraPos + rayDir * t`, clamp to grid bounds, and set `m_brushPosition` [S1, unofficial].
6. **Set Brush Position:** Set `m_brushPosition` to `targetVoxel + (0.5, 0.5, 0.5)` and clamp to `[m_gridMin + 0.5, m_gridMax - 0.5]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_brush(mouse_ndc, camera_pos, camera_fwd, camera_right, camera_up, fov, aspect_ratio, voxel_grid, grid_size, grid_min, grid_max, is_erasing):
    max_dist = 1024.0
    max_steps = 512
    epsilon = 1e-6

    tan_half_fov = math.tan(fov * 0.5)
    ray_dir = normalize(
        camera_fwd +
        camera_right * mouse_ndc.x * tan_half_fov * aspect_ratio +
        camera_up * mouse_ndc.y * tan_half_fov
    )

    hit_voxel = None
    hit_normal = None
    target_voxel = None

    if voxel_grid is not None and grid_size.x > 0:
        # Precision fix: add 1e-4f to startPos before flooring [S1, unofficial]
        start_pos = camera_pos + vec3(1e-4, 1e-4, 1e-4)
        voxel_pos = floor(start_pos)

        step = vec3(
            1 if ray_dir.x > 0 else (-1 if ray_dir.x < 0 else 0),
            1 if ray_dir.y > 0 else (-1 if ray_dir.y < 0 else 0),
            1 if ray_dir.z > 0 else (-1 if ray_dir.z < 0 else 0)
        )
        # Division by zero guard [S1, unofficial]
        inv_ray_dir = vec3(
            1e6 if abs(ray_dir.x) < epsilon else 1.0 / ray_dir.x,
            1e6 if abs(ray_dir.y) < epsilon else 1.0 / ray_dir.y,
            1e6 if abs(ray_dir.z) < epsilon else 1.0 / ray_dir.z
        )
        delta_dist = vec3(abs(inv_ray_dir.x), abs(inv_ray_dir.y), abs(inv_ray_dir.z))

        # sideDist: distance to next voxel boundary along each axis
        side_dist = vec3(
            (voxel_pos.x + (1.0 if step.x > 0 else 0.0) - start_pos.x) * delta_dist.x if step.x != 0 else 1e6,
            (voxel_pos.y + (1.0 if step.y > 0 else 0.0) - start_pos.y) * delta_dist.y if step.y != 0 else 1e6,
            (voxel_pos.z + (1.0 if step.z > 0 else 0.0) - start_pos.z) * delta_dist.z if step.z != 0 else 1e6
        )
        dist = 0.0
        normal = vec3(0, 0, 0)

        for i in range(max_steps):
            voxel = get_voxel_at(voxel_pos, voxel_grid, grid_size)
            material = get_material_from_voxel(voxel)
            if material != 0:
                hit_voxel = voxel_pos
                hit_normal = normal
                break

            t_min = min(side_dist.x, side_dist.y, side_dist.z)
            dist += t_min
            if dist > max_dist:
                break

            if side_dist.x == t_min:
                side_dist.x += delta_dist.x
                voxel_pos.x += step.x
                normal = vec3(-step.x, 0, 0)
            elif side_dist.y == t_min:
                side_dist.y += delta_dist.y
                voxel_pos.y += step.y
                normal = vec3(0, -step.y, 0)
            else:
                side_dist.z += delta_dist.z
                voxel_pos.z += step.z
                normal = vec3(0, 0, -step.z)

        if hit_voxel is not None:
            if is_erasing:
                target_voxel = hit_voxel
            else:
                target_voxel = hit_voxel + hit_normal
    else:
        hit, t_min = ray_box_intersect(camera_pos, ray_dir, grid_min, grid_max)
        if hit:
            t = max(t_min, 0.0) + 10.0
            hit_pos = camera_pos + ray_dir * t
            target_voxel = clamp(hit_pos, grid_min, grid_max)

    if target_voxel is not None:
        brush_pos = target_voxel + vec3(0.5, 0.5, 0.5)
        m_brush_position = clamp(brush_pos, grid_min + vec3(0.5, 0.5, 0.5), grid_max - vec3(0.5, 0.5, 0.5))

def get_voxel_at(pos, grid, size):
    x, y, z = pos
    if 0 <= x < size.x and 0 <= y < size.y and 0 <= z < size.z:
        return grid[x + y * size.x + z * size.x * size.y]
    return 0

def get_material_from_voxel(voxel):
    return voxel & 0xFF

def ray_box_intersect(origin, direction, box_min, box_max):
    t_min = -1e6
    t_max = 1e6
    for i in range(3):
        if abs(direction[i]) < 1e-6:
            if origin[i] < box_min[i] or origin[i] > box_max[i]:
                return False, 0.0
        else:
            t1 = (box_min[i] - origin[i]) / direction[i]
            t2 = (box_max[i] - origin[i]) / direction[i]
            t_lo = min(t1, t2)
            t_hi = max(t1, t2)
            t_min = max(t_min, t_lo)
            t_max = min(t_max, t_hi)
            if t_min > t_max:
                return False, 0.0
    return True, t_min
```

## Subtopics

### [Voxel Grid Edit via Raycasting](3190-voxel-grid-edit-via-raycasting.md)
This method enables dynamic modification of a voxel grid by casting rays from screen-space mouse coordinates into the 3D world to determine interaction points. It solves the problem of translating 2D user input into precise 3D spatial edits (addition or removal of voxels) within a discrete volumetric representation. It is chosen when direct voxel manipulation is required rather than selection definition. Link: [Voxel Grid Edit via Raycasting](3190-voxel-grid-edit-via-raycasting.md).

### [Volume Painting for Selection](6454-volume-painting-for-selection.md)
Volume Painting for Selection is a 3D volumetric painting approach for selection definition where a user clicks on the image plane, casting a ray into the volume to find the first non-transparent voxel, then drawing a 3D Gaussian brush into the selection volume. It differs from [Voxel Grid Edit via Raycasting](3190-voxel-grid-edit-via-raycasting.md) by focusing on defining a fuzzy selection envelope via additive/subtractive painting rather than direct voxel modification, and from its parent [BrushController](2362-brushcontroller.md) by providing the specific interaction logic for brush placement and composition. Link: [Volume Painting for Selection](6454-volume-painting-for-selection.md).

### Voxel Edits
A GPU-based variant where a single compute shader thread computes the ray intersection with the world, writing the result to a small storage buffer [S2, unofficial]. A second shader then places a ball of voxels based on the selected material around the found intersection position [S2, unofficial]. This approach avoids moving voxel data to the CPU and handles virtually unlimited voxel edits within world boundaries [S2, unofficial].

## Operating characteristics
- **Time Complexity:** O(D) where D is the number of voxels traversed along the ray, bounded by `maxSteps` (512) [S1, unofficial].
- **Memory Complexity:** O(1) for the controller state, plus O(N) for the voxel grid data [S1, unofficial].
- **Performance:** The DDA traversal is efficient for sparse grids. The fallback to ray-AABB is O(1) but less precise for voxel-specific interaction [S1, unofficial].
- **Strengths:** Precise voxel-level interaction; handles both painting and erasing modes; robust fallback for empty grids [S1, unofficial].

## Background
Originating from the VENPOD project, a DirectX 12 voxel rendering tech demo, the BrushController implements CPU-side interaction logic for sparse voxel grids [S1, unofficial]. It was developed to allow users to edit the voxel world directly via mouse input, leveraging DDA raycasting for precision [S1, unofficial]. The method is part of a broader ecosystem including sparse streaming, GPU terrain generation, and cellular automata simulation [S1, S2, unofficial].

## Sources
[S1] asajid2-cell/voxelrender, https://github.com/asajid2-cell/voxelrender, fetched 2026-10-27 (unofficial)
[S2] Ray-Marched Voxel Simulation - Joris Rijsdijk, https://www.jorisar.nl/blog/VoxelPlayground/, fetched 2026-10-25 (unofficial)
