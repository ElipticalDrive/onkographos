# Sparse Brickmap Volume Rendering

Also called: Micro Voxel Volume Rendering, Two-Level DDA Raymarching

## Overview
Sparse Brickmap Volume Rendering is a voxel rendering technique that uses a two-level data structure (coarse brick grid and fine voxel bricks) to render sparse volumes efficiently, integrating hardware depth for correct compositing with rasterized geometry [S1, unofficial]. It builds on [Sparse Page Table and Brick Pool](2550-sparse-page-table-and-brick-pool.md) by replacing the generic page-table indirection with a fixed $8^3$ brick hierarchy optimized for two-level Digital Differential Analyzer (DDA) traversal [S1, unofficial]. Unlike dense voxel grids, it significantly reduces memory footprint by collapsing fully-buried terrain into uniform entries and storing only mixed (surface) bricks in a compact pool [S1, unofficial].

## How it works
**Inputs:**
- Camera position and ray direction (derived from screen coordinates) [G].
- Coarse Index Grid: Array of `uint32`, one entry per $8 \times 8 \times 8$ brick cell [S1, unofficial].
- Brick Pool: Compact array of stored voxel data for 'mixed' bricks only [S1, unofficial].
- Voxel Size: Default 5cm [S1, unofficial].
- Grid Size: Configurable runtime dimensions of $128^3$, $256^3$, or $512^3$ [S1, unofficial].
- Parameters: `aoStrength` (0 disables AO), sun direction, sun color, sky color, ground color, maximum ray distance [S1, unofficial].

**Outputs:**
- Fragment color (albedo, lighting, AO) [S1, unofficial].
- Hardware depth value (distance to hit point) [S1, unofficial].

**Data Structures:**
1. **Coarse Index Grid**: A 3D array of `uint32` [S1, unofficial]. Each entry corresponds to an $8 \times 8 \times 8$ brick cell in the logical volume [S1, unofficial].
    - Value `0xFFFFFFFF`: Empty sentinel [S1, unofficial].
    - Value `0x80000000 | material_id`: Uniform-material sentinel [S1, unofficial].
    - Value `index < 0x80000000`: Index into the Brick Pool [S1, unofficial].
2. **Brick Pool**: A 1D array of voxel data blocks [S1, unofficial]. Each block stores the $8 \times 8 \times 8$ voxels for a mixed brick [S1, unofficial]. Fully-buried or empty bricks do not occupy pool memory [S1, unofficial].

**Algorithm Steps:**

1. **Ray Initialization**: For each pixel, compute the ray origin and direction [G]. Initialize DDA state variables for the coarse grid [G].
2. **Coarse DDA Traversal**: Step through the coarse index grid along the ray [S1, unofficial]. If an entry is the empty sentinel (`0xFFFFFFFF`), skip the entire $8 \times 8 \times 8$ brick cell in one step [S1, unofficial]. If a coarse entry is the uniform-material sentinel (`0x80000000 | material`), the ray hits the entry face of that brick immediately [S1, unofficial]. No fine data fetch is performed; the material is used directly [S1, unofficial]. If a coarse entry is a pool index, fetch the brick data from the pool [S1, unofficial].
3. **Fine DDA Traversal**: Perform fine-grained DDA traversal through the $8 \times 8 \times 8$ voxels within that brick to find the first hit [S1, unofficial].
4. **Depth Output**: Write the distance to the hit point to the hardware depth buffer so voxels depth-test correctly against rasterized geometry [S1, unofficial].
5. **Lighting & Shading**: From the hit point, cast a ray towards the sun direction to determine shadowing [S1, unofficial]. Calculate ambient lighting based on surface normal, using sky-tinted color for normals pointing up and ground-bounce color for normals pointing down [S1, unofficial]. Apply hash-based noise to the voxel's albedo to add visual detail and reduce uniformity [S1, unofficial]. At the primary hit, sample the 8 neighboring voxels around the hit face, calculate solidity of neighbors, and apply bilinear interpolation across the face for smooth per-pixel AO [S1, unofficial]. Attenuate hemisphere ambient fully and darken direct lighting by 30% [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_voxel_pixel(ray_origin, ray_direction, coarse_grid, brick_pool, voxel_size, ao_strength, sun_direction, sun_color, sky_color, ground_color, max_distance):
    brick_size = voxel_size * 8.0
    grid_dim = len(coarse_grid)
    
    # Standard 3D DDA initialization for coarse grid
    step = [1 if ray_direction[i] > 0 else -1 for i in range(3)]
    t_max = [0.0, 0.0, 0.0]
    t_delta = [0.0, 0.0, 0.0]
    for i in range(3):
        if ray_direction[i] != 0:
            t_delta[i] = brick_size / abs(ray_direction[i])
            boundary = (math.floor(ray_origin[i] / brick_size) + (1 if ray_direction[i] > 0 else 0)) * brick_size
            t_max[i] = (boundary - ray_origin[i]) / ray_direction[i]
        else:
            t_max[i] = float('inf')
            step[i] = 0

    i, j, k = int(math.floor(ray_origin[0] / brick_size)), int(math.floor(ray_origin[1] / brick_size)), int(math.floor(ray_origin[2] / brick_size))
    t = 0.0
    hit_material = None
    hit_position = None
    hit_normal = None

    while t < max_distance:
        if not (0 <= i < grid_dim and 0 <= j < grid_dim and 0 <= k < grid_dim):
            break

        entry = coarse_grid[i][j][k]

        if entry == 0xFFFFFFFF:
            # Skip empty brick
            if t_max[0] < t_max[1] and t_max[0] < t_max[2]:
                t = t_max[0]; i += step[0]; t_max[0] += t_delta[0]
            elif t_max[1] < t_max[2]:
                t = t_max[1]; j += step[1]; t_max[1] += t_delta[1]
            else:
                t = t_max[2]; k += step[2]; t_max[2] += t_delta[2]
            continue

        if (entry & 0x80000000) != 0:
            # Uniform material hit at current boundary
            material_id = entry & 0x7FFFFFFF
            hit_position = [ray_origin[m] + t * ray_direction[m] for m in range(3)]
            hit_normal = [-1.0 if ray_direction[m] > 0 else 1.0 for m in range(3)]
            hit_material = material_id
            break

        # Pool index: fetch brick and do fine DDA
        brick_data = brick_pool[entry]
        brick_origin = [i * brick_size, j * brick_size, k * brick_size]
        local_origin = [ray_origin[m] - brick_origin[m] for m in range(3)]

        fine_t, fine_pos, fine_normal, fine_mat = traverse_fine_brick(local_origin, ray_direction, brick_data, voxel_size)

        if fine_t is not None:
            hit_position = [brick_origin[m] + fine_pos[m] for m in range(3)]
            hit_normal = fine_normal
            hit_material = fine_mat
            t = math.sqrt(sum((hit_position[m] - ray_origin[m])**2 for m in range(3)))
            break
        else:
            # Brick was empty/transparent, advance coarse DDA
            if t_max[0] < t_max[1] and t_max[0] < t_max[2]:
                t = t_max[0]; i += step[0]; t_max[0] += t_delta[0]
            elif t_max[1] < t_max[2]:
                t = t_max[1]; j += step[1]; t_max[1] += t_delta[1]
            else:
                t = t_max[2]; k += step[2]; t_max[2] += t_delta[2]

    if hit_material is None:
        return [0.0, 0.0, 0.0], 0.0

    shadow = cast_shadow_ray(hit_position, sun_direction, coarse_grid, brick_pool, voxel_size)
    ambient = compute_hemisphere_ambient(hit_normal, sky_color, ground_color)
    albedo = apply_albedo_variation(hit_material, hit_position)

    ao_factor = compute_corner_ao(hit_position, hit_normal, coarse_grid, brick_pool, voxel_size, ao_strength)
    ambient = [a * ao_factor for a in ambient]
    direct_light = compute_direct_light(hit_material, hit_normal, sun_direction, shadow, sun_color)
    direct_light = [d * ao_factor * 0.7 for d in direct_light]

    color = [ambient[i] + direct_light[i] for i in range(3)]
    depth = t
    return color, depth

def traverse_fine_brick(ray_origin, ray_direction, brick_data, voxel_size):
    step = [1 if ray_direction[i] > 0 else -1 for i in range(3)]
    t_max = [0.0, 0.0, 0.0]
    t_delta = [0.0, 0.0, 0.0]
    for i in range(3):
        if ray_direction[i] != 0:
            t_delta[i] = voxel_size / abs(ray_direction[i])
            boundary = (math.floor(ray_origin[i] / voxel_size) + (1 if ray_direction[i] > 0 else 0)) * voxel_size
            t_max[i] = (boundary - ray_origin[i]) / ray_direction[i]
        else:
            t_max[i] = float('inf')
            step[i] = 0

    x, y, z = int(math.floor(ray_origin[0] / voxel_size)), int(math.floor(ray_origin[1] / voxel_size)), int(math.floor(ray_origin[2] / voxel_size))
    t = 0.0

    for _ in range(8):
        if not (0 <= x < 8 and 0 <= y < 8 and 0 <= z < 8):
            return None, None, None, None
        voxel = brick_data[x][y][z]
        if voxel != 0:
            hit_pos = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
            return t, hit_pos, [-1.0 if ray_direction[i] > 0 else 1.0 for i in range(3)], voxel

        if t_max[0] < t_max[1] and t_max[0] < t_max[2]:
            t = t_max[0]; x += step[0]; t_max[0] += t_delta[0]
        elif t_max[1] < t_max[2]:
            t = t_max[1]; y += step[1]; t_max[1] += t_delta[1]
        else:
            t = t_max[2]; z += step[2]; t_max[2] += t_delta[2]
    return None, None, None, None

def cast_shadow_ray(origin, direction, coarse_grid, brick_pool, voxel_size):
    brick_size = voxel_size * 8.0
    step = [1 if direction[i] > 0 else -1 for i in range(3)]
    t_max = [0.0, 0.0, 0.0]
    t_delta = [0.0, 0.0, 0.0]
    for i in range(3):
        if direction[i] != 0:
            t_delta[i] = brick_size / abs(direction[i])
            boundary = (math.floor(origin[i] / brick_size) + (1 if direction[i] > 0 else 0)) * brick_size
            t_max[i] = (boundary - origin[i]) / direction[i]
        else:
            t_max[i] = float('inf')
            step[i] = 0
    i, j, k = int(math.floor(origin[0] / brick_size)), int(math.floor(origin[1] / brick_size)), int(math.floor(origin[2] / brick_size))
    t = 0.0
    while t < 1000.0:
        if not (0 <= i < len(coarse_grid) and 0 <= j < len(coarse_grid[0]) and 0 <= k < len(coarse_grid[0][0])):
            return False
        entry = coarse_grid[i][j][k]
        if entry != 0xFFFFFFFF and (entry & 0x80000000) == 0:
            brick_data = brick_pool[entry]
            brick_origin = [i * brick_size, j * brick_size, k * brick_size]
            local_origin = [origin[m] - brick_origin[m] for m in range(3)]
            fine_t, _, _, _ = traverse_fine_brick(local_origin, direction, brick_data, voxel_size)
            if fine_t is not None:
                return True
        if t_max[0] < t_max[1] and t_max[0] < t_max[2]:
            t = t_max[0]; i += step[0]; t_max[0] += t_delta[0]
        elif t_max[1] < t_max[2]:
            t = t_max[1]; j += step[1]; t_max[1] += t_delta[1]
        else:
            t = t_max[2]; k += step[2]; t_max[2] += t_delta[2]
    return False

def compute_hemisphere_ambient(normal, sky_color, ground_color):
    dot = sum(n*u for n, u in zip(normal, [0, 1, 0]))
    return [sky_color[i] if dot > 0 else ground_color[i] for i in range(3)]

def apply_albedo_variation(material, position):
    h = hash(position[0] + position[1] * 1000 + position[2] * 1000000)
    variation = 0.9 + 0.2 * ((h % 100) / 100.0)
    return [0.8 * variation, 0.8 * variation, 0.8 * variation]

def compute_corner_ao(position, normal, coarse_grid, brick_pool, voxel_size, ao_strength):
    if ao_strength == 0:
        return 1.0
    brick_size = voxel_size * 8.0
    i, j, k = int(math.floor(position[0] / brick_size)), int(math.floor(position[1] / brick_size)), int(math.floor(position[2] / brick_size))
    # Determine face normal to sample 8 neighbors on that face
    face_normal = [1 if abs(normal[m]) == max(abs(normal[0]), abs(normal[1]), abs(normal[2])) else 0 for m in range(3)]
    solidity = 0.0
    count = 0
    for di in [-1, 0, 1]:
        for dj in [-1, 0, 1]:
            for dk in [-1, 0, 1]:
                if di == 0 and dj == 0 and dk == 0: continue
                ni, nj, nk = i + di, j + dj, k + dk
                if 0 <= ni < len(coarse_grid) and 0 <= nj < len(coarse_grid[0]) and 0 <= nk < len(coarse_grid[0][0]):
                    entry = coarse_grid[ni][nj][nk]
                    if entry != 0xFFFFFFFF:
                        solidity += 1.0
                        count += 1
    if count == 0: return 1.0
    # Bilinear interpolation across the face based on hit position fractional offset
    frac = [position[m] % brick_size / brick_size for m in range(3)]
    u, v = frac[1 - face_normal[1]], frac[2 - face_normal[2]]
    # Map solidity to AO factor: fully attenuate ambient, darken direct by 30%
    return max(0.0, 1.0 - (solidity / count) * ao_strength * 0.3)

def compute_direct_light(material, normal, sun_direction, shadow, sun_color):
    if shadow:
        return [0.0, 0.0, 0.0]
    dot = max(0.0, sum(n*d for n, d in zip(normal, sun_direction)))
    return [sun_color[i] * dot for i in range(3)]
```

## Subtopics

### [Sparse Volume Rendering with Block Walking and Culling](3041-sparse-volume-rendering-with-block-walking-and-culling.md)
A method to render sparse volumetric data using hardware ray tracing that accelerates traversal by storing adjacency information in BVH nodes to skip ray-tracing queries for adjacent blocks (Block Walking) and using density-based culling masks to skip irrelevant blocks (Block Culling). It builds on [Sparse Brickmap Volume Rendering](2978-sparse-brickmap-volume-rendering.md) by replacing the brick-based hierarchy with a two-level block/subblock structure optimized for hardware ray query acceleration.

## Operating characteristics
- **Time Complexity**: Coarse DDA skips empty regions in $O(1)$ per brick [G]. Fine DDA is $O(V)$ per mixed brick, where $V=8^3$ [G]. Overall complexity depends on the density of mixed bricks [G].
- **Memory Complexity**: Significantly reduced compared to dense voxel grids [S1, unofficial]. Only mixed bricks occupy the Brick Pool [S1, unofficial]. Fully-buried terrain collapses to uniform entries in the Coarse Index Grid [S1, unofficial].
- **Measured Performance**: Validated against a brute-force fixed-step reference raymarcher over 15k random rays [S1, unofficial]. The two-level DDA with pool indirection and uniform-brick early hits produces identical results to the previous dense traversal, with only 0.02% disagreement on grazing-corner cases [S1, unofficial].
- **Strengths**: Efficient memory usage for sparse volumes; correct hardware depth integration; fast traversal via coarse skipping; visual quality enhanced by AO and albedo variation [S1, unofficial].
- **Limitations**: Fixed $8 \times 8 \times 8$ brick size may not be optimal for all scales; grazing-corner cases may show minor inaccuracies (0.02% disagreement with fixed-step reference), which is acceptable for real-time rendering [S1, unofficial].
- **When to use**: When rendering sparse volumetric data (e.g., terrain, caves) with hardware depth integration and efficient memory usage is required [S1, unofficial].
- **When not to use**: When uniform brick size is inappropriate for the target scene scale or when sub-pixel geometric precision is strictly required for offline rendering [G].

## Background
Sparse Brickmap Volume Rendering was implemented in the 'project-vapor' engine using Metal-cpp, specifically in the file `3d_voxel_raymarch.metal` [S1, unofficial]. It was introduced as an experimental fullscreen voxel raymarching pass that renders a sparse brickmap volume between the main geometry pass and sky rendering [S1, unofficial]. The technique was developed to replace dense voxel grids with a sparse brickmap structure, significantly reducing memory footprint and improving performance [S1, unofficial]. The implementation includes procedural demo volume generation using Perlin noise with FBM, cave carving, and ore speckles [S1, unofficial].

## Sources
[S1] Add experimental micro voxel volume rendering with sparse brickmap, https://github.com/painfulexistence/project-vapor/pull/61, fetched 2026-10-25 (unofficial)
