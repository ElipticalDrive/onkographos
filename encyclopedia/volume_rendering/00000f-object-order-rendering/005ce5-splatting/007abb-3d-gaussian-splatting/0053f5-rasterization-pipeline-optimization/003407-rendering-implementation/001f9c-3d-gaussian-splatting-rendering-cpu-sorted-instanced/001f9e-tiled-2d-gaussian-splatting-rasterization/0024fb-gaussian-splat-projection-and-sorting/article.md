# Gaussian Splat Projection and Sorting

Also called: Staging Splats

## Overview
Gaussian Splat Projection and Sorting is a GPU compute shader pass that projects 3D Gaussian splats into 2D screen space, culls invisible splats, computes view-dependent lighting, and prepares data for tile-based sorting [S1, unofficial]. It differs from its parent [Tiled 2D Gaussian Splatting Rasterization](2061-tiled-2d-gaussian-splatting-rasterization.md) by handling the geometric projection, visibility culling, and sorting key generation, whereas the parent handles the actual pixel-level rasterization within tiles [G]. It differs from [Gaussian Splat View Data Calculation](10400-gaussian-splat-view-data-calculation.md) by focusing on the projection and sorting preparation rather than the evaluation of appearance (SH) and 4D state resolution, although both may coexist in different pipeline implementations [G].

## How it works
**Inputs and Outputs:**
- **Inputs:**
  - `SplatsBuffer`: Array of `Splat` structs (std430) [S1, unofficial].
  - `SplatInstanceIdsBuffer`: Array of `uvec2` where `x` is the unique instance ID and `y` is the index into `SplatsBuffer` [S1, unofficial].
  - `InstanceTransformsBuffer`: Array of `mat4` model matrices [S1, unofficial].
  - `Uniforms`: `camera_pos` (vec3), `time` (float), `dims` (ivec2, texture size), `point_count` (int), `light_count` (int) [S1, unofficial].
  - `LightRigBuffer`: Array of `vec4` lights [S1, unofficial].
  - `InstanceRelightBuffer`: Array of `vec4` per instance [S1, unofficial].
- **Outputs:**
  - `CulledBuffer`: Array of `RasterizeData` structs containing projected data for visible splats [S1, unofficial].
  - `SortKeysBuffer`: Array of `uint` keys for radix sort [S1, unofficial].
  - `SortValuesBuffer`: Array of `uint` values (original splat indices) [S1, unofficial].
  - `Histograms`: `sort_buffer_size` (atomic counter) and histogram data [S1, unofficial].

**Data Structures:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```glsl
struct Splat {
    vec3 position;
    float time;
    float covariance[6]; // Top triangle of symmetric 3x3 matrix
    float opacity;
    float _pad;
    float sh_coefficients[16*3]; // SH coefficients, degree 3
};

struct RasterizeData {
    vec2 image_pos;
    vec2 pos_xy;
    vec3 conic; // Inverse 2D covariance: (cov_z, -cov_xy, cov_x) / det
    float pos_z;
    vec4 color; // RGB + opacity
    vec4 depth_data; // z-depth info
};
```

**Constants:**
- `TILE_SIZE`: 16 [S1, unofficial].
- `SH_C0` to `SH_C3_6`: Spherical harmonic constants [S1, unofficial].
- `DECODE_COVARIANCE(c)`: Reconstructs `mat3` from 6 floats: `mat3(c[0], c[1], c[2], c[1], c[3], c[4], c[2], c[4], c[5])` [S1, unofficial].

**Steps:**
1. **Initialization:** Get `gl_GlobalInvocationID.x`. If `id >= point_count`, return [S1, unofficial].
2. **Barrier:** Synchronize workgroup [S1, unofficial].
3. **Instance Data:** Retrieve `instance_id = splat_instance_data[id].x` and `unique_splat_index = splat_instance_data[id].y` [S1, unofficial].
4. **Load Data:** Load `splat = splat_buffer[unique_splat_index]` and `model_matrix = instance_model_matrices[instance_id]` [S1, unofficial].
5. **Visibility Check:** If `model_matrix[0][3] < 0.5`, return. Set `model_matrix[0][3] = 0.0` [S1, unofficial].
6. **Frustum Culling:** Compute `world_covariance = object_linear * DECODE_COVARIANCE(splat.covariance) * transpose(object_linear)` [S1, unofficial]. Compute `world_pos = model_matrix * vec4(splat.position, 1.0)` [S1, unofficial]. Compute `view_pos = view_matrix * world_pos` [S1, unofficial]. Compute `clip_pos = projection_matrix * view_pos` [S1, unofficial]. Set `view_bounds = clip_pos.w * 1.2` [S1, unofficial]. If `any(clip_pos.xyz < vec3(-view_bounds, -view_bounds, 0.0))` or `any(clip_pos.xyz > vec3(view_bounds, view_bounds, clip_pos.w))`, return [S1, unofficial].
7. **Time Animation:** Compute `splat_time = time - splat.time` [S1, unofficial]. Compute `time_factor = ease_out_cubic(clamp(splat_time, 0, 1))` [S1, unofficial]. Compute `time_factor_late = ease_out_cubic(clamp(splat_time - 0.35, 0, 1))` [S1, unofficial]. Compute `splat_opacity = splat.opacity * time_factor_late * time_factor_late` [S1, unofficial]. Compute `splat_scale = mix(2.0, 1.0, time_factor_late)` [S1, unofficial]. `ease_out_cubic(x) = 1.0 - pow(1.0 - x, 3.0)` [S1, unofficial].
8. **Project Covariance:** Compute `cov_3d = world_covariance * splat_scale^2` [S1, unofficial]. Compute `tan_fov_inv = vec2(projection_matrix[0][0], projection_matrix[1][1])` [S1, unofficial]. Compute `focal = (dims - 1) * 0.5 * tan_fov_inv * (-1.0 / view_pos.z)` [S1, unofficial]. Clamp `mean.xy = clamp(view_pos.xy * (-1.0 / view_pos.z), -tan_fov * 1.3, tan_fov * 1.3)` [S1, unofficial]. Compute `jacobian = mat3(focal.x, 0, 0, 0, focal.y, 0, focal.x * mean.x, focal.y * mean.y, 0)` [S1, unofficial]. Compute `screen_transform = jacobian * view_matrix[:3, :3]` [S1, unofficial]. Compute `cov_2d = screen_transform * cov_3d * transpose(screen_transform)` [S1, unofficial]. Result: `vec3(cov_2d[0][0] + 0.3, cov_2d[0][1], cov_2d[1][1] + 0.3)` [S1, unofficial].
9. **Determinant Check:** `det = covariance.x * covariance.z - covariance.y * covariance.y`. If `det == 0.0`, return [S1, unofficial].
10. **Eigenvalues:** `mid = 0.5 * (covariance.x + covariance.z)`. `eigenvalues = mid + vec2(1, -1) * sqrt(max(0.1, mid * mid - det))`. If `any(eigenvalues < 0)`, return [S1, unofficial].
11. **Image Position:** `ndc_pos = clip_pos.xyz / clip_pos.w`. `image_pos = ((ndc_pos.xy + 1.0) * 0.5 - vec2(1, 0.75) * (1.0 - time_factor)) * (dims - 1)` [S1, unofficial].
12. **Radius:** `radius = pow(splat_opacity, 0.2) * 2.5 * sqrt(max(eigenvalues.x, eigenvalues.y))` [S1, unofficial].
13. **Tile Bounds:** `grid_size = (dims + TILE_SIZE - 1) / TILE_SIZE`. `rect_bounds = get_rect(image_pos, radius, grid_size)` [S1, unofficial]. `get_rect` returns `uvec4(clamp((image_pos - radius) / TILE_SIZE, vec2(0), grid_size), clamp(ceil((image_pos + radius) / TILE_SIZE), vec2(0), grid_size))` [S1, unofficial].
14. **Tile Count:** `num_tiles_touched = (rect_bounds.z - rect_bounds.x) * (rect_bounds.w - rect_bounds.y)`. If `num_tiles_touched == 0`, return [S1, unofficial].
15. **Atomic Sort Buffer:** `buffer_size = atomicAdd(sort_buffer_size, num_tiles_touched)`. `sort_buffer_offset = buffer_size` [S1, unofficial].
16. **View Direction:** `view_dir = normalize(inverse(object_linear) * (world_pos.xyz - camera_pos))` [S1, unofficial].
17. **Base Color:** `base_color = get_color(view_dir, splat.sh_coefficients)`. Evaluates SH up to degree 3 [S1, unofficial].
18. **Relighting:** If `instance_relight[instance_id * 2].w > 0.5`: If `instance_relight[instance_id * 2].z > 0.5`, `base_color = max(0.0, 0.5 + splat.sh_coefficients[0..2] * SH_C0)`. Else, `base_color *= relight_factor(unique_splat_index, world_pos.xyz, object_linear, relight.x, relight.y, instance_relight[instance_id*2+1].rgb)` [S1, unofficial].
19. **Fill RasterizeData:** `data.image_pos = image_pos`. `data.conic = vec3(covariance.z, -covariance.y, covariance.x) / det`. `data.color = vec4(base_color, splat_opacity)`. `data.pos_xy = world_pos.xy`. `data.pos_z = world_pos.z`. `data.depth_data = vec4(-view_pos.z, 0, 0, 0)`. Write to `culled_buffer[id]` [S1, unofficial].
20. **Sorting Keys:** `view_depth = max(0.0, clip_pos.w)`. `depth01 = view_depth / (1.0 + view_depth)`. `depth = uint(depth01 * 65535.0) & 0xFFFF`. Loop `y` from `rect_bounds.y` to `rect_bounds.w`, `x` from `rect_bounds.x` to `rect_bounds.z`: `tile_id = y * grid_size.x + x`. `key = (tile_id << 16) | depth`. `sort_keys[sort_buffer_offset] = key`. `sort_values[sort_buffer_offset] = id`. `sort_buffer_offset++` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
TILE_SIZE = 16
SH_C0 = 0.28209479177387814

def gaussian_splat_projection_and_sorting(id, point_count, splat_buffer, instance_data, model_matrices, view_matrix, projection_matrix, camera_pos, time, dims, light_rig, instance_relight, sort_buffer_size, sort_keys, sort_values, culled_buffer, tan_fov):
    if id >= point_count:
        return

    instance_id = instance_data[id].x
    unique_splat_index = instance_data[id].y

    splat = splat_buffer[unique_splat_index]
    model_matrix = model_matrices[instance_id]

    # Visibility check
    if model_matrix[0][3] < 0.5:
        return
    model_matrix[0][3] = 0.0

    # Frustum culling
    object_linear = model_matrix[:3, :3]
    world_covariance = object_linear @ decode_covariance(splat.covariance) @ object_linear.T
    world_pos = model_matrix @ vec4(splat.position, 1.0)
    view_pos = view_matrix @ world_pos
    clip_pos = projection_matrix @ view_pos
    view_bounds = clip_pos.w * 1.2
    if any(clip_pos.xyz < vec3(-view_bounds, -view_bounds, 0.0)) or any(clip_pos.xyz > vec3(view_bounds, view_bounds, clip_pos.w)):
        return

    # Time animation
    splat_time = time - splat.time
    time_factor = ease_out_cubic(clamp(splat_time, 0, 1))
    time_factor_late = ease_out_cubic(clamp(splat_time - 0.35, 0, 1))
    splat_opacity = splat.opacity * time_factor_late * time_factor_late
    splat_scale = mix(2.0, 1.0, time_factor_late)

    # Project covariance
    cov_3d = world_covariance * (splat_scale ** 2)
    tan_fov_inv = vec2(projection_matrix[0][0], projection_matrix[1][1])
    focal = (vec2(dims[0] - 1, dims[1] - 1) * 0.5) * tan_fov_inv * (-1.0 / view_pos.z)
    mean_xy = clamp(view_pos.xy * (-1.0 / view_pos.z), -tan_fov * 1.3, tan_fov * 1.3)
    jacobian = mat3(focal.x, 0, 0, 0, focal.y, 0, focal.x * mean_xy.x, focal.y * mean_xy.y, 0)
    screen_transform = jacobian @ view_matrix[:3, :3]
    cov_2d = screen_transform @ cov_3d @ screen_transform.T
    covariance = vec3(cov_2d[0][0] + 0.3, cov_2d[0][1], cov_2d[1][1] + 0.3)

    # Determinant and eigenvalues
    det = covariance.x * covariance.z - covariance.y ** 2
    if det == 0.0:
        return
    mid = 0.5 * (covariance.x + covariance.z)
    eigenvalues = mid + vec2(1, -1) * sqrt(max(0.1, mid ** 2 - det))
    if any(eigenvalues < 0):
        return

    # Image position
    ndc_pos = clip_pos.xyz / clip_pos.w
    image_pos = ((ndc_pos.xy + 1.0) * 0.5 - vec2(1, 0.75) * (1.0 - time_factor)) * vec2(dims[0] - 1, dims[1] - 1)

    # Radius
    radius = (splat_opacity ** 0.2) * 2.5 * sqrt(max(eigenvalues.x, eigenvalues.y))

    # Tile bounds
    grid_size_x = (dims[0] + TILE_SIZE - 1) // TILE_SIZE
    grid_size_y = (dims[1] + TILE_SIZE - 1) // TILE_SIZE
    rect_bounds = get_rect(image_pos, radius, grid_size_x, grid_size_y)
    num_tiles_touched = (rect_bounds.z - rect_bounds.x) * (rect_bounds.w - rect_bounds.y)
    if num_tiles_touched == 0:
        return

    # Atomic sort buffer
    buffer_size = atomic_add(sort_buffer_size, num_tiles_touched)
    sort_buffer_offset = buffer_size

    # View direction and color
    view_dir = normalize(inverse(object_linear) @ (world_pos.xyz - camera_pos))
    base_color = get_color(view_dir, splat.sh_coefficients)

    # Relighting
    if instance_relight[instance_id * 2].w > 0.5:
        if instance_relight[instance_id * 2].z > 0.5:
            base_color = max(0.0, 0.5 + splat.sh_coefficients[0:3] * SH_C0)
        else:
            base_color *= relight_factor(unique_splat_index, world_pos.xyz, object_linear, instance_relight[instance_id * 2].xyz)

    # Fill RasterizeData
    data = RasterizeData()
    data.image_pos = image_pos
    data.conic = vec3(covariance.z, -covariance.y, covariance.x) / det
    data.color = vec4(base_color, splat_opacity)
    data.pos_xy = world_pos.xy
    data.pos_z = world_pos.z
    data.depth_data = vec4(-view_pos.z, 0, 0, 0)
    culled_buffer[id] = data

    # Sorting keys
    view_depth = max(0.0, clip_pos.w)
    depth01 = view_depth / (1.0 + view_depth)
    depth = int(depth01 * 65535.0) & 0xFFFF
    for y in range(rect_bounds.y, rect_bounds.w):
        for x in range(rect_bounds.x, rect_bounds.z):
            tile_id = y * grid_size_x + x
            key = (tile_id << 16) | depth
            sort_keys[sort_buffer_offset] = key
            sort_values[sort_buffer_offset] = id
            sort_buffer_offset += 1

def decode_covariance(c):
    return mat3(c[0], c[1], c[2], c[1], c[3], c[4], c[2], c[4], c[5])

def ease_out_cubic(x):
    return 1.0 - (1.0 - x) ** 3

def get_rect(image_pos, radius, grid_size_x, grid_size_y):
    min_x = clamp((image_pos.x - radius) / TILE_SIZE, 0, grid_size_x)
    min_y = clamp((image_pos.y - radius) / TILE_SIZE, 0, grid_size_y)
    max_x = clamp(ceil((image_pos.x + radius) / TILE_SIZE), 0, grid_size_x)
    max_y = clamp(ceil((image_pos.y + radius) / TILE_SIZE), 0, grid_size_y)
    return uvec4(min_x, min_y, max_x, max_y)

def get_color(view_dir, sh_coeffs):
    # Evaluates SH up to degree 3 using constants SH_C0..SH_C3_6 and coefficients from splat.sh_coefficients [S1, unofficial]
    # Standard SH evaluation implementation omitted for brevity [G]
    return vec3(0.0)

def relight_factor(unique_splat_index, world_pos, object_linear, relight_params):
    # Not given in the sources [G]
    return 1.0

class RasterizeData:
    def __init__(self):
        self.image_pos = vec2(0, 0)
        self.pos_xy = vec2(0, 0)
        self.conic = vec3(0, 0, 0)
        self.pos_z = 0.0
        self.color = vec4(0, 0, 0, 0)
        self.depth_data = vec4(0, 0, 0, 0)
```

**Parameters:**
- `TILE_SIZE`: 16 [S1, unofficial].
- `SH_C0` to `SH_C3_6`: Spherical harmonic constants [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Use `float` for covariance and depth calculations. Clamp values to avoid NaNs [S1, unofficial].
- **Boundaries:** Handle edge cases where `det` is zero or eigenvalues are negative [S1, unofficial].
- **Degenerate Input:** If `num_tiles_touched` is zero, skip the splat [S1, unofficial].

## Subtopics

### [Gaussian Splat View Data Calculation](10400-gaussian-splat-view-data-calculation.md)
A GPU compute shader that transforms Gaussian splats to screen space, evaluates view-dependent spherical harmonics, and handles 4D temporal or native 4D transformations per frame.

## Operating characteristics
- **Time Complexity:** O(N) for N splats, with additional O(T) for tile sorting preparation, where T is the number of tiles touched [G].
- **Memory Complexity:** O(N) for `CulledBuffer`, O(T) for `SortKeysBuffer` and `SortValuesBuffer` [G].
- **Performance:** Efficient for large numbers of splats due to parallel compute shader execution [G].
- **Strengths:** Handles complex transformations, lighting, and sorting in a single pass [G].
- **Limitations:** Requires careful tuning of parameters like `TILE_SIZE` and `view_bounds` [G].

## Background
Originated in the context of 3D Gaussian Splatting rendering pipelines, specifically in implementations like [S1, unofficial] and [S2]. It is used to prepare splats for efficient tile-based rasterization [S1, unofficial][S2].

## Sources
[S1] ReconWorldLab/godot-gaussian-splatting, https://github.com/ReconWorldLab/godot-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S2] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
