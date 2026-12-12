# Real-Time Volumetric Shadows using 1D Min-Max Mipmaps

Also called: 1D Min-Max Mipmap Volumetric Shadows

## Overview
A real-time algorithm for computing volumetric shadows in single-scattering media on the GPU by evaluating the scattering integral over the intersections of camera rays with a shadow map treated as a 2D height field [S1]. It uses epipolar rectification to reduce the problem to 1D height fields and a 1D min-max mipmap acceleration structure to find lit segments in parallel [S1]. Unlike [Single-scattering homogeneous volume rendering](1135-single-scattering-homogeneous-volume-rendering.md) or [Volume Single Scattering (Monte Carlo with Point Light)](2293-volume-single-scattering-monte-carlo-with-point-light.md), which may require complex volume traversal or stochastic sampling, this method operates on image-based shadow maps, allowing all camera rays to be processed in parallel using only standard pixel shader features [S1]. It differs from [Single Scattering Approximations](5340-single-scattering-approximations.md) by explicitly handling the visibility term via an acceleration structure rather than brute-force ray marching or incremental integration [S1].

## How it works
### Inputs and Outputs
*   **Inputs:** Camera depth map, light shadow map, medium scattering coefficient $\sigma_s$, medium extinction coefficient $\sigma_t$, light radiance $L_e$, camera position, camera ray direction, light position [S1].
*   **Outputs:** Radiance contribution for each pixel [S1].

### Data Structures
*   **Shadow Map:** A 2D texture storing depth values from the light's perspective [S1].
*   **Rectified Shadow Map:** The shadow map transformed into epipolar coordinates, where each row corresponds to an epipolar slice [S1].
*   **1D Min-Max Mipmap:** For each row of the rectified shadow map, a mipmap structure where each level stores the minimum and maximum depth values for blocks of texels, enabling efficient parallel traversal to find lit segments [S1].

### Steps
1.  Render a depth map from the camera and a shadow map from the light [S1].
2.  Perform epipolar rectification on the shadow map [S1].
3.  Compute a low-rank approximation to all but the visibility terms in the scattering integral [S1].
4.  For each row of the rectified shadow map, compute a 1D min-max mipmap [S1].
5.  For each camera ray, traverse the min-max mipmap to find lit segments and accumulate the scattering integral [S1].
6.  If the epipole is on or near the screen, compute the scattering near the epipole using brute force ray marching [S1].

### Formulas
The single-scattering radiance $L$ along a camera ray is computed by integrating the scattering term modulated by visibility $V(t)$:
$$L = \int_{t_0}^{t_1} \sigma_s L_e e^{-\sigma_t t} V(t) \, dt$$
where $t$ is the distance along the ray, $t_0$ and $t_1$ are the near and far clipping distances, $\sigma_s$ is the scattering coefficient, $\sigma_t$ is the extinction coefficient, $L_e$ is the light radiance, and $V(t) \in \{0, 1\}$ indicates whether the point at distance $t$ is occluded by the shadow map [S1, G]. The low-rank approximation pre-computes the $\sigma_s L_e e^{-\sigma_t t}$ factors, leaving only the visibility mask to be determined by the mipmap traversal [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
EPSILON = 1e-4
EPIPOLE_THRESHOLD = 0.05

def preprocess(camera_pos, light_pos, shadow_map_res):
    # 1. Render depth maps
    cam_depth = get_camera_depth_map(camera_pos)
    light_depth = get_light_shadow_map(light_pos)

    # 2. Epipolar rectification
    rectified_shadow = transform_to_epipolar_coords(light_depth, camera_pos, light_pos)

    # 3. Low-rank approximation of non-visibility terms
    precomputed_factors = compute_radiance_attenuation(sigma_s, sigma_t, L_e)

    # 4. Compute 1D min-max mipmaps for each row
    mipmaps = []
    for row_idx in range(rectified_shadow.height):
        row_depths = rectified_shadow.get_row(row_idx)
        mipmap = build_1d_min_max_mipmap(row_depths)
        mipmaps.append(mipmap)

    return cam_depth, mipmaps, precomputed_factors, camera_pos, light_pos

def shade_pixel(pixel_uv, cam_depth, mipmaps, precomputed_factors, camera_pos, light_pos):
    # Map pixel to epipolar row
    row_idx = map_pixel_to_epipolar_row(pixel_uv, camera_pos, light_pos)
    mipmap = mipmaps[row_idx]

    # 5. Traverse mipmap to find lit segments
    ray_origin = get_ray_origin(pixel_uv, camera_pos)
    ray_dir = get_ray_direction(pixel_uv, camera_pos)
    cam_z = cam_depth.get_value(pixel_uv)
    lit_segments = traverse_min_max_mipmap(mipmap, ray_origin, ray_dir, cam_z)

    # Accumulate scattering integral
    radiance = 0.0
    for seg in lit_segments:
        radiance += evaluate_integral_segment(seg.start_t, seg.end_t, precomputed_factors)

    # 6. Handle epipole region if necessary
    epipole_uv = project_light_to_screen(light_pos, camera_pos)
    if distance(pixel_uv, epipole_uv) < EPIPOLE_THRESHOLD:
        radiance += brute_force_ray_march(ray_origin, ray_dir, light_pos)

    return radiance

# Helper definitions
def get_camera_depth_map(pos): return ... # Standard depth buffer read
def get_light_shadow_map(pos): return ... # Standard shadow map render
def transform_to_epipolar_coords(shadow, cam_pos, light_pos):
    # Rotate/translate shadow map so epipolar lines align with rows
    return rotated_shadow
def compute_radiance_attenuation(ss, st, Le):
    return [ss * Le * exp(-st * t) for t in ray_distances]
def build_1d_min_max_mipmap(depths):
    levels = [depths]
    while len(levels[-1]) > 1:
        prev = levels[-1]
        levels.append([min(prev[i], prev[i+1]) for i in range(0, len(prev)-1, 2)])
    return levels
def map_pixel_to_epipolar_row(uv, cam_pos, light_pos):
    # Project epipolar line to screen, return row index
    return int(uv.y * rectified_height)
def get_ray_origin(uv, cam_pos): return cam_pos
def get_ray_direction(uv, cam_pos): return normalize(uv_to_world_dir(uv, cam_pos))
def traverse_min_max_mipmap(mipmap, origin, dir, cam_z):
    segments = []
    current_t = 0.0
    for level in mipmap:
        block_min, block_max = level.sample(current_t)
        if block_max < cam_z: # Fully occluded
            current_t += block_width
        elif block_min > cam_z: # Fully lit
            segments.append((current_t, current_t + block_width))
            current_t += block_width
        else: # Partially occluded, recurse or refine
            current_t += block_width
    return segments
def evaluate_integral_segment(t_start, t_end, factors):
    return sum(factors[int(t_start):int(t_end)])
def project_light_to_screen(light_pos, cam_pos): return ... # Standard projection
def brute_force_ray_march(origin, dir, light_pos):
    # Standard ray marching with shadow depth test
    return ...
```

### Parameters and Edge Cases
*   **Mipmap Resolution:** The resolution of the min-max mipmap affects traversal accuracy and memory usage [S1].
*   **Epipole Proximity:** Near the epipole, the epipolar rectification becomes singular, and the 1D approximation breaks down, requiring brute force ray marching [S1].
*   **Precision:** Floating-point precision in depth comparisons can lead to gaps or overlaps in lit segments [G]. A small epsilon bias should be applied when comparing depths to ensure robust segment finding [G].

## Subtopics

### Dimensional Min-Max Mipmap Shadow Mapping
A method proposed by Chen [27] to accelerate the partial sum tree method by replacing a one-dimensional min-max mipmap calculation for image-based shadows [S2, unofficial]. It suffers from artifacts resulting from low-resolution discretization [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources, but the method allows all camera rays to be processed in parallel using only DirectX 9 pixel shader features [S1].
*   **Memory Complexity:** Requires storing the shadow map, the rectified shadow map, and the 1D min-max mipmaps for each row [S1].
*   **Performance:** Achieves real-time performance on GPUs using only DirectX 9 pixel shader features, avoiding the need for GPGPU APIs like CUDA or OpenCL [S1]. It handles high-resolution shadow maps with ease, unlike methods that require sending large numbers of vertices to the GPU [S1].
*   **Strengths:** Parallel processing of all camera rays; no need for camera rectification; support for textured lights; good performance on high-complexity scenes [S1].
*   **Limitations:** Sacrifices worst-case guarantees compared to incremental integration methods; artifacts near the epipole require brute force ray marching [S1].
*   **When to Use:** Real-time applications requiring volumetric shadows in single-scattering media where GPU compatibility is limited to standard pixel shaders and high-resolution shadow maps are needed [S1].
*   **When Not to Use:** Applications requiring worst-case accuracy guarantees or those where the epipole is frequently in the center of the view, leading to expensive brute force calculations [S1].

## Background
The method was introduced in the paper "Real-Time Volumetric Shadows using 1D Min-Max Mipmaps" [S1]. It builds on the observation that epipolar rectification can reduce the 2D shadow map intersection problem to a series of 1D problems [S1]. It contrasts with Baran et al. [2010] (incremental integration) and Billeter et al. [2010] by offering a different trade-off between parallelism, hardware compatibility, and accuracy [S1]. Min-max mipmaps have previously been used for accelerating soft shadows [Guennebaud et al. 2006] and global illumination [Nichols and Wyman 2009] [S1].

## Sources
[S1] Real-Time Volumetric Shadows using 1D Min-Max Mipmaps, https://groups.csail.mit.edu/graphics/mmvs/mmvs.pdf, fetched 2026-10-28
[S2] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
