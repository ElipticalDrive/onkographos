# Front-to-Back Surface Extraction


## Overview
Front-to-Back Surface Extraction is a ray marching technique that draws the first point along a ray with a density within user-defined thresholds, using gradient-based surface normal calculation for lighting [S1, unofficial]. It focuses on opaque surface extraction rather than volumetric accumulation [S1, unofficial]. It builds on [Ray Marching with Adaptive Step Size](19509-ray-marching-with-adaptive-step-size.md) [G].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ in world space [S1, unofficial].
- Volume dataset containing density field $V(\mathbf{p})$ and potentially a secondary density field $V_{sec}(\mathbf{p})$ [S1, unofficial].
- Transfer function $TF(d)$ mapping density to color and opacity [S1, unofficial].
- Parameters: `_MinVal`, `_MaxVal` (density thresholds), `_MinGradient` (minimum gradient magnitude), `MAX_NUM_STEPS` (1024) [S1, unofficial].
- Flags: `CROSS_SECTION_ON`, `MULTIVOLUME_ISOLATE`, `MULTIVOLUME_OVERLAY` [S1, unofficial].
- Jitter factor `JITTER_FACTOR` and noise function `getNoise(uv)` [S1, unofficial].

**Outputs:**
- Final pixel color `col` (RGBA) [S1, unofficial].

**Data Structures:**
- `Ray`: Contains `startPos`, `endPos`, `direction` [S1, unofficial].
- `RaymarchInfo`: Contains `stepSize`, `numSteps`, `numStepsRecip` (calculated as $1.0 / \text{numSteps}$) [S1, unofficial].

**Steps:**
1. **Ray Initialization**: Compute the front-to-back ray from the camera vertex to the volume bounds [S1, unofficial].
2. **Marching Setup**: Calculate `stepSize`, `numSteps`, and `numStepsRecip` based on the ray length and sampling rate [S1, unofficial].
3. **Jitter**: Add a random offset to the ray start position to reduce aliasing:
   $$ \mathbf{o}_{\text{jittered}} = \mathbf{o} + (\text{JITTER\_FACTOR} \cdot \|\mathbf{d}\| \cdot \text{stepSize}) \cdot \text{noise}(\text{uv}) \cdot \mathbf{d} $$
   where $\text{noise}(\text{uv})$ is a scalar value from a noise function evaluated at the pixel UV coordinates [S1, unofficial].
4. **Initialize Output**: Set `col = (0, 0, 0, 0)` [S1, unofficial].
5. **Loop**: Iterate $i$ from $0$ to `numSteps` - 1:
   a. **Position**: Calculate current position along the ray:
      $$ t = i \cdot \text{numStepsRecip} $$
      $$ \mathbf{p} = \text{lerp}(\mathbf{o}_{\text{jittered}}, \mathbf{endPos}, t) $$
   b. **Cross-Section Check**: If `CROSS_SECTION_ON` is true, evaluate `IsCutout(p)`. If true, skip to the next iteration [S1, unofficial].
   c. **Primary Density**: Sample primary density $d = V(\mathbf{p})$ [S1, unofficial].
   d. **Multivolume Isolate**: If `MULTIVOLUME_ISOLATE` is true:
      i. Sample secondary density $d_{sec} = V_{sec}(\mathbf{p})$.
      ii. If $d_{sec} \le 0.0$, skip to the next iteration [S1, unofficial].
   e. **Multivolume Overlay**: If `MULTIVOLUME_OVERLAY` is true:
      i. Sample secondary density $d_{sec} = V_{sec}(\mathbf{p})$.
      ii. If $d_{sec} > 0.0$:
          1. Get secondary color $c_{sec} = TF_{sec}(d_{sec})$.
          2. If $c_{sec}.a > 0.0$:
             - Set `col` = $c_{sec}$.
             - Compute gradient $\mathbf{g} = \nabla V_{sec}(\mathbf{p})$.
             - Compute normal $\mathbf{n} = \mathbf{g} / \|\mathbf{g}\|$.
             - Compute lighting using `calculateLighting(col.rgb, \mathbf{n}, \mathbf{l}, -\mathbf{d}, 0.15)` where $\mathbf{l}$ is the light direction [S1, unofficial].
             - Set `col.a = 1.0`.
             - Break loop [S1, unofficial].
   f. **Surface Extraction**: If $d > \text{MinVal}$ and $d < \text{MaxVal}$:
      i. Compute gradient $\mathbf{g} = \nabla V(\mathbf{p})$.
      ii. Compute gradient magnitude $g_{mag} = \|\mathbf{g}\|$.
      iii. If $g_{mag} > \text{MinGradient}$:
          1. Compute normal $\mathbf{n} = \mathbf{g} / g_{mag}$.
          2. Set `col` = $TF(d)$ [S1, unofficial].
          3. Break loop (first hit found) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def front_to_back_surface_extraction(ray_origin, ray_direction, volume_dataset, tf, params):
    # 1. Ray Initialization
    ray_start, ray_end = compute_ray_bounds(ray_origin, ray_direction)
    ray_direction = normalize(ray_direction)

    # 2. Marching Setup
    ray_length = length(ray_end - ray_start)
    num_steps = min(params.max_num_steps, int(ray_length / params.step_size) + 1)
    num_steps_recip = 1.0 / num_steps
    step_size = ray_length / num_steps

    # 3. Jitter
    noise_val = get_noise(params.uv)
    jitter_offset = params.jitter_factor * length(ray_direction) * step_size * noise_val
    jittered_start = ray_start + jitter_offset * ray_direction

    # 4. Initialize Output
    col = [0.0, 0.0, 0.0, 0.0]

    # 5. Loop
    for i in range(num_steps):
        t = i * num_steps_recip
        curr_pos = lerp(jittered_start, ray_end, t)

        if params.cross_section_on and is_cutout(curr_pos):
            continue

        density = get_density(curr_pos, volume_dataset)

        if params.multivolume_isolate:
            secondary_density = get_secondary_density(curr_pos, volume_dataset)
            if secondary_density <= 0.0:
                continue

        if params.multivolume_overlay:
            secondary_density = get_secondary_density(curr_pos, volume_dataset)
            if secondary_density > 0.0:
                secondary_color = get_secondary_tf1d_colour(secondary_density, tf)
                if secondary_color[3] > 0.0:
                    col = secondary_color
                    gradient = get_gradient(curr_pos, volume_dataset)
                    grad_mag = length(gradient)
                    if grad_mag > 1e-6:
                        normal = gradient / grad_mag
                    else:
                        normal = [0.0, 0.0, 1.0]
                    col[0:3] = calculate_lighting(col[0:3], normal, get_light_direction(-ray_direction), -ray_direction, 0.15)
                    col[3] = 1.0
                    break

        if density > params.min_val and density < params.max_val:
            gradient = get_gradient(curr_pos, volume_dataset)
            grad_mag = length(gradient)
            if grad_mag > params.min_gradient:
                normal = gradient / grad_mag
                col = get_tf1d_colour(density, tf)
                break

    return col

# Helper definitions [G]
def compute_ray_bounds(origin, direction): ...
def normalize(v): ...
def length(v): ...
def lerp(a, b, t): ...
def get_noise(uv): ...
def is_cutout(p): ...
def get_density(p, vol): ...
def get_secondary_density(p, vol): ...
def get_secondary_tf1d_colour(d, tf): ...
def get_gradient(p, vol): ...
def get_tf1d_colour(d, tf): ...
def calculate_lighting(rgb, normal, light_dir, view_dir, ambient): ...
def get_light_direction(dir): ...
```

**Parameters:**
- `MAX_NUM_STEPS`: 1024 [S1, unofficial].
- `_MinVal`, `_MaxVal`: User-defined density thresholds for surface extraction [S1, unofficial].
- `_MinGradient`: Minimum gradient magnitude to consider a point a valid surface (avoids flat regions) [S1, unofficial].
- `JITTER_FACTOR`: Controls the magnitude of jitter for anti-aliasing [S1, unofficial].

**Edge Cases:**
- If no point satisfies the density and gradient thresholds, the ray returns the initial black color [S1, unofficial].
- Division by zero in normal calculation if `grad_mag` is zero; handled by checking `grad_mag > _MinGradient` before normalization [S1, unofficial].

## Subtopics

### Differential Sampling and Peak Finding
Uses derivative information to locate precise peaks in density rather than threshold crossing. Choose when sub-voxel precision is required for smooth surfaces. [Differential Sampling and Peak Finding](1533-differential-sampling-and-peak-finding.md)

### Isosurface Ray Marching with Blinn-Phong Shading
Applies Blinn-Phong lighting model to the extracted surface. Choose when standard Phong shading is preferred over the custom lighting function used here. [Isosurface Ray Marching with Blinn-Phong Shading](18068-isosurface-ray-marching-with-blinn-phong-shading.md)

### Multiple Scattering via Spatial Spreading and Ray Marching
Handles light transport within the volume, not just surface reflection. Choose for translucent or participating media effects. [Multiple Scattering via Spatial Spreading and Ray Marching](23629-multiple-scattering-via-spatial-spreading-and-ray-marching.md)

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of steps per ray, up to `MAX_NUM_STEPS` (1024) [S1, unofficial].
- **Memory Complexity**: $O(1)$ per ray, assuming the volume data is accessed via texture lookups or grid traversal [G].
- **Strengths**: Simple implementation, efficient for opaque surfaces, supports multivolume overlays [S1, unofficial].
- **Limitations**: Does not handle transparency or subsurface scattering inherently; relies on thresholding which can be sensitive to noise [G].
- **When to use**: Rendering opaque isosurfaces from scalar volumes [G].
- **When not to use**: Rendering translucent volumes or volumes requiring global illumination [G].

## Background
This method is implemented in the UnityVolumeRendering project, an open-source volume rendering library for Unity [S1, unofficial]. It represents a practical implementation of front-to-back ray marching for surface extraction, integrating features like multivolume support and jittered sampling for anti-aliasing [S1, unofficial].

## Sources
[S1] GitHub - mlavik1/UnityVolumeRendering: Volume rendering, implemented in ..., https://github.com/mlavik1/UnityVolumeRendering, fetched 2026-10-28 (unofficial)
