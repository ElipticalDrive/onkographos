# NeRF Background Rendering

Also called: Background Rendering with Occupancy Grid and Density Function

## Overview
This method renders the background behind the primary scene geometry using a separate occupancy grid and density function, combined with a constant background color for rays that do not intersect the primary scene [S1, unofficial]. It builds on [Background Color Resolution](18468-background-color-resolution.md) by providing a learned volumetric background component [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origins ($t_{origins}$), ray directions ($t_{dirs}$), ray indices ($ray\_indices$), and the primary scene's bounding box intersection distance ($t_{max}$) [S1, unofficial].
*   **Outputs:** A dictionary containing `comp_rgb` (composite RGB), `opacity`, `depth`, `rays_valid`, `num_samples` [S1, unofficial]. In training mode, it also returns `weights`, `points`, `intervals`, and `ray_indices` [S1, unofficial].

**Data Structures:**
*   `geometry_bg`: A neural network or implicit function that takes 3D positions and returns density ($\sigma$) and features ($f$) [S1, unofficial].
*   `texture_bg`: A neural network that takes features ($f$) and ray directions ($t_{dirs}$) to return RGB color [S1, unofficial].
*   `occupancy_grid_bg`: A sparse grid passed to the ray marching routine [S1, unofficial].
*   `background_color`: A constant 3D vector used as the fallback background color [S1, unofficial].

**Parameters:**
*   `near_plane_bg`: The minimum distance for background ray marching, used when rays do not intersect the scene bounding box [S1, unofficial].
*   `far_plane_bg`: The maximum distance for background ray marching [S1, unofficial].
*   `render_step_size_bg`: The step size for background ray marching, controlling sampling granularity [S1, unofficial].

**Algorithm Steps:**

1.  **Define Density Query Function:**
    Create a function `sigma_fn(t_starts, t_ends, ray_indices)` that:
    *   Extracts ray origins and directions using `ray_indices` [S1, unofficial].
    *   Computes midpoints: $positions = t_{origins} + t_{dirs} \times \frac{t_{starts} + t_{ends}}{2}$ [S1, unofficial].
    *   Returns density from `self.geometry_bg(positions)` [S1, unofficial].

2.  **Determine Ray Bounds:**
    For each ray, determine the near plane for background sampling:
    *   If the ray intersects the scene AABB ($t_{max} > 10^9$), set the near plane to $t_{max}$ [S1, unofficial].
    *   Otherwise, set the near plane to `self.near_plane_bg` [S1, unofficial].

3.  **Ray Marching:**
    Perform ray marching using `ray_marching` with:
    *   `sigma_fn`
    *   `near_plane` (computed in Step 2)
    *   `far_plane=self.far_plane_bg`
    *   `render_step_size=self.render_step_size_bg` [S1, unofficial]
    *   Optional occupancy grid `self.occupancy_grid_bg` [S1, unofficial].
    *   This returns $t_{starts}$, $t_{ends}$, and $ray\_indices$ for the sampled intervals [S1, unofficial].

4.  **Compute Sample Positions:**
    Calculate sample midpoints and 3D positions:
    $$midpoints = \frac{t_{starts} + t_{ends}}{2}$$
    $$positions = t_{origins} + t_{dirs} \times midpoints$$ [S1, unofficial]

5.  **Query Geometry and Texture:**
    *   Query background geometry for density and features:
        $$density, feature = self.geometry_bg(positions)$$
    *   Compute RGB from features and ray directions:
        $$rgb = self.texture_bg(feature, t_{dirs})$$ [S1, unofficial]

6.  **Compute Rendering Weights:**
    Calculate weights from density using `render_weight_from_density`:
    $$weights = render\_weight\_from\_density(t_{starts}, t_{ends}, density[..., None], ray\_indices=ray\_indices, n\_rays=n\_rays)$$ [S1, unofficial]

7.  **Accumulate Along Rays:**
    Accumulate opacity, depth, and RGB along rays using `accumulate_along_rays` with the computed weights to get initial `comp_rgb`, `opacity`, and `depth` [S1, unofficial].

8.  **Blend with Constant Background:**
    Add the constant background color to the accumulated RGB for rays with zero opacity:
    $$comp\_rgb = comp\_rgb + self.background\_color \times (1.0 - opacity)$$ [S1, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def render_background(t_origins, t_dirs, ray_indices, t_max, n_rays, 
                      near_plane_bg, far_plane_bg, render_step_size_bg, 
                      occupancy_grid_bg, geometry_bg, texture_bg, background_color):
    # Step 1: Define density query function
    def sigma_fn(t_starts, t_ends, ray_indices):
        origins = t_origins[ray_indices]
        dirs = t_dirs[ray_indices]
        midpoints = (t_starts + t_ends) / 2.0
        positions = origins + dirs * midpoints
        density, _ = geometry_bg(positions)
        return density

    # Step 2: Determine Ray Bounds
    near_planes = np.where(t_max > 1e9, t_max, near_plane_bg)

    # Step 3: Ray Marching (Uniform sampling implementation)
    t_starts_list, t_ends_list, sampled_ray_indices = [], [], []
    for i in range(n_rays):
        t = near_planes[i]
        while t < far_plane_bg:
            t_start = t
            t_end = min(t + render_step_size_bg, far_plane_bg)
            t_starts_list.append(t_start)
            t_ends_list.append(t_end)
            sampled_ray_indices.append(i)
            t = t_end
    t_starts = np.array(t_starts_list)
    t_ends = np.array(t_ends_list)
    ray_indices = np.array(sampled_ray_indices)

    # Step 4: Compute Sample Positions
    midpoints = (t_starts + t_ends) / 2.0
    origins = t_origins[ray_indices]
    dirs = t_dirs[ray_indices]
    positions = origins + dirs * midpoints

    # Step 5: Query Geometry and Texture
    density, feature = geometry_bg(positions)
    rgb = texture_bg(feature, dirs)

    # Step 6: Compute Rendering Weights [G]
    deltas = t_ends - t_starts
    alphas = 1.0 - np.exp(-density * deltas)
    weights = np.zeros_like(alphas)
    ray_transmittance = np.ones(n_rays)
    for i in range(len(alphas)):
        r_idx = ray_indices[i]
        weights[i] = alphas[i] * ray_transmittance[r_idx]
        ray_transmittance[r_idx] *= (1.0 - alphas[i])

    # Step 7: Accumulate Along Rays [G]
    comp_rgb = np.zeros((n_rays, 3))
    opacity = np.zeros(n_rays)
    depth = np.zeros(n_rays)
    ray_transmittance = np.ones(n_rays)
    for i in range(len(weights)):
        r_idx = ray_indices[i]
        comp_rgb[r_idx] += weights[i] * rgb[i]
        opacity[r_idx] += weights[i]
        depth[r_idx] += weights[i] * midpoints[i]
        ray_transmittance[r_idx] *= (1.0 - alphas[i])

    # Step 8: Blend with Constant Background
    comp_rgb = comp_rgb + background_color * (1.0 - opacity[:, np.newaxis])

    return {
        'comp_rgb': comp_rgb,
        'opacity': opacity,
        'depth': depth,
        'rays_valid': np.ones(n_rays, dtype=bool),
        'num_samples': len(t_starts) // n_rays
    }
```

## Subtopics

### [NeRF with Learned Background](20060-nerf-with-learned-background.md)
A NeRF variant that combines primary scene rendering with a separate learned background rendering pass, blending the results based on the primary scene's opacity. It addresses the limitation of constant background colors by allowing the background to be modeled as a distinct volumetric entity, while still supporting a fallback constant color for rays that do not intersect the background geometry.

## Operating characteristics
**Time and Memory Complexity:**
The time complexity is proportional to the number of samples per ray, which is determined by `render_step_size_bg` and the distance between `near_plane_bg` and `far_plane_bg` [S1, unofficial]. The memory complexity is proportional to the number of samples and the size of the background geometry and texture networks [S1, unofficial].

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Allows the background to be modeled as a distinct volumetric entity rather than a constant color [S1, unofficial].
*   **Limitations:** Requires additional memory and computation for the background rendering pass [S1, unofficial].

**When to Use:**
Use when the background requires volumetric modeling and a fallback constant color is needed for rays missing the primary scene [S1, unofficial].

## Background
Originated in the `city-super/GSDF` repository [S1, unofficial].

## Sources
[S1] city-super/GSDF, https://github.com/city-super/GSDF, fetched 2026-10-27 (unofficial)
