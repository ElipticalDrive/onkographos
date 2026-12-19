# NeRF Background Rendering

Also called: Background Rendering with Occupancy Grid and Density Function

## Overview
This method renders the background behind the primary scene geometry using a separate occupancy grid and density function, combined with a constant background color for rays that do not intersect the primary scene [S1, unofficial]. It sets itself apart from [NeRF with Learned Background](20060-nerf-with-learned-background.md) by using a constant color and occupancy grid for the background region rather than a learned background field [S1, unofficial].

## How it works
**Inputs:** Ray origins ($t_{origins}$), ray directions ($t_{dirs}$), ray indices ($ray\_indices$), and scene bounding box (AABB) [S1, unofficial].
**Outputs:** A dictionary containing `comp_rgb`, `opacity`, `depth`, `rays_valid`, `num_samples` [S1, unofficial]. In training mode, also includes `weights`, `points`, `intervals`, `ray_indices` [S1, unofficial].

**Data Structures:**
*   `self.geometry_bg`: A neural network or grid-based function that takes 3D positions and returns density ($\sigma$) and features ($f$) [S1, unofficial].
*   `self.texture_bg`: A neural network that takes features and ray directions to return RGB color [S1, unofficial].
*   `self.occupancy_grid_bg`: An optional sparse occupancy grid for acceleration [S1, unofficial].
*   `self.background_color`: A constant 3D vector for the background [S1, unofficial].
*   `self.near_plane_bg`: Scalar, the minimum distance for background rays [S1, unofficial].
*   `self.far_plane_bg`: Scalar, the maximum distance for background rays [S1, unofficial].
*   `self.render_step_size_bg`: Scalar, the step size for ray marching [S1, unofficial].

**Steps:**

1.  **Define Density Query Function:**
    Create a function `sigma_fn(t_starts, t_ends, ray_indices)` that:
    *   Extracts ray origins and directions using `ray_indices`.
    *   Computes midpoints: $positions = t_{origins} + t_{dirs} \times \frac{t_{starts} + t_{ends}}{2}$ [S1, unofficial].
    *   Returns density from `self.geometry_bg(positions)` [S1, unofficial].

2.  **Determine Near Plane:**
    For each ray, determine the start distance ($t_{near}$) for background sampling:
    *   If the ray intersects the scene AABB ($t_{max} > 10^9$), use the intersection point $t_{max}$ as $t_{near}$ [S1, unofficial].
    *   Otherwise, use `self.near_plane_bg` as $t_{near}$ [S1, unofficial].

3.  **Ray Marching:**
    Perform ray marching using `ray_marching` with:
    *   `sigma_fn`
    *   `near_plane` ($t_{near}$)
    *   `far_plane` = `self.far_plane_bg`
    *   `render_step_size` = `self.render_step_size_bg`
    *   Optional occupancy grid `self.occupancy_grid_bg` [S1, unofficial].
    *   This returns $t_{starts}$ and $t_{ends}$ for each sample along the ray [S1, unofficial].

4.  **Compute Sample Positions:**
    Calculate midpoints and 3D positions for each sample:
    $$midpoints = \frac{t_{starts} + t_{ends}}{2}$$
    $$positions = t_{origins} + t_{dirs} \times midpoints$$ [S1, unofficial].

5.  **Query Geometry and Texture:**
    *   Query background geometry for density and features: $density, feature = self.geometry_bg(positions)$ [S1, unofficial].
    *   Compute RGB from features and ray directions: $rgb = self.texture_bg(feature, t_{dirs})$ [S1, unofficial].

6.  **Compute Rendering Weights:**
    Calculate weights from density using `render_weight_from_density(t_starts, t_ends, density[..., None], ray_indices=ray_indices, n_rays=n_rays)` [S1, unofficial]. This typically involves computing transmittance $T_i = \exp(-\sum_{j=0}^{i-1} \sigma_j \Delta_j)$ and weight $w_i = T_i (1 - \exp(-\sigma_i \Delta_i))$ [G].

7.  **Accumulate Results:**
    Accumulate opacity, depth, and RGB along rays using `accumulate_along_rays` with the computed weights [S1, unofficial]. Let $C_{acc}$ be the accumulated RGB and $\alpha_{acc}$ be the accumulated opacity [G].

8.  **Add Constant Background:**
    For rays with zero accumulated opacity, add the constant background color:
    $$C_{final} = C_{acc} + self.background\_color \times (1.0 - \alpha_{acc})$$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_background(t_origins, t_dirs, ray_indices, n_rays, scene_bbox,
                      near_plane_bg, far_plane_bg, render_step_size_bg,
                      occupancy_grid_bg, geometry_bg, texture_bg, background_color):
    # Step 1: Define density query function
    def sigma_fn(t_starts, t_ends, ray_indices):
        origins = [t_origins[i] for i in ray_indices]
        dirs = [t_dirs[i] for i in ray_indices]
        midpoints = [(t_starts[k] + t_ends[k]) / 2.0 for k in range(len(t_starts))]
        positions = [origins[k] + dirs[k] * midpoints[k] for k in range(len(origins))]
        densities, _ = geometry_bg(positions)
        return densities

    # Step 2: Determine near plane
    t_max = compute_ray_bbox_intersection(t_origins, t_dirs, scene_bbox)
    near_plane = []
    for i in range(n_rays):
        if t_max[i] > 1e9:
            near_plane.append(t_max[i])
        else:
            near_plane.append(near_plane_bg)

    # Step 3: Ray Marching
    t_starts, t_ends = ray_marching(sigma_fn, near_plane, far_plane_bg, render_step_size_bg, occupancy_grid_bg)

    # Step 4: Compute Sample Positions
    midpoints = [(t_starts[k] + t_ends[k]) / 2.0 for k in range(len(t_starts))]
    origins = [t_origins[i] for i in ray_indices]
    dirs = [t_dirs[i] for i in ray_indices]
    positions = [origins[k] + dirs[k] * midpoints[k] for k in range(len(origins))]

    # Step 5: Query Geometry and Texture
    densities, features = geometry_bg(positions)
    rgbs = texture_bg(features, dirs)

    # Step 6: Compute Rendering Weights
    weights = render_weight_from_density(t_starts, t_ends, densities, ray_indices, n_rays)

    # Step 7: Accumulate Results
    comp_rgb, opacity, depth = accumulate_along_rays(weights, rgbs, t_starts, t_ends, dirs)

    # Step 8: Add Constant Background
    comp_rgb = [comp_rgb[i] + background_color * (1.0 - opacity[i]) for i in range(n_rays)]

    return {
        'comp_rgb': comp_rgb,
        'opacity': opacity,
        'depth': depth,
        'rays_valid': [True] * n_rays,
        'num_samples': len(t_starts) // n_rays
    }

def compute_ray_bbox_intersection(origins, dirs, bbox):
    t_max_list = []
    for i in range(len(origins)):
        t_min, t_max = 1e9, 1e9
        for d in range(3):
            t1 = (bbox.min[d] - origins[i][d]) / dirs[i][d]
            t2 = (bbox.max[d] - origins[i][d]) / dirs[i][d]
            t_min = max(t1, t2)
            t_max = min(t1, t2)
        if t_min > t_max or t_max < 0:
            t_max_list.append(1e9)
        else:
            t_max_list.append(t_max)
    return t_max_list

def ray_marching(sigma_fn, near_plane, far_plane, step_size, occupancy_grid):
    t_starts, t_ends = [], []
    for i in range(len(near_plane)):
        t = near_plane[i]
        while t < far_plane:
            t_starts.append(t)
            t += step_size
            t_ends.append(t)
    return t_starts, t_ends

def render_weight_from_density(t_starts, t_ends, densities, ray_indices, n_rays):
    weights = []
    samples_per_ray = len(t_starts) // n_rays
    for i in range(n_rays):
        ray_weights = []
        transmittance = 1.0
        for j in range(samples_per_ray):
            idx = i * samples_per_ray + j
            delta = t_ends[idx] - t_starts[idx]
            alpha = 1.0 - math.exp(-densities[idx] * delta)
            w = transmittance * alpha
            ray_weights.append(w)
            transmittance *= (1.0 - alpha)
        weights.append(ray_weights)
    return weights

def accumulate_along_rays(weights, rgbs, t_starts, t_ends, dirs):
    comp_rgb = [0.0, 0.0, 0.0] * len(weights)
    opacity = [0.0] * len(weights)
    depth = [0.0] * len(weights)
    for i in range(len(weights)):
        alpha_acc = 0.0
        rgb_acc = [0.0, 0.0, 0.0]
        depth_acc = 0.0
        for j in range(len(weights[i])):
            w = weights[i][j]
            alpha_acc += w
            rgb_acc = [rgb_acc[c] + w * rgbs[i][j][c] for c in range(3)]
            depth_acc += w * (t_starts[i*len(weights[i])+j] + t_ends[i*len(weights[i])+j]) / 2.0
        comp_rgb[i] = rgb_acc
        opacity[i] = alpha_acc
        depth[i] = depth_acc
    return comp_rgb, opacity, depth
```

**Parameters:**
*   `self.near_plane_bg`: Background near plane. Used when rays do not intersect the scene bounding box [S1, unofficial].
*   `self.far_plane_bg`: Background far plane. The maximum distance for background ray marching [S1, unofficial].
*   `self.render_step_size_bg`: Background render step size. Controls the granularity of background sampling [S1, unofficial].

**Edge Cases and Pitfalls:**
*   If a ray intersects the scene, the background sampling starts at the intersection point. If it does not, it starts at `near_plane_bg` [S1, unofficial].
*   Precision issues may arise if `render_step_size_bg` is too large relative to the density variations in the background field [G].
*   The constant background color is only applied where the accumulated opacity is zero. If the background field has low density but non-zero opacity, the constant color is blended in, which may cause artifacts if the background field is not well-trained [G].

## Subtopics

### [NeRF with Learned Background](20060-nerf-with-learned-background.md)
A method for rendering the background behind the primary scene geometry using a separate neural radiance field (NeRF) conditioned on viewing direction, combined with the primary scene's opacity to blend the results.

## Operating characteristics
*   **Time Complexity:** Depends on the number of samples per ray, which is determined by `render_step_size_bg` and the density distribution. The occupancy grid can accelerate this by skipping empty space [G].
*   **Memory Complexity:** Depends on the size of `geometry_bg` (if neural) or `occupancy_grid_bg` (if grid-based) [G].
*   **Strengths:** Simple to implement, reduces burden on foreground NeRF, helps remove floating artifacts by providing a consistent background [S1, unofficial].
*   **Limitations:** Uses a constant color for the background, which may not match complex real-world backgrounds. Less flexible than learned background fields [S1, unofficial].
*   **When to use:** When the background is simple or uniform, or when training data lacks diverse background information [S1, unofficial].
*   **When not to use:** When high-fidelity, complex background rendering is required [G].

## Background
This method is part of the broader family of NeRF-based rendering techniques. It is specifically designed to handle the background region in scenes where the primary focus is on the foreground geometry. The use of an occupancy grid and density function for the background is a common approach in early NeRF implementations to separate foreground and background rendering [S1, unofficial].

## Sources
[S1] city-super/GSDF, https://github.com/city-super/GSDF, fetched 2026-10-27 (unofficial)
