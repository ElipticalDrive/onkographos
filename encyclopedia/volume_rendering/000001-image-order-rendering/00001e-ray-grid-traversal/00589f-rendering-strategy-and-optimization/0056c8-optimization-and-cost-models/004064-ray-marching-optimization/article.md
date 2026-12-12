# Ray Marching Optimization

Also called: Space Skipping, Adaptive Step Size, Early Termination

## Overview
Ray Marching Optimization performs ray marching with space skipping capabilities using occupancy grids or density functions to avoid evaluating expensive volumetric material graphs for empty space [S1, unofficial]. It solves the problem of excessive memory bandwidth and computation costs when rendering large-scale volume datasets by avoiding uniform high-resolution sampling [S2]. Unlike static Level-of-Detail (LOD) approaches, this method allows rays to dynamically determine the locally required data resolution, either on a per-sample or per-brick basis [S2].

## How it works
The method advances a ray from the camera through a volume, skipping regions identified as empty or transparent [S1, unofficial]. The core logic involves determining valid traversal intervals, sampling density, and accumulating transmittance to decide when to terminate or skip [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   `rays_o`: Ray origins, shape `(n_rays, 3)` [S1, unofficial].
*   `rays_d`: Normalized ray directions, shape `(n_rays, 3)` [S1, unofficial].
*   `t_min`: Optional per-ray minimum distance, shape `(n_rays)` [S1, unofficial].
*   `t_max`: Optional per-ray maximum distance, shape `(n_rays)` [S1, unofficial].
*   `scene_aabb`: Scene bounding box, shape `(6,)` containing `{x_min, y_min, z_min, x_max, y_max, z_max}` [S1, unofficial].
*   `grid`: Optional occupancy grid for skipping empty space [S1, unofficial].
*   `sigma_fn`: Optional function for density-based skipping. Takes `{t_starts, t_ends, ray_indices}` and returns density `(N, 1)` [S1, unofficial].
*   `alpha_fn`: Optional function for opacity-based skipping. Takes `{t_starts, t_ends, ray_indices}` and returns opacity `(N, 1)` [S1, unofficial].
*   `early_stop_eps`: Early stop threshold for skipping invisible space. Default: `1e-4` [S1, unofficial].
*   `alpha_thre`: Alpha threshold for skipping empty space. Default: `0.0` [S1, unofficial].
*   `near_plane`: Optional near plane distance to clip `t_min` [S1, unofficial].
*   `far_plane`: Optional far plane distance to clip `t_max` [S1, unofficial].
*   `render_step_size`: Step size for marching. Default: `1e-3` [S1, unofficial].
*   `stratified`: Whether to use stratified sampling. Default: `False` [S1, unofficial].
*   `cone_angle`: Cone angle for linearly-increased step size. `0` means constant step size. Default: `0.0` [S1, unofficial].

**Outputs:**
*   `ray_indices`: Indices of rays that produced samples, shape `(n_samples)` [S1, unofficial].
*   `t_starts`: Start distances of samples, shape `(n_samples, 1)` [S1, unofficial].
*   `t_ends`: End distances of samples, shape `(n_samples, 1)` [S1, unofficial].

### Data Structures
*   **Occupancy Grid**: A sparse or dense grid storing binary or probabilistic occupancy values for volume cells. Used to quickly reject empty regions [S1, unofficial].
*   **Indicator Grid**: A binary map cached and updated during training to signify empty areas, allowing for early termination based on transmittance [S2].

### Algorithm Steps
1.  **Initialize Bounds**: If `t_min` and `t_max` are provided per ray, use them. Else if `scene_aabb` is provided, compute intersection distances using ray-AABB intersection logic. Set $t_{min}$ to the entry distance and $t_{max}$ to the exit distance. Else, set $t_{min} = 0.0$ and $t_{max} = 10^{10}$ [S1, unofficial].
2.  **Clip Bounds**: If `near_plane` is provided, set $t_{min} = \max(t_{min}, \text{near\_plane})$. If `far_plane` is provided, set $t_{max} = \min(t_{max}, \text{far\_plane})$ [S1, unofficial].
3.  **Generate Sample Points**: Determine the number of steps $K$ based on $t_{max} - t_{min}$ and `render_step_size` [G]. Generate $t$ values: $t_i = t_{min} + i \cdot \Delta t + \text{noise}$ for $i \in [0, K-1]$ [G].
4.  **Evaluate Density/Opacity**: Query `sigma_fn` or `alpha_fn` at the generated $t$ values. If `sigma_fn` is used, compute density $\sigma$. If `alpha_fn` is used, compute opacity $\alpha$ [S1, unofficial].
5.  **Skip Empty Space (Space Skipping)**: Calculate cumulative transmittance $T_i = \exp(-\sum_{j=0}^{i-1} \sigma_j \Delta t_j)$ [G]. If the transmittance $T_i$ drops below `early_stop_eps`, terminate the ray for this sample set. If an occupancy grid or indicator grid is available, check the cell occupancy at $t_i$. If the cell is empty, skip sampling for that interval and advance $t$ to the next cell boundary [S1, unofficial][S2].
6.  **Return Valid Samples**: Collect all $t$ values where density/opacity was evaluated and transmittance was above the threshold. Return `ray_indices`, `t_starts`, and `t_ends` for these valid samples [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def ray_marching_optimization(rays_o, rays_d, t_min=None, t_max=None, 
                              scene_aabb=None, grid=None, sigma_fn=None, 
                              alpha_fn=None, early_stop_eps=1e-4, 
                              alpha_thre=0.0, near_plane=None, far_plane=None, 
                              render_step_size=1e-3, stratified=False, 
                              cone_angle=0.0):
    n_rays = len(rays_o)
    all_ray_indices = []
    all_t_starts = []
    all_t_ends = []
    
    for i in range(n_rays):
        ro = rays_o[i]
        rd = rays_d[i]
        
        # Step 1: Determine t_min and t_max
        if t_min is not None and t_max is not None:
            t_start = t_min[i]
            t_end = t_max[i]
        elif scene_aabb is not None:
            t_start, t_end = ray_aabb_intersect(ro, rd, scene_aabb)
            if t_start is None:
                continue
        else:
            t_start = 0.0
            t_end = 1e10
            
        # Step 2: Clip with near/far planes
        if near_plane is not None:
            t_start = max(t_start, near_plane)
        if far_plane is not None:
            t_end = min(t_end, far_plane)
            
        if t_start >= t_end:
            continue
            
        # Step 3: Generate samples
        num_steps = math.ceil((t_end - t_start) / render_step_size)
        if num_steps <= 0:
            continue
            
        t_values = []
        for j in range(num_steps):
            t = t_start + j * render_step_size
            if stratified:
                t += random.uniform(0, render_step_size)
            t_values.append(t)
            
        # Step 4 & 5: Evaluate and Skip
        current_transmittance = 1.0
        valid_t_starts = []
        valid_t_ends = []
        
        for j, t in enumerate(t_values):
            # Check occupancy grid if available [S1, unofficial]
            # if grid is not None and not grid.is_occupied(ro + rd * t):
            #     continue
            
            # Evaluate density or opacity
            if sigma_fn is not None:
                density = sigma_fn(t, t, i)
                alpha = 1.0 - math.exp(-density * render_step_size)
            elif alpha_fn is not None:
                alpha = alpha_fn(t, t, i)
            else:
                alpha = 0.0
                
            # Update transmittance
            current_transmittance *= (1.0 - alpha)
            
            # Check for early stop
            if current_transmittance < early_stop_eps:
                break
                
            # Add valid sample interval
            valid_t_starts.append(t)
            valid_t_ends.append(t + render_step_size)
            
        if valid_t_starts:
            all_ray_indices.extend([i] * len(valid_t_starts))
            all_t_starts.extend(valid_t_starts)
            all_t_ends.extend(valid_t_ends)
            
    return all_ray_indices, all_t_starts, all_t_ends

def ray_aabb_intersect(ro, rd, aabb):
    tmin, tmax = 0.0, float('inf')
    for i in range(3):
        if rd[i] == 0:
            if ro[i] < aabb[i] or ro[i] > aabb[i+3]:
                return None
        else:
            t1 = (aabb[i] - ro[i]) / rd[i]
            t2 = (aabb[i+3] - ro[i]) / rd[i]
            if t1 > t2: t1, t2 = t2, t1
            if t1 > tmin: tmin = t1
            if t2 < tmax: tmax = t2
            if tmin > tmax:
                return None
    if tmin > tmax or tmax < 0:
        return None
    return tmin, tmax
```

### Edge Cases and Pitfalls
*   **Precision**: Floating-point errors in ray-AABB intersection can cause rays to miss cells or double-sample boundaries. Use epsilon offsets when querying occupancy grids [G].
*   **Degenerate Input**: If `render_step_size` is too large relative to the volume features, aliasing occurs. If too small, performance degrades. The `cone_angle` parameter can help adapt step size based on distance, but requires careful implementation to avoid gaps [S1, unofficial].
*   **Empty Volumes**: If the entire volume is empty, the algorithm should terminate immediately after the first occupancy check or density evaluation to save computation [S1, unofficial].

## Subtopics

### [Voxel Ray Marching with Traversal Order Optimization](1251-voxel-ray-marching-with-traversal-order-optimization.md)
Renders a 3D voxel texture by advancing a ray from the camera to the back plane, compositing samples via front-to-back alpha blending to visualize the volume. It differs from its siblings by minimizing floating-point operations through the precomputation of step deltas and the determination of traversal order via the comparison of $t_{max}$ values for each axis, rather than relying on fixed-step distance checks or complex spatial acceleration structures. Unlike [Voxel Raymarching with Screen Filters](2555-voxel-raymarching-with-screen-filters.md), which applies screen-space post-processing, this method combines traversal optimization with front-to-back alpha blending compositing.

### [Tiled Ray Marching with Grid Sampling](2586-tiled-ray-marching-with-grid-sampling.md)
Renders a single view of a 3D volume by generating rays, sampling density via grid sampling, and accumulating attenuation, supporting tiling to manage memory usage for large images. It differs from its siblings by explicitly decoupling the ray traversal logic from the sampling primitive, using a Python-loop structure to iterate over tiles and rays while relying on a library's `grid_sample` for interpolation, whereas [Voxel Ray Marching with Traversal Order Optimization](1251-voxel-ray-marching-with-traversal-order-optimization.md) typically integrates traversal and sampling in a single tight loop, and [Volume Ray Marching Optimization](14309-volume-ray-marching-optimization.md) focuses on broader cost models rather than this specific tiled Python-loop architecture.

### [Volume Ray Marching Optimization](14309-volume-ray-marching-optimization.md)
Volume Ray Marching Optimization refers to techniques that dynamically determine the required data resolution during ray-casting to balance visual fidelity and performance. It solves the problem of excessive memory bandwidth and computation costs when rendering large-scale volume datasets by avoiding uniform high-resolution sampling. Unlike static LOD approaches, this method allows rays to automatically determine the locally required data resolution, either on a per-sample or per-brick basis.

### [Conservative Density Evaluation](14319-conservative-density-evaluation.md)
Conservative Density Evaluation is a ray marching optimization that avoids evaluating expensive volumetric material graphs (such as Albedo, Emissive Color, and Extinction) for samples where the participating medium is empty. It uses a user-specified, inexpensive "conservative density" check as a gate; if this check indicates no medium, the expensive material evaluation is skipped entirely. Unlike standard material graph evaluation which runs for every sample, this method uses a cheap scalar/vector check to save performance when density is zero.

### [Epipolar Sampling with 1D Min/Max Binary Tree Optimization](16572-epipolar-sampling-with-1d-min-max-binary-tree-optimization.md)
This method accelerates the calculation of the inscattering integral for volumetric light shafts by casting rays through an epipolar plane defined by the camera and light direction. It utilizes 1D min/max binary trees constructed from shadow map slices to skip large lit or shadowed regions during ray marching, significantly reducing the number of shadow tests required.

### Indicator Grid Ray Marching
A binary map cached and updated during training to signify empty areas, allowing for early termination of ray marching based on transmittance, thereby optimizing ray marching efficiency [S2]. It differs from the original Lerplane which uses a sample-net requiring extensive sampling, by reducing unnecessary point sampling, enabling approximately 5 times faster inference (1.73 fps vs. 0.38 fps) [S2]. Steps: Initialize the indicator grid as fully occupied, assuming all space is dense. Sample a small batch of spatiotemporal points and pass them through the tiny MLP $\theta$ to obtain density. Update the indicator grid based on the obtained density distribution [S2].

### Implicit Surface Geometry Estimation via Softargmax
An implicit surface representation $G$ estimated from volumetric intensity $I_{pf}$ without creating explicit meshed geometry, using ray marching and softargmax for differentiable depth estimation [S3]. Steps: Sample points along each ray with ray marching, and estimate intensity at each sampled point by trilinear interpolation of neighbor voxel intensities of $I_{pf}$ [S3]. Estimate normal $n_g$ at vertex $x_g$ based on distances $d_N, d_S, d_E, d_W$ at neighboring ray samples in concentric hemispherical mapping [S3]. Compute normals of two triangles $\triangle d_N d_E d_S$ and $\triangle d_S d_W d_N$ via cross product, then $n_g$ is normalized sum of these normals [S3]. Formula: $d_{gs} = \frac{\sum_i \omega_i d_i}{\sum_i \omega_i}$, where $d_i$ is ray-marched distance from $x_s$, $\omega_i = e^{\beta I_{pf,i}}$ is probability density function, $I_{pf,i}$ is volume intensity at distance $d_i$, and $\beta$ is hyperparameter [S3]. Parameter: $\beta$ is a hyperparameter determining sensitivity in blending neighboring probabilities, set to $10^3$ in all experiments [S3]. Pitfall: If $I_{pf}$ falls below a threshold, no surface is assumed found. Threshold is $0.05$ for synthetic scenes and $0.2$ for real scenes [S3].

### View-Dependent Visibility Optimization for Monte Carlo Volume Visualization
A view-dependent optimization technique for Monte Carlo ray tracing that modifies the extinction coefficient along rays to enhance the visibility and illumination of important regions, solving the incompatibility between stepwise ray marching optimizations and free-flight distance sampling in Monte Carlo methods [S4]. The core problem addressed is that existing view-dependent optimizations (like [AZD17]) rely on stepwise sampling along rays, which is fundamentally incompatible with the free-flight distance sampling used in state-of-the-art Monte Carlo methods like Woodcock tracking [S4].

### Coarse Cone Tracing
An optimisation to approximate the surface of the SDF and speed up raymarching by using cones that act as 'growing spheres' marched over multiple pixels in a pre-pass [S5, unofficial]. A raymarching optimization where each pixel's ray starts from the end of a previously traced cone rather than the camera's position, reducing the number of steps through empty space [S5, unofficial]. Steps: Cones are marched at a lower resolution in a pre-pass. Each pixel’s ray starts from the end of the cone rather than the camera’s position. Cones are marched at a lower resolution, with individual pixel rays beginning where the cones end [S5, unofficial]. Comparison: Reduces the number of steps each ray must make through empty space compared to standard raymarching from the camera [S5, unofficial]. Usage: Used in the game Claybook [S5, unofficial].

### Decoupled Transmittance and In-scattering
A technique to optimize ray-marching by separating the computation of transmittance and in-scattering to handle heterogeneous media more efficiently [S6, unofficial]. Steps: Step 1: Ray-march and cache transmittance, choosing step-size with respect to frequency content to accurately capture variations. Step 2: Estimate in-scattering using Monte Carlo integration, distributing samples proportional to part of the integrand [S6, unofficial]. Parameter: Uses Equi-angular sampling [Kulla and Fajardo 2012] for the Monte Carlo integration of in-scattering [S6, unofficial].

### Reduced Sampling via Pixel Correlation
A technique proposed by Toth [23] to reduce the number of samples based on the relationship between a pixel and nearby pixels, allowing taking results from each other [S7, unofficial].

## Operating characteristics
*   **Time Complexity**: Depends on the density distribution and occupancy grid sparsity [G]. In empty space, complexity is $O(1)$ per ray due to skipping [G]. In dense regions, it approaches $O(N)$ where $N$ is the number of samples.
*   **Memory Complexity**: $O(V)$ for the occupancy grid or indicator grid, where $V$ is the volume of the grid.
*   **Measured Performance**: The Indicator Grid variant achieves approximately 5 times faster inference (1.73 fps vs. 0.38 fps) compared to methods using extensive sampling [S2].
*   **Scaling**: Scales well with large volumes as empty space is skipped. Performance degrades if the volume is uniformly dense.
*   **Strengths**: Significant speedup in sparse volumes. Reduces memory bandwidth by avoiding unnecessary texture lookups.
*   **Limitations**: Requires precomputation or training of the occupancy/indicator grid. May introduce artifacts if the grid is not updated frequently enough in dynamic scenes.
*   **When to Use**: Large-scale volume datasets with significant empty space. Training phases where density distribution can be learned.
*   **When Not to Use**: Uniformly dense volumes where skipping provides no benefit. Real-time applications where grid update overhead is too high.

## Background
Ray Marching Optimization originated from the need to efficiently render large-scale volume datasets. The concept of space skipping using occupancy grids has been widely adopted in neural rendering and traditional volume rendering. The Indicator Grid method was introduced in the context of deformable tissue reconstruction to optimize ray marching efficiency [S2]. The Coarse Cone Tracing technique was used in the game Claybook to speed up SDF raymarching [S5, unofficial]. The Decoupled Transmittance and In-scattering technique was presented in lectures on participating media [S6, unofficial]. The View-Dependent Visibility Optimization for Monte Carlo Volume Visualization was published to address incompatibilities between stepwise optimizations and Monte Carlo methods [S4].

## Sources
[S1] dehezhang2/RISE-SDF, https://github.com/dehezhang2/RISE-SDF, fetched 2026-10-27 (unofficial)
[S2] Efficient Deformable Tissue Reconstruction via Orthogonal Neural Plane, https://doi.org/10.1109/tmi.2024.3388559, fetched 2026-10-26
[S3] Self-Calibrating, Fully Differentiable NLOS Inverse Rendering, https://doi.org/10.1145/3610548.3618140, fetched 2026-10-27
[S4] View‐Dependent Visibility Optimization for Monte Carlo Volume Visualization, https://doi.org/10.1111/cgf.70064, fetched 2026-11-05
[S5] PDF Generating Signed Distance Fields from Triangle Meshes using Vulkan ..., https://williamwhitehouse.dev/assets/projects/2023/sdf-gen/gen-sdf-from-meshes-using-vulkan-compute-report.pdf, fetched 2026-10-30 (unofficial)
[S6] Participating media, https://imaging.cs.cmu.edu/15-468/2024_spring/lectures/lecture_12.pdf, fetched 2026-10-29 (unofficial)
[S7] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
