# Hierarchical Sampling with Occupancy Grid

Also called: FLASH Renderer, NeRF Hierarchical Sampling

## Overview
Hierarchical Sampling with Occupancy Grid is a two-stage volume rendering method that accelerates Neural Radiance Field (NeRF) training and inference by skipping empty space during coarse sampling and refining sample positions based on coarse weights [S1, unofficial]. It distinguishes itself from sibling methods by explicitly combining an occupancy grid for spatial culling with a hierarchical sampling strategy that uses coarse-stage transmittance weights to guide fine-stage sample placement, thereby concentrating computational effort on visible geometry [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
- Ray origins $O$ and normalized directions $D$ for each pixel [S1, unofficial].
- Near ($n$) and far ($f$) clipping distances [S1, unofficial].
- A neural network model $M$ capable of predicting density $\sigma$ and color $C$ given 3D position and view direction [S1, unofficial].
- An optional occupancy grid structure for empty space skipping [S1, unofficial].
- Hyperparameters: $N_c$ (coarse samples), $N_f$ (fine samples), randomization flag [S1, unofficial].

**Outputs:**
- Integrated RGB color, depth, accumulated opacity, and weights for each ray [S1, unofficial].

### Data Structures

**Occupancy Grid Layout**
The occupancy grid is a 3D boolean tensor used to accelerate ray traversal [S1, unofficial].
- `resolution` (int): The side length of the cubic grid [S1, unofficial].
- `aabb_min` (tensor [3]): Minimum corner of the axis-aligned bounding box (AABB) in world coordinates [S1, unofficial].
- `aabb_max` (tensor [3]): Maximum corner of the AABB in world coordinates [S1, unofficial].
- `density_threshold` (float): Density value below which a voxel is considered empty [S1, unofficial].
- `grid` (bool tensor $[R, R, R]$): Boolean flags indicating occupancy. `True` if the voxel contains non-empty space [S1, unofficial].
- `voxel_size` (tensor [3]): Physical size of each voxel along each axis [S1, unofficial].

### Numbered Steps

1.  **Ray Normalization**: Normalize ray directions $D$ to unit length [S1, unofficial].
2.  **Coarse Sampling**: If an occupancy grid is present, query it to find occupied intervals along the ray within $[n, f]$ and sample $N_c$ points [S1, unofficial]. If no grid is present, sample $N_c$ points uniformly or stratified across $[n, f]$ [S1, unofficial]. Let the coarse t-values be $t_{coarse}$ [S1, unofficial].
3.  **Coarse Rendering**: Evaluate the model at coarse positions to get density $\sigma_{coarse}$ and color $C_{coarse}$ [S1, unofficial]. Compute distances between samples: $dists_i = t_{coarse, i+1} - t_{coarse, i}$ [S1, unofficial]. Handle the last segment by padding with a large value (e.g., $10^{10}$) [S1, unofficial]. Compute alpha: $\alpha_i = 1 - \exp(-\sigma_{coarse, i} \cdot dists_i)$ [S1, unofficial]. Compute transmittance: $T_i = \prod_{j=0}^{i-1} (1 - \alpha_j + \epsilon)$, where $\epsilon = 10^{-10}$ for stability [S1, unofficial]. Compute weights: $w_i = T_i \cdot \alpha_i$ [S1, unofficial]. Integrate color: $C_{coarse}^{int} = \sum w_i C_{coarse, i}$ [S1, unofficial]. Integrate depth: $D_{coarse} = \sum w_i t_{coarse, i}$ [S1, unofficial].
4.  **Bin Construction**: Compute midpoints: $t_{mid, i} = 0.5 (t_{coarse, i} + t_{coarse, i+1})$ [S1, unofficial]. Construct bins array $B$ by concatenating $t_{coarse, 0}$, all $t_{mid}$, and $t_{coarse, N_c-1}$ [S1, unofficial].
5.  **Hierarchical Fine Sampling**: Use the coarse weights $w$ (detached from gradient computation) to sample $N_f$ fine t-values $t_{fine}$ from the bins $B$ [S1, unofficial]. This concentrates samples where the coarse stage predicted high opacity [S1, unofficial].
6.  **Combination and Sorting**: Concatenate coarse and fine t-values: $t_{combined} = \text{sort}([t_{coarse}, t_{fine}])$ [S1, unofficial].
7.  **Fine Rendering**: Evaluate the model at combined positions to get $\sigma_{fine}$ and $C_{fine}$ [S1, unofficial]. Repeat the volume rendering integration steps (alpha, transmittance, weights, color/depth integration) using $t_{combined}$ and fine outputs [S1, unofficial]. If a white background is assumed, add $(1 - A) \cdot C_{bg}$ to the integrated color, where $A$ is the accumulated opacity [S1, unofficial].

### Formulas

**Alpha:**
$$ \alpha = 1.0 - \exp(-\sigma \cdot \Delta t) $$
where $\sigma$ is density and $\Delta t$ is the distance between samples [S1, unofficial].

**Transmittance:**
$$ T_i = \text{cumprod}([1, 1 - \alpha + 10^{-10}])_{i-1} $$
The cumulative product is taken over the term $(1 - \alpha + 10^{-10})$, with a leading 1 for the initial transmittance. $10^{-10}$ is added for numerical stability [S1, unofficial].

**Weights:**
$$ w_i = T_i \cdot \alpha_i $$
[ S1, unofficial]

**Integrated Color:**
$$ C_{int} = \sum_i w_i C_i $$
[ S1, unofficial]

**Depth:**
$$ D = \sum_i w_i t_i $$
[ S1, unofficial]

**Accumulated Opacity:**
$$ A = \sum_i w_i $$
[ S1, unofficial]

**Final Color (White Background):**
$$ C_{final} = C_{int} + (1.0 - A) \cdot C_{bg} $$
If background is not white, $C_{final} = C_{int}$ [S1, unofficial].

### Parameters

- `near` (float): Default 2.0. Near clipping plane [S1, unofficial].
- `far` (float): Default 6.0. Far clipping plane [S1, unofficial].
- `num_coarse_samples` (int): Default 32 [S1, unofficial].
- `num_fine_samples` (int): Default 64 [S1, unofficial].
- `occupancy_grid` (Optional): The acceleration structure [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hierarchical_rendering_with_occupancy_grid(
    rays_o, rays_d, model, occupancy_grid,
    near=2.0, far=6.0, num_coarse=32, num_fine=64,
    randomize=True, white_background=True
):
    # 1. Normalize ray directions
    rays_d = [normalize(d) for d in rays_d]

    # 2. Coarse Sampling
    if occupancy_grid is not None:
        t_coarse = occupancy_grid.sample_occupied_regions(rays_o, rays_d, near, far, num_coarse, randomize)
    else:
        t_coarse = sample_stratified_batch(near, far, num_coarse, randomize)

    # 3. Coarse Rendering
    positions_coarse = []
    directions_coarse = []
    for i, (o, d) in enumerate(zip(rays_o, rays_d)):
        for t in t_coarse[i]:
            positions_coarse.append([o[j] + t * d[j] for j in range(3)])
            directions_coarse.append(d)
    rgb_coarse, density_coarse = model(positions_coarse, directions_coarse)

    dists = []
    for i in range(len(rays_o)):
        for k in range(num_coarse - 1):
            dists.append(t_coarse[i][k+1] - t_coarse[i][k])
        dists.append(1e10)

    alpha = [1.0 - math.exp(-density_coarse[i] * dists[i]) for i in range(len(dists))]
    one_minus_alpha = [1.0 - a + 1e-10 for a in alpha]
    transmittance = [1.0]
    for val in one_minus_alpha[:-1]:
        transmittance.append(transmittance[-1] * val)
    transmittance = transmittance[:-1]

    weights = [transmittance[i] * alpha[i] for i in range(len(alpha))]

    rgb_integrated = [sum(weights[i] * rgb_coarse[i][j] for i in range(len(weights))) for j in range(3)]
    depth = [sum(weights[i] * t_coarse[i // num_coarse][i % num_coarse] for i in range(len(weights)))]
    acc = [sum(weights)]

    # 4. Construct Bins
    t_mid = []
    for i in range(len(rays_o)):
        for k in range(num_coarse - 1):
            t_mid.append(0.5 * (t_coarse[i][k] + t_coarse[i][k+1]))
    bins = [t_coarse[i][0] for i in range(len(rays_o))] + t_mid + [t_coarse[i][-1] for i in range(len(rays_o))]

    # 5. Hierarchical Fine Sampling
    t_fine = sample_hierarchical(bins, weights, num_fine, deterministic=not randomize)

    # 6. Combine and Sort
    t_combined = []
    for i in range(len(rays_o)):
        t_combined.append(sorted(t_coarse[i] + t_fine[i]))

    # 7. Fine Rendering
    positions_fine = []
    directions_fine = []
    for i, (o, d) in enumerate(zip(rays_o, rays_d)):
        for t in t_combined[i]:
            positions_fine.append([o[j] + t * d[j] for j in range(3)])
            directions_fine.append(d)
    rgb_fine, density_fine = model(positions_fine, directions_fine)

    dists_fine = []
    for i in range(len(rays_o)):
        for k in range(len(t_combined[i]) - 1):
            dists_fine.append(t_combined[i][k+1] - t_combined[i][k])
        dists_fine.append(1e10)

    alpha_fine = [1.0 - math.exp(-density_fine[i] * dists_fine[i]) for i in range(len(dists_fine))]
    one_minus_alpha_fine = [1.0 - a + 1e-10 for a in alpha_fine]
    transmittance_fine = [1.0]
    for val in one_minus_alpha_fine[:-1]:
        transmittance_fine.append(transmittance_fine[-1] * val)
    transmittance_fine = transmittance_fine[:-1]

    weights_fine = [transmittance_fine[i] * alpha_fine[i] for i in range(len(alpha_fine))]

    rgb_integrated_fine = [sum(weights_fine[i] * rgb_fine[i][j] for i in range(len(weights_fine))) for j in range(3)]
    depth_fine = [sum(weights_fine[i] * t_combined[i // len(t_combined)][i % len(t_combined[0])] for i in range(len(weights_fine)))]
    acc_fine = [sum(weights_fine)]

    if white_background:
        rgb_final = [rgb_integrated_fine[j] + (1.0 - acc_fine[0]) for j in range(3)]
    else:
        rgb_final = rgb_integrated_fine

    return rgb_final, depth_fine, acc_fine

def normalize(v):
    mag = math.sqrt(sum(x*x for x in v))
    return [x/mag for x in v]

def sample_stratified_batch(near, far, num_samples, randomize):
    t = []
    for _ in range(1):
        if randomize:
            noise = [math.random() for _ in range(num_samples)]
            t.append([near + (far - near) * n for n in noise])
        else:
            t.append([near + (far - near) * i / (num_samples - 1) for i in range(num_samples)])
    return t[0]

def sample_hierarchical(bins, weights, num_samples, deterministic):
    total_weight = sum(weights)
    cdf = []
    running = 0.0
    for w in weights:
        running += w / total_weight
        cdf.append(running)
    samples = []
    for _ in range(num_samples):
        if deterministic:
            u = (math.floor(num_samples / 2) + 0.5) / num_samples
        else:
            u = math.random()
        idx = 0
        while idx < len(cdf) - 1 and cdf[idx] < u:
            idx += 1
        bin_start = bins[idx]
        bin_end = bins[idx + 1]
        samples.append(bin_start + u * (bin_end - bin_start))
    return samples
```

### Edge Cases and Pitfalls
- **Division by Zero**: When computing ray-AABB intersections for the occupancy grid, `rays_d` components can be zero. Add a small epsilon ($10^{-8}$) to `rays_d` components specifically during intersection calculations to prevent division by zero [S1, unofficial].
- **Numerical Stability**: Adding $10^{-10}$ to $(1 - \alpha)$ before `cumprod` prevents NaNs when $\alpha$ is close to 1 [S1, unofficial].
- **Model Input Compatibility**: If the model requires direction inputs but only density is needed for the occupancy query, pass dummy zero directions [S1, unofficial].

## Subtopics

### Distance Map Acceleration
A sibling method that uses a distance map to skip empty space [G]. It differs by storing distance-to-nearest-occupied-voxel values rather than binary occupancy, allowing for more precise entry/exit point calculation [G]. Choose when precise boundary detection is more critical than simple occupancy culling [972-distance-map-acceleration.md].

### Two-stage Ray Marching with Empty-Space Skipping
A sibling method that performs a coarse march to find occupied regions and a fine march within them [G]. It differs by not necessarily using hierarchical sampling based on weights, but rather fixed or uniform refinement within found intervals [G]. Choose when implementation simplicity is preferred over weight-guided sampling [2985-two-stage-ray-marching-with-empty-space-skipping.md].

### Empty Space Filtering (Training-Time Bounding Box)
A sibling method that filters rays during training based on a pre-computed bounding box [G]. It differs by being a static filter rather than a dynamic hierarchical sampling strategy [G]. Choose for static scenes with simple geometry [6752-empty-space-filtering-training-time-bounding-box.md].

### MERF Real-Time Rendering
A sibling method using a multi-resolution hash grid for real-time rendering [G]. It differs by focusing on hash-based encoding for speed rather than hierarchical sampling with an occupancy grid [G]. Choose for real-time applications requiring high frame rates [10175-merf-real-time-rendering.md].

### Ray Marching with Occupancy Grid (Instant-NGP style)
A sibling method that uses an occupancy grid for acceleration in the Instant-NGP framework [G]. It differs by potentially using different sampling strategies (e.g., uniform within occupied blocks) compared to the hierarchical weight-based sampling [G]. Choose when integrating with Instant-NGP's hash encoding [10222-ray-marching-with-occupancy-grid-instant-ngp-style.md].

### VDBEstimator
A sibling method using VDB structures for sparse volume representation [G]. It differs by using a tree-based structure rather than a uniform grid, suitable for very large, sparse scenes [G]. Choose for scenes with extreme sparsity [14369-vdbestimator.md].

### Multi-Scale Uniform Grid
A sibling method using multiple grid resolutions [G]. It differs by using a hierarchy of uniform grids rather than a single occupancy grid with hierarchical sampling [G]. Choose for scenes requiring multi-scale detail [22436-multi-scale-uniform-grid.md].

### Binary Occupancy Grid Pruning
A sibling method that prunes empty voxels from a binary grid [G]. It differs by focusing on storage reduction rather than sampling acceleration [G]. Choose for memory-constrained environments [22719-binary-occupancy-grid-pruning.md].

## Operating characteristics

**Time and Memory Complexity:**
- **Memory:** The occupancy grid requires $O(R^3)$ memory where $R$ is the resolution. For typical resolutions (e.g., 128-256), this is manageable [G]. The hash encoding (if used as in FLASH) adds $O(L \cdot 2^H)$ memory for $L$ levels and hash size $H$ [G].
- **Time:** Coarse sampling is accelerated by skipping empty space, reducing the number of model evaluations. Hierarchical sampling concentrates fine samples in occupied regions, improving convergence speed. Overall training time is significantly reduced compared to vanilla NeRF (e.g., 10-15 minutes vs. hours) [S1, unofficial].

**Measured Performance:**
- On a single GPU, FLASH achieves training times of 10-15 minutes for synthetic scenes (e.g., Lego), compared to 5+ hours for vanilla NeRF [S1, unofficial].
- Performance scales with GPU memory; batch size may need reduction (e.g., to 4096) for 6GB VRAM cards [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Fast training, efficient empty space skipping, high-quality results comparable to vanilla NeRF [S1, unofficial].
- **Limitations:** Requires occupancy grid construction, which adds complexity. Performance may degrade if the occupancy grid is inaccurate or if the scene is extremely dense [G].

**When to Use:**
- Use for NeRF training where speed is critical and the scene has significant empty space [S1, unofficial].
- Use when integrating with Instant-NGP-style hash encoding [S1, unofficial].

**When Not to Use:**
- Avoid for scenes with no empty space, as the overhead of the occupancy grid may not be justified [G].
- Avoid if memory is extremely constrained and the grid resolution cannot be reduced [G].

## Background

**Origin:**
The method is implemented in the FLASH (Fast Learning for Accurate Scene Hashing) project, an experimental implementation of Instant-NGP for Neural Radiance Fields [S1, unofficial]. It was developed to enable fast training of 3D scenes from 2D images on consumer hardware [S1, unofficial].

**History and Development:**
FLASH builds upon the Instant-NGP framework, incorporating hierarchical sampling and occupancy grids to further optimize the rendering pipeline. It is a research and learning project, with ongoing improvements to training speed and memory usage [S1, unofficial].

**Usage:**
Used in applications requiring rapid NeRF training, such as real-time 3D reconstruction from images, and as a baseline for comparing faster NeRF variants [S1, unofficial].

## Sources

[S1] InanXR/FLASH, https://github.com/InanXR/FLASH, fetched 2026-10-27 (unofficial)
