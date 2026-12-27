# Coarse-to-Fine Optimization with Pruning

Also called: Plenoxel Coarse-to-Fine Optimization, Plenoxel Grid with Trilinear Interpolation Optimization, Plenoxel Subdivision and Pruning

## Overview
Coarse-to-Fine Optimization with Pruning is a hierarchical training strategy for explicit voxel-based radiance field representations that achieves high-resolution results by iteratively refining a voxel grid while removing empty space [S1][S2, unofficial]. It solves the memory and optimization difficulty of training large, dense voxel grids by starting with a coarse grid, pruning unoccupied voxels, and subdividing the remaining structure [S1][S2, unofficial]. It distinguishes itself from static grid methods by dynamically adapting the grid topology and from neural implicit methods by maintaining an explicit, cache-friendly data structure [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of training images with known camera poses, a target final resolution (e.g., $512^3$), and initial coarse resolution (e.g., $256^3$) [S1][S2, unofficial].
- Output: An optimized voxel grid containing density and spherical harmonic coefficients at the target resolution [S1][S2, unofficial].

**Data Structures:**
The method uses a dense 3D grid. For each voxel $i$, the data structure stores:
- Density $\sigma_i$: A scalar value representing volume density [S1][S2, unofficial].
- Spherical Harmonic (SH) coefficients: A vector of coefficients representing view-dependent color [S1][S2, unofficial].
- The grid is indexed by 3D coordinates $(x, y, z)$ [G].

**Parameters:**
- Initial resolution $N_{init}$: Typically $256^3$ for synthetic scenes [S1][S2, unofficial].
- Final resolution $N_{final}$: Typically $512^3$ for synthetic scenes [S1][S2, unofficial].
- Pruning threshold $T$: A scalar threshold for voxel removal [S1][S2, unofficial]. The sources cite the PlenOctrees method for the specific weight calculation, but do not provide a single universal constant for $T$, implying it is a hyperparameter tuned per scene or dataset [S1][S2, unofficial].
- Dilation: A structural guard applied during pruning [S1][S2, unofficial].

**Numbered Steps:**

1. **Initialize:** Create a dense voxel grid at the initial coarse resolution $N_{init}^3$ [S1][S2, unofficial]. Initialize voxel densities and SH coefficients (e.g., to zero or small random values) [G].

2. **Optimize:** Train the grid parameters using a loss function $\mathcal{L}$ composed of reconstruction loss $\mathcal{L}_{recon}$ (MSE between rendered and ground truth pixel colors) and Total Variation (TV) regularization $\mathcal{L}_{TV}$ [S1]:
   $$ \mathcal{L} = \mathcal{L}_{recon} + \lambda_{TV} \mathcal{L}_{TV} $$
   Optimize until convergence or a fixed number of steps [G].

3. **Prune:** Remove voxels deemed unoccupied [S1]. For each voxel $i$, calculate its maximum weight $W_i$ over all training rays $\mathcal{R}$:
   $$ W_i = \max_{\mathbf{r} \in \mathcal{R}} \left( T_i (1 - \exp(-\sigma_i \delta_i)) \right) $$
   where $T_i$ is the transmittance up to the voxel, $\sigma_i$ is the density, and $\delta_i$ is the step size [S1][S2, unofficial]. Alternatively, prune based directly on the density value $\sigma_i$ [S1][S2, unofficial].
   
   **Pitfall Handling (Dilation):** Naive pruning causes artifacts because trilinear interpolation uses values from immediate exterior voxels [S1]. To prevent this, perform a dilation operation: a voxel is only pruned if it AND all its immediate neighbors are deemed unoccupied (i.e., their weight/density is below the threshold) [S1][S2, unofficial].

4. **Refine (Subdivide):** Subdivide each remaining voxel in half along each dimension [S1]. If the current resolution is $N^3$, the new resolution becomes $(2N)^3$ [S1]. This doubles the grid dimensions in each axis [S1][S2, unofficial].

5. **Initialize New Values:** Use trilinear interpolation to initialize the density and SH coefficients for the new, finer resolution grid based on the optimized coarser grid values [S1][S2, unofficial]. This allows the method to resize between arbitrary resolutions, not just powers of two [S1][S2, unofficial].

6. **Repeat:** Return to Step 2 and optimize the new, finer grid [S1]. Repeat Steps 3-6 until the target resolution $N_{final}$ is reached or exceeded [S1][S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def coarse_to_fine_optimization(training_data, initial_res, final_res, pruning_threshold, lambda_tv):
    current_res = initial_res
    grid_density = np.zeros((current_res, current_res, current_res))
    grid_sh = np.zeros((current_res, current_res, current_res, 3, 16))
    grid_density[:] = 0.0
    grid_sh[:] = 0.0

    while current_res < final_res:
        grid_density, grid_sh = optimize_grid(grid_density, grid_sh, training_data, lambda_tv)
        voxel_weights = compute_max_voxel_weights(grid_density, training_data.rays)
        to_prune = voxel_weights < pruning_threshold
        dilated_prune_mask = apply_dilation(to_prune)
        grid_density[dilated_prune_mask] = 0.0
        grid_sh[dilated_prune_mask] = 0.0
        new_res = current_res * 2
        grid_density, grid_sh = resize_grid_trilinear(grid_density, grid_sh, new_res)
        current_res = new_res
        if current_res >= final_res:
            break
    grid_density, grid_sh = optimize_grid(grid_density, grid_sh, training_data, lambda_tv)
    return grid_density, grid_sh

def optimize_grid(density, sh, data, lambda_tv):
    # Standard optimizer step (e.g., Adam) [G]
    for step in range(1000):
        rendered = render_voxel_grid(density, sh, data.rays)
        loss = np.mean((rendered - data.gt_colors) ** 2) + lambda_tv * total_variation(density)
        # Update parameters using optimizer [G]
        pass
    return density, sh

def compute_max_voxel_weights(density, rays):
    weights = np.zeros_like(density)
    for ray in rays:
        t = ray.origin[0]
        T = 1.0
        while t < ray.far_bound:
            voxel_idx = world_to_grid(ray.origin + ray.direction * t)
            sigma = density[voxel_idx]
            delta = ray.step_size
            weight = T * (1.0 - np.exp(-sigma * delta))
            weights[voxel_idx] = np.maximum(weights[voxel_idx], weight)
            T *= np.exp(-sigma * delta)
            t += delta
    return weights

def apply_dilation(mask):
    dilated = np.zeros_like(mask, dtype=bool)
    for i in range(mask.shape[0]):
        for j in range(mask.shape[1]):
            for k in range(mask.shape[2]):
                if mask[i, j, k]:
                    neighbors = mask[max(0,i-1):min(mask.shape[0],i+2),
                                    max(0,j-1):min(mask.shape[1],j+2),
                                    max(0,k-1):min(mask.shape[2],k+2)]
                    if np.all(neighbors):
                        dilated[i, j, k] = True
    return dilated

def resize_grid_trilinear(density, sh, new_res):
    old_res = density.shape[0]
    new_density = np.zeros((new_res, new_res, new_res))
    new_sh = np.zeros((new_res, new_res, new_res, sh.shape[3], sh.shape[4]))
    scale = new_res / old_res
    for x in range(new_res):
        for y in range(new_res):
            for z in range(new_res):
                fx, fy, fz = x / scale, y / scale, z / scale
                new_density[x, y, z] = trilinear_sample(density, fx, fy, fz)
                new_sh[x, y, z] = trilinear_sample(sh, fx, fy, fz)
    return new_density, new_sh

def trilinear_sample(grid, fx, fy, fz):
    x0, y0, z0 = np.floor(fx).astype(int), np.floor(fy).astype(int), np.floor(fz).astype(int)
    x1, y1, z1 = min(x0 + 1, grid.shape[0] - 1), min(y0 + 1, grid.shape[1] - 1), min(z0 + 1, grid.shape[2] - 1)
    dx, dy, dz = fx - x0, fy - y0, fz - z0
    c00 = (1 - dx) * grid[x0, y0, z0] + dx * grid[x1, y0, z0]
    c10 = (1 - dx) * grid[x0, y1, z0] + dx * grid[x1, y1, z0]
    c01 = (1 - dx) * grid[x0, y0, z1] + dx * grid[x1, y0, z1]
    c11 = (1 - dx) * grid[x0, y1, z1] + dx * grid[x1, y1, z1]
    return (1 - dy) * ((1 - dz) * c00 + dz * c01) + dy * ((1 - dz) * c10 + dz * c11)
```

**Edge Cases and Pitfalls:**
- **Interpolation Artifacts:** Pruning voxels adjacent to surfaces without dilation causes color and density artifacts because trilinear interpolation samples from the now-empty exterior voxels [S1][S2, unofficial].
- **Resolution Scaling:** The method supports arbitrary resolution scaling via trilinear interpolation, not just powers of two [S1][S2, unofficial].

## Subtopics

### [Progressive Sparse Voxels Optimization](2546-progressive-sparse-voxels-optimization.md)
Progressive Sparse Voxels Optimization is a coarse-to-fine reconstruction strategy for explicit voxel representations that gradually refines a 3D scene by alternating between field optimization and structural modification of a Sparse Voxel Octree (SVO). It distinguishes itself from static grid methods by dynamically pruning voxels and subdividing occupied regions to balance memory efficiency and geometric detail. It builds on [Coarse-to-Fine Optimization with Pruning](1153-coarse-to-fine-optimization-with-pruning.md) by introducing specific heuristics for voxel sampling rates and priority-based subdivision.

### Fine detail reconstruction
Fine detail reconstruction is a second optimization stage that reconstructs surface details and view-dependent effects using a higher-resolution voxel grid and a hybrid explicit-implicit representation, freezing the coarse geometry grid [S3]. It builds on [Coarse-to-Fine Optimization with Pruning](1153-coarse-to-fine-optimization-with-pruning.md) by focusing computational resources on unknown space identified by the coarse grid [S3].

**Definition:**
A two-stage process where the coarse density grid is frozen, and a fine grid is allocated only to regions not classified as "known free space" [S3].

**Steps:**
1. **Freeze Coarse Grid:** The optimized coarse density grid $V^{(density)(c)}$ is frozen [S3].
2. **Define Known Free Space:** A query point is in known free space if the post-activated alpha value from $V^{(density)(c)}$ is less than a threshold $\tau^{(c)}$ [S3]. Otherwise, it is in unknown space [S3].
3. **Fine Voxels Allocation:** Densely query $V^{(density)(c)}$ to find a bounding box (BBox) tightly enclosing the unknown space [S3]. Derive voxel size $s^{(f)}$ and grid dimensions $N^{(f)}_x, N^{(f)}_y, N^{(f)}_z$ from an expected total voxel count $M^{(f)}$ [S3].
4. **Fine-stage Points Sampling:** Filter out rays not intersecting the known free space [S3]. Adjust ray near/far bounds ($t^{(near)}, t^{(far)}$) to the ray-box intersection endpoints [S3]. Do not adjust $t^{(near)}$ if the ray origin $x_0$ is already inside the BBox [S3].
5. **Progressive Scaling:** Start with half the target voxels $\lfloor M^{(f)} / 2 \rfloor$ [S3]. At checkpoint steps, double the number of voxels by resizing the fine density and feature grids via trilinear interpolation until $M^{(f)}$ is reached [S3].
6. **Hybrid Representation:** Use a fine density grid $V^{(density)(f)}$ for geometry and a feature voxel grid $V^{(feat)(f)}$ combined with a shallow MLP for view-dependent color [S3].

**Parameters:**
- $M^{(f)}$: Hyperparameter for the expected total number of voxels in the fine stage [S3].
- $D$: Hyperparameter for feature-space dimension in the feature voxel grid $V^{(feat)(f)}$ [S3].
- $\tau^{(c)}$: Threshold for known free space classification [S3].

## Operating characteristics
- **Time Complexity:** The method is iterative [G]. Each stage involves optimization (gradient descent) and grid operations (pruning, interpolation) [S1][S3]. Trilinear interpolation is $O(1)$ per query but requires accessing 8 neighboring voxels [G].
- **Memory Complexity:** Memory usage is dominated by the voxel grid size [G]. Pruning reduces memory usage compared to a full dense grid at the final resolution, but the method still uses a dense grid structure for the remaining voxels, unlike sparse octree methods [S1][S3]. The fine detail reconstruction adds memory for the hybrid representation (feature grid + MLP) [S3].
- **Measured Performance:** Trilinear interpolation at resolution $128^3$ outperforms nearest neighbor interpolation at $256^3$ in terms of optimization quality and effective resolution [S1][S2, unofficial].
- **Strengths:** High-quality results with fast rendering (no neural network inference during rendering). Efficient memory usage compared to full dense grids at high resolution [S1][S2, unofficial].
- **Limitations:** Pruning can cause artifacts if not handled with dilation. The fine detail reconstruction adds complexity and requires careful tuning of $M^{(f)}$ and $\tau^{(c)}$ [S3].
- **When to use:** When high-resolution radiance field reconstruction is needed and rendering speed is critical, and when memory constraints prevent using a single massive dense grid [S1][S2, unofficial].

## Background
Coarse-to-Fine Optimization with Pruning was introduced in the Plenoxels paper by Fridovich-Keil et al. in 2022 [S1][S2, unofficial]. It builds on the PlenOctrees method [S1][S2, unofficial] for voxel pruning. The method was designed to enable fast radiance field reconstruction from sparse views without using neural networks, leveraging the speed of explicit voxel grids and spherical harmonics [S1][S2, unofficial]. The fine detail reconstruction variant was introduced in the Direct Voxel Grid Optimization paper by Liao et al. in 2022 [S3].

## Sources
[S1] Plenoxels: Radiance Fields without Neural Networks, https://doi.org/10.1109/cvpr52688.2022.00542, fetched 2026-10-26
[S2] CVPR 2022 Open Access Repository, https://openaccess.thecvf.com/content/CVPR2022/html/Fridovich-Keil_Plenoxels_Radiance_Fields_Without_Neural_Networks_CVPR_2022_paper.html, fetched 2026-10-27 (unofficial)
[S3] Direct Voxel Grid Optimization: Super-fast Convergence for Radiance Fields Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00538, fetched 2026-10-26
