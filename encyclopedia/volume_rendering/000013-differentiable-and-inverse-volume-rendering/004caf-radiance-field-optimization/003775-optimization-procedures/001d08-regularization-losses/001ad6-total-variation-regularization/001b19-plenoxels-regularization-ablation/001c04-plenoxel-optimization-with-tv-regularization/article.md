# Plenoxel Optimization with TV Regularization

Also called: Chambolle-Pock TV, Plenoxel RM-SProp Optimization, Plenoxels TV and sparsity regularization, TV regularization, Total Variation Reconstruction

## Overview
Plenoxel Optimization with TV Regularization trains sparse voxel-based radiance fields by minimizing a composite loss of mean squared error (MSE) reconstruction and isotropic Total Variation (TV) regularization [S1][S2, unofficial]. It addresses visual artifacts and ill-conditioning inherent in high-dimensional, non-convex voxel optimization by employing the RM-SProp optimizer and stochastic sampling of rays and voxels [S1][S2, unofficial].

## How it works
The method optimizes the parameters of a sparse voxel grid, consisting of voxel opacities ($\sigma$) and spherical harmonic (SH) coefficients, to match ground truth images [S1][S2, unofficial]. The optimization is driven by a total loss function that penalizes reconstruction error and enforces spatial smoothness via TV regularization [S1][S2, unofficial].

### Inputs and Outputs
*   **Inputs:** Ground truth images and corresponding camera poses [S1][S2, unofficial]. A sparse voxel grid structure initialized with density and SH coefficients [S1][S2, unofficial]. Scene type (bounded, forward-facing, or 360°) to determine regularization weights [S1][S2, unofficial].
*   **Outputs:** Optimized voxel opacities ($\sigma$) and SH coefficients [S1][S2, unofficial].

### Data Structures
The core data structure is a sparse voxel grid [S1][S2, unofficial]. Each active voxel $\mathbf{v}$ stores an opacity scalar $\sigma$ and a vector of SH coefficients representing directional color/intensity [S1][S2, unofficial]. The dimensionality $D$ is the total number of density and SH coefficients stored at each voxel [S1][S2, unofficial].

### Formulas
The total loss $\mathcal{L}$ is defined as [S1][S2, unofficial]:

$$
\mathcal{L} = \mathcal{L}_{recon} + \lambda_{TV} \mathcal{L}_{TV}
$$

Where:
*   $\mathcal{L}_{recon}$ is the MSE reconstruction loss:
    $$
    \mathcal{L}_{recon} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \|C(\mathbf{r}) - \hat{C}(\mathbf{r})\|_2^2
    $$
    Here, $\mathcal{R}$ is a stochastic batch of rays, $C(\mathbf{r})$ is the ground truth color, and $\hat{C}(\mathbf{r})$ is the rendered color [S1][S2, unofficial].

*   $\mathcal{L}_{TV}$ is the isotropic Total Variation regularizer:
    $$
    \mathcal{L}_{TV} = \frac{1}{|\mathcal{V}|} \sum_{\substack{\mathbf{v} \in \mathcal{V} \\ d \in [D]}} \sqrt{\Delta_x^2(\mathbf{v}, d) + \Delta_y^2(\mathbf{v}, d) + \Delta_z^2(\mathbf{v}, d)}
    $$
    Here, $\mathcal{V}$ is a stochastic batch of active voxels, $D$ is the total number of coefficients per voxel, and $\Delta^2$ terms represent the squared differences between adjacent voxel values normalized by the voxel resolution [S1][S2, unofficial]. Specifically, $\Delta_x^2(\mathbf{v}, d)$ is the squared difference between the $d$-th coefficient in voxel $\mathbf{v}=(i,j,k)$ and its neighbor $(i+1,j,k)$, normalized by the voxel size [S1][S2, unofficial]. Analogous definitions apply for $\Delta_y^2$ and $\Delta_z^2$ [G].

### Parameters
*   **TV Weight ($\lambda_{TV}$):** Fixed per scene type (bounded, forward-facing, 360°). Different weights are applied to SH coefficients and opacity ($\sigma$) values [S1][S2, unofficial].
*   **Optimizer:** RM-SProp (Root-Mean-Square Propagation) [S1][S2, unofficial]. This is chosen to handle ill-conditioning without the computational complexity of second-order methods like Newton's method [S1][S2, unofficial].
*   **Learning Rate:** Fixed for all scenes in main experiments. Tuned separately for opacity and harmonic coefficients [S1][S2, unofficial]. The schedule follows JAXNeRF and Mip-NeRF [S1][S2, unofficial].

### Numbered Steps
1.  **Initialize:** Initialize the sparse voxel grid with density and SH coefficients [S1][S2, unofficial].
2.  **Sample Rays and Voxels:** For each optimization step, draw a stochastic batch of rays $\mathcal{R}$ and a stochastic batch of active voxels $\mathcal{V}$ [S1][S2, unofficial].
3.  **Render:** For each ray in $\mathcal{R}$, render the color $\hat{C}(\mathbf{r})$ by accumulating contributions from the voxels along the ray [G].
4.  **Compute Reconstruction Loss:** Calculate $\mathcal{L}_{recon}$ using the MSE between rendered colors and ground truth colors [S1][S2, unofficial].
5.  **Compute TV Loss:** For each voxel $\mathbf{v}$ in $\mathcal{V}$ and each coefficient $d \in [D]$, compute the squared differences with neighbors in x, y, and z directions, normalized by voxel resolution. Sum these to compute $\mathcal{L}_{TV}$ [S1][S2, unofficial].
6.  **Combine Losses:** Compute total loss $\mathcal{L} = \mathcal{L}_{recon} + \lambda_{TV} \mathcal{L}_{TV}$ [S1][S2, unofficial].
7.  **Backpropagate:** Compute gradients of $\mathcal{L}$ with respect to voxel parameters [S1][S2, unofficial].
8.  **Update:** Update voxel parameters using the RM-SProp optimizer [S1][S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def optimize_plenoxel_tv(voxel_grid, rays, gt_colors, camera_poses, 
                         lambda_tv_sigma, lambda_tv_sh, lr_sigma, lr_sh, 
                         num_iterations, batch_size_rays, batch_size_voxels, 
                         voxel_resolution):
    """
    Optimizes Plenoxel grid with TV regularization using RM-SProp.
    
    Args:
        voxel_grid: dict mapping (i,j,k) -> {'sigma': float, 'sh': list[float]}
        rays: list of ray objects
        gt_colors: list of ground truth color vectors
        camera_poses: list of camera pose matrices
        lambda_tv_sigma: TV weight for opacity
        lambda_tv_sh: TV weight for SH coefficients
        lr_sigma: Learning rate for opacity
        lr_sh: Learning rate for SH coefficients
        num_iterations: Number of optimization steps
        batch_size_rays: Number of rays per batch
        batch_size_voxels: Number of voxels per batch
        voxel_resolution: scalar voxel size for normalization
    """
    # RM-SProp state: mean square of gradients
    rms_sigma = {k: 0.0 for k in voxel_grid}
    rms_sh = {k: [0.0] * len(v['sh']) for k, v in voxel_grid.items()}
    
    for step in range(num_iterations):
        # 1. Sample rays and voxels stochastically
        ray_batch = random.sample(rays, batch_size_rays)
        voxel_coords = random.sample(list(voxel_grid.keys()), batch_size_voxels)
        
        # 2. Render rays to get predicted colors [G]
        rendered_colors = render_rays(ray_batch, voxel_grid, camera_poses)
        gt_batch = [gt_colors[rays.index(r)] for r in ray_batch]
        
        # 3. Compute Reconstruction Loss (MSE)
        l_recon = sum((c - p)**2 for c, p in zip(gt_batch, rendered_colors)) / len(ray_batch)
        
        # 4. Compute TV Loss
        l_tv = compute_tv_loss(voxel_coords, voxel_grid, lambda_tv_sigma, lambda_tv_sh, voxel_resolution)
        
        # 5. Total Loss
        l_total = l_recon + l_tv
        
        # 6. Backpropagate to get gradients [G]
        grads_sigma, grads_sh = compute_gradients(l_total, voxel_grid)
        
        # 7. Update with RM-SProp
        for coord in voxel_coords:
            # Update sigma
            g = grads_sigma[coord]
            rms_sigma[coord] = 0.9 * rms_sigma[coord] + 0.1 * (g ** 2)
            voxel_grid[coord]['sigma'] -= lr_sigma * g / (math.sqrt(rms_sigma[coord]) + 1e-8)
            
            # Update SH coefficients
            for d in range(len(grads_sh[coord])):
                g_d = grads_sh[coord][d]
                rms_sh[coord][d] = 0.9 * rms_sh[coord][d] + 0.1 * (g_d ** 2)
                voxel_grid[coord]['sh'][d] -= lr_sh * g_d / (math.sqrt(rms_sh[coord][d]) + 1e-8)

def compute_tv_loss(voxel_coords, voxel_grid, lambda_tv_sigma, lambda_tv_sh, voxel_resolution):
    """
    Computes isotropic TV loss for sampled voxels.
    """
    tv_loss = 0.0
    count = 0
    
    for coord in voxel_coords:
        i, j, k = coord
        neighbors = [
            (i + 1, j, k), (i, j + 1, k), (i, j, k + 1)
        ]
        
        # Compute TV for sigma
        sigma_diffs_sq = []
        for n in neighbors:
            if n in voxel_grid:
                diff = (voxel_grid[coord]['sigma'] - voxel_grid[n]['sigma']) / voxel_resolution
                sigma_diffs_sq.append(diff ** 2)
        tv_loss += lambda_tv_sigma * math.sqrt(sum(sigma_diffs_sq))
        count += 1
        
        # Compute TV for SH coefficients
        for d in range(len(voxel_grid[coord]['sh'])):
            sh_diffs_sq = []
            for n in neighbors:
                if n in voxel_grid:
                    diff = (voxel_grid[coord]['sh'][d] - voxel_grid[n]['sh'][d]) / voxel_resolution
                    sh_diffs_sq.append(diff ** 2)
            tv_loss += lambda_tv_sh * math.sqrt(sum(sh_diffs_sq))
            count += 1
            
    return tv_loss / count

def render_rays(rays, voxel_grid, camera_poses):
    """[G] Composites voxel contributions along rays using standard volume rendering integration."""
    return [None] * len(rays)

def compute_gradients(loss, voxel_grid):
    """[G] Invokes the framework's automatic differentiation to compute gradients w.r.t. voxel parameters."""
    return {k: 0.0 for k in voxel_grid}, {k: [0.0] * len(v['sh']) for k, v in voxel_grid.items()}
```

### Edge Cases and Pitfalls
*   **Ill-conditioning:** The optimization problem is poorly conditioned due to the high dimensionality and non-convexity. Using standard gradient descent may lead to slow convergence or instability. RM-SProp is specifically chosen to mitigate this [S1][S2, unofficial].
*   **Artifact Visibility:** TV regularization is crucial for preventing visual artifacts, especially in forward-facing scenes. Without it, artifacts may be visible even if PSNR metrics do not reflect them [S1][S2, unofficial].
*   **Stochastic Sampling:** Using stochastic samples for rays and voxels accelerates training but may introduce noise. The batch sizes must be chosen carefully to balance speed and stability [S1][S2, unofficial].
*   **Voxel Resolution:** The TV loss calculation requires normalization by voxel resolution. Incorrect normalization can lead to incorrect smoothing behavior [S1][S2, unofficial].

## Subtopics

### [Sparse Gradient Optimization](1459-sparse-gradient-optimization.md)
Leverages the sparsity of gradients in early training stages to focus computation on active voxels, offering significant speedups over dense gradient methods.

## Operating characteristics
*   **Time Complexity:** The method uses stochastic sampling of rays and voxels, reducing the per-step complexity compared to full-grid updates [S1][S2, unofficial]. Not given in the sources.
*   **Memory Complexity:** Depends on the number of active voxels and their SH coefficients. Not given in the sources.
*   **Performance:** TV regularization significantly improves visual quality by reducing artifacts. RM-SProp provides stable convergence without the overhead of second-order methods [S1][S2, unofficial].
*   **Strengths:** Effective at removing artifacts, handles ill-conditioning well, efficient stochastic sampling [S1][S2, unofficial].
*   **Limitations:** Requires careful tuning of TV weights and learning rates [S1][S2, unofficial].
*   **When to Use:** When visual quality is critical and artifacts are a concern, especially in forward-facing or unbounded scenes. When computational resources are limited for second-order methods [S1][S2, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
Plenoxels was introduced by Fridovich-Keil et al. in 2022 [S1][S2, unofficial]. The method extends the idea of neural radiance fields (NeRF) by using sparse voxel grids and spherical harmonics instead of neural networks, enabling faster training and rendering. The use of TV regularization and RM-SProp was proposed to address the optimization challenges specific to this voxel-based representation [S1][S2, unofficial]. The approach has been applied to synthetic and real-world scenes, including forward-facing and 360° settings [S1][S2, unofficial].

## Sources
[S1] Plenoxels: Radiance Fields without Neural Networks, https://doi.org/10.1109/cvpr52688.2022.00542, fetched 2026-10-26
[S2] CVPR 2022 Open Access Repository, https://openaccess.thecvf.com/content/CVPR2022/html/Fridovich-Keil_Plenoxels_Radiance_Fields_Without_Neural_Networks_CVPR_2022_paper.html, fetched 2026-10-27 (unofficial)
