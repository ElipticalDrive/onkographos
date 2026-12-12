# Plenoxel Optimization with TV Regularization

Also called: Chambolle-Pock TV, Plenoxel RM-SProp Optimization, Plenoxels TV and sparsity regularization, TV regularization, Total Variation Reconstruction

## Overview
This method optimizes the voxel opacities ($\sigma$) and spherical harmonic (SH) coefficients of a Plenoxel grid by minimizing a composite loss function consisting of a mean squared error (MSE) reconstruction term and a Total Variation (TV) regularization term [S1][S2, unofficial]. It solves the problem of visual artifacts, such as floaters and holes, which arise when optimizing high-dimensional, non-convex radiance fields without smoothness constraints [S1][S2, unofficial]. It distinguishes itself from sibling methods by explicitly penalizing the spatial gradient magnitude of voxel coefficients to enforce local smoothness, using the RM-SProp optimizer to handle ill-conditioning without the computational cost of second-order methods [S1][S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A sparse voxel grid containing opacity values ($\sigma$) and SH coefficients for each active voxel; a set of training rays $\mathcal{R}$ with ground truth colors $C(\mathbf{r})$; scene type (bounded, forward-facing, or 360°) to determine regularization weights [S1][S2, unofficial].
*   **Output:** Optimized voxel grid with refined $\sigma$ and SH coefficients [S1][S2, unofficial].

**Data Structures**
*   **Voxel Grid:** A sparse 3D grid where each active voxel $\mathbf{v} := (i, j, k)$ stores a vector of coefficients [S1][S2, unofficial]. The dimensionality $D$ includes one opacity value and multiple SH coefficients (typically $D=1 + L_{max}^2$ depending on the SH degree used) [S1][S2, unofficial].
*   **Ray Buffer:** A batch of rays $\mathcal{R}$ sampled for the current optimization step [G].
*   **Voxel Buffer:** A stochastic subset of active voxels $\mathcal{V}$ sampled for the current optimization step [G].

**Parameters**
*   $\lambda_{TV}$: TV regularization weight. Fixed per scene type (bounded, forward-facing, 360°) and differs for SH coefficients versus opacity values [S1][S2, unofficial].
*   Learning Rate: Fixed for all scenes in main experiments, but tuned separately for opacity and harmonic coefficients [S1][S2, unofficial]. Uses the same schedule as JAXNeRF and Mip-NeRF [S1][S2, unofficial].
*   Optimizer: RM-SProp [S1][S2, unofficial].

**Numbered Steps**
1.  **Sample Rays:** Randomly sample a batch of rays $\mathcal{R}$ from the training set [S1][S2, unofficial].
2.  **Sample Voxels:** Randomly sample a subset of active voxels $\mathcal{V}$ from the grid [S1][S2, unofficial].
3.  **Compute Reconstruction Loss ($\mathcal{L}_{recon}$):**
    For each ray $\mathbf{r} \in \mathcal{R}$, render the color $\hat{C}(\mathbf{r})$ using the current voxel grid [S1][S2, unofficial]. Compute the MSE:
    $$ \mathcal{L}_{recon} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \|C(\mathbf{r}) - \hat{C}(\mathbf{r})\|_2^2 $$
    where $C(\mathbf{r})$ is the ground truth color [S1][S2, unofficial].
4.  **Compute TV Regularization ($\mathcal{L}_{TV}$):**
    For each voxel $\mathbf{v} := (i, j, k) \in \mathcal{V}$ and each coefficient dimension $d \in [D]$:
    a. Calculate the squared difference between the $d$-th value in voxel $\mathbf{v}$ and its neighbor in the x-direction, normalized by the resolution scale:
    $$ \Delta_x^2(\mathbf{v}, d) = \frac{(val(\mathbf{v}, d) - val(i+1, j, k, d))^2}{\text{resolution}^2} $$
    b. Similarly calculate $\Delta_y^2(\mathbf{v}, d)$ and $\Delta_z^2(\mathbf{v}, d)$ for neighbors $(i, j+1, k)$ and $(i, j, k+1)$ [S1][S2, unofficial].
    c. If a neighbor is missing (e.g., at grid boundaries or due to sparsity), skip the term for that direction [S1].
    d. Compute the TV loss for the voxel:
    $$ \mathcal{L}_{TV}(\mathbf{v}) = \sqrt{\Delta_x^2(\mathbf{v}, d) + \Delta_y^2(\mathbf{v}, d) + \Delta_z^2(\mathbf{v}, d)} $$
    e. Average over all sampled voxels and dimensions:
    $$ \mathcal{L}_{TV} = \frac{1}{|\mathcal{V}|} \sum_{\substack{\mathbf{v} \in \mathcal{V} \\ d \in [D]}} \mathcal{L}_{TV}(\mathbf{v}) $$
5.  **Compute Total Loss:**
    $$ \mathcal{L} = \mathcal{L}_{recon} + \lambda_{TV} \mathcal{L}_{TV} $$
    Note: Different $\lambda_{TV}$ weights are applied to SH coefficients and $\sigma$ values [S1][S2, unofficial].
6.  **Optimize:**
    Use the RM-SProp optimizer to update the voxel coefficients based on the gradient of $\mathcal{L}$ [S1][S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_plenoxel_step(voxel_data, rays, gt_colors, rendered_colors, batch_voxel_keys, lambda_tv_sh, lambda_tv_sigma, lr_sigma, lr_sh, resolution):
    # voxel_data: dict mapping (i,j,k) to {'density': float, 'sh_coeffs': list[float], 'sq_grad_avg': float}
    # batch_voxel_keys: list of (i,j,k) tuples to sample for TV
    # resolution: float, normalization factor for spatial differences [G]
    
    # 1. Compute MSE reconstruction loss
    mse_loss = 0.0
    for c_gt, c_hat in zip(gt_colors, rendered_colors):
        mse_loss += sum((c_gt[i] - c_hat[i])**2 for i in range(len(c_gt)))
    mse_loss /= len(rays)

    # 2. Compute TV regularization loss
    tv_sh_loss = 0.0
    tv_sigma_loss = 0.0
    voxel_count = 0
    for coords in batch_voxel_keys:
        if coords not in voxel_data:
            continue
        voxel = voxel_data[coords]
        sh_coeffs = voxel['sh_coeffs']
        density = voxel['density']
        i, j, k = coords
        
        # Compute TV for SH coefficients
        for d in range(len(sh_coeffs)):
            val_d = sh_coeffs[d]
            dx2 = dy2 = dz2 = 0.0
            n_x = voxel_data.get((i+1, j, k))
            if n_x: dx2 = ((val_d - n_x['sh_coeffs'][d])**2) / (resolution**2)
            n_y = voxel_data.get((i, j+1, k))
            if n_y: dy2 = ((val_d - n_y['sh_coeffs'][d])**2) / (resolution**2)
            n_z = voxel_data.get((i, j, k+1))
            if n_z: dz2 = ((val_d - n_z['sh_coeffs'][d])**2) / (resolution**2)
            tv_sh_loss += (dx2 + dy2 + dz2)**0.5
            
        # Compute TV for density
        val_d = density
        dx2 = dy2 = dz2 = 0.0
        n_x = voxel_data.get((i+1, j, k))
        if n_x: dx2 = ((val_d - n_x['density'])**2) / (resolution**2)
        n_y = voxel_data.get((i, j+1, k))
        if n_y: dy2 = ((val_d - n_y['density'])**2) / (resolution**2)
        n_z = voxel_data.get((i, j, k+1))
        if n_z: dz2 = ((val_d - n_z['density'])**2) / (resolution**2)
        tv_sigma_loss += (dx2 + dy2 + dz2)**0.5
        voxel_count += 1
        
    if voxel_count > 0:
        tv_sh_loss /= voxel_count
        tv_sigma_loss /= voxel_count
    else:
        tv_sh_loss = 0.0
        tv_sigma_loss = 0.0

    # 3. Combine losses with separate weights for SH and density
    total_loss = mse_loss + lambda_tv_sh * tv_sh_loss + lambda_tv_sigma * tv_sigma_loss

    # 4. Update parameters via automatic differentiation framework [G]
    # Gradients are computed per-parameter for RM-SProp
    for coords, v in voxel_data.items():
        # Update density
        g_sigma = v.get('grad_density', 0.0)
        v['sq_grad_avg'] = 0.9 * v.get('sq_grad_avg', 0.0) + 0.1 * (g_sigma**2)
        v['density'] -= lr_sigma * g_sigma / (v['sq_grad_avg']**0.5 + 1e-8)
        # Update SH coefficients
        for i in range(len(v['sh_coeffs'])):
            g_sh = v.get(f'grad_sh_{i}', 0.0)
            v['sq_grad_avg_sh'] = 0.9 * v.get('sq_grad_avg_sh', 0.0) + 0.1 * (g_sh**2)
            v['sh_coeffs'][i] -= lr_sh * g_sh / (v['sq_grad_avg_sh']**0.5 + 1e-8)
    return voxel_data
```

**Edge Cases and Pitfalls**
*   **Boundary Conditions:** If a neighbor is missing (grid boundary or sparse voxel), the corresponding $\Delta^2$ term is skipped [S1].
*   **Ill-conditioning:** The optimization problem is high-dimensional, non-convex, and poorly conditioned [S1][S2, unofficial]. Second-order methods are impractical due to Hessian size [S1][S2, unofficial]. RM-SProp is used to mitigate this [S1][S2, unofficial].
*   **Weight Tuning:** TV weights must be tuned separately for SH coefficients and opacity values [S1][S2, unofficial].

## Subtopics

### [Sparse Gradient Optimization](1459-sparse-gradient-optimization.md)
Leverages the sparsity of gradients in early training stages to focus computation on active voxels, avoiding overhead of updating the entire grid. Distinguishes itself by exploiting gradient sparsity for speedups. Choose when training time is a bottleneck and early-stage sparsity is high.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Stochastic sampling of rays and voxels is used per step to reduce full-grid evaluation costs [S1][S2, unofficial].
*   **Memory Complexity:** Not given in the sources. Scales with the number of active voxels and coefficients [S1][S2, unofficial].
*   **Scaling:** Scales with the number of active voxels and rays. RM-SProp provides efficient convergence without Hessian storage [S1][S2, unofficial].
*   **Strengths:** Reduces visual artifacts (floaters/holes); handles ill-conditioning efficiently; works for bounded, forward-facing, and 360° scenes [S1][S2, unofficial].
*   **Limitations:** Requires tuning of $\lambda_{TV}$ per scene type and coefficient type; stochastic sampling may introduce noise if batch sizes are too small [S1][S2, unofficial].
*   **When to Use:** When visual quality is prioritized over raw PSNR metrics, and artifacts are present in unregularized training [S1][S2, unofficial].
*   **When Not to Use:** When computational resources are extremely limited and artifacts are acceptable, or when using methods that inherently enforce smoothness (e.g., neural networks with smooth activations) [S1][S2, unofficial].

## Background
Originated in the Plenoxels paper (Fridovich-Keil et al., CVPR 2022) [S1][S2, unofficial]. The method addresses the limitations of neural radiance fields by using explicit voxel grids, which require regularization to prevent overfitting and artifacts [S1][S2, unofficial]. The use of TV regularization and RM-SProp was introduced to handle the high-dimensional, non-convex optimization landscape of explicit radiance fields [S1][S2, unofficial].

## Sources
[S1] Plenoxels: Radiance Fields without Neural Networks, https://doi.org/10.1109/cvpr52688.2022.00542, fetched 2026-10-26
[S2] CVPR 2022 Open Access Repository, https://openaccess.thecvf.com/content/CVPR2022/html/Fridovich-Keil_Plenoxels_Radiance_Fields_Without_Neural_Networks_CVPR_2022_paper.html, fetched 2026-10-27 (unofficial)
[S3] adler-j/learned_gradient_tomography, https://github.com/adler-j/learned_gradient_tomography, fetched 2026-10-27 (unofficial)
