# Two-Stage Optimization Pipeline

Also called: Finalizing Neural Scene Reconstruction

## Overview
The Two-Stage Optimization Pipeline refers to two distinct post-processing pipelines in the literature: one for pose and geometry refinement [S1, unofficial], and another for inverse rendering and relighting [S2]. Both decouple geometric alignment from material and lighting optimization [S1, unofficial][S2].

## How it works
**Inputs:** Registered images, initial camera poses (with seed image pose fixed), and an initial 3D Gaussian point cloud [S1, unofficial]. For the relighting variant, initial material and lighting parameters are also provided [S2].
**Outputs:** Optimized camera poses, refined 3D Gaussian primitives, and optimized material and lighting parameters [S1, unofficial][S2].

**Data Structures:**
*   **3D Gaussian Primitive:** Position, covariance matrix (or scale/rotation), opacity, spherical harmonic coefficients, and an additional normal vector $\mathbf{n}$ [S2].
*   **Camera Pose:** 6-DoF transformation matrix [S1, unofficial].
*   **Visibility Map:** Per-Gaussian visibility $V(\omega_i)$ pre-computed over the hemispherical domain defined by normal $\mathbf{n}$ [S2].

**Steps:**
1.  **Stage 1: Pose Correction.** Optimize all camera poses using point-to-camera ray consistency loss (Eq. 8 in [S1, unofficial]) to correct accumulated errors, fixing only the seed image pose. Use poses from previous training epochs as initial values [S1, unofficial].
2.  **Stage 1: Geometry Refinement.** Optimize a vanilla 3D Gaussian point cloud augmented with normal vectors $\mathbf{n}$, applying normal gradient-based densification [S2].
3.  **Stage 2: Visibility Pre-computation.** Pre-compute per-Gaussian visibility $V(\omega_i)$ across the hemispherical domain determined by $\mathbf{n}$ using ray tracing [S2].
4.  **Stage 2: Material and Lighting Optimization.** Lock the geometry of all 3D Gaussians and optimize material and lighting parameters using the pre-computed visibility [S2]. Refine scene details using explicit 3D Gaussian primitives densification and pruning strategies from [28] to improve rendering quality beyond the coarse geometry of the scene regressor [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_stage_optimization(images, initial_poses, initial_gaussians):
    # Stage 1: Pose Correction [S1, unofficial]
    fixed_seed_idx = 0
    optimized_poses = initial_poses.copy()
    # [G] Standard gradient descent on 6-DoF pose parameters, excluding fixed_seed_idx, using point-to-camera ray consistency loss (Eq. 8)
    for _ in range(100):  # [G] Iteration count not specified in sources
        loss = compute_ray_consistency_loss(images, optimized_poses, fixed_seed_idx)
        for p in optimized_poses:
            if p.id != fixed_seed_idx:
                p -= lr * p.grad

    # Stage 1: Geometry Refinement [S2]
    gaussians = initial_gaussians
    for g in gaussians:
        g.normal = compute_normal_from_covariance(g.covariance)
    # [G] Differentiable rasterization optimization of positions, opacities, and normals
    for _ in range(100):  # [G] Iteration count not specified in sources
        loss = compute_rendering_loss(images, optimized_poses, gaussians)
        for g in gaussians:
            g -= lr * g.grad
    # [G] Normal gradient-based densification
    gaussians = densify_by_normal_gradients(gaussians)

    # Stage 2: Visibility Pre-computation [S2]
    for g in gaussians:
        # Pre-compute visibility V(omega_i) over the hemispherical domain defined by n using ray tracing
        g.visibility = trace_hemisphere_visibility(g.normal)

    # Stage 2: Material and Lighting Optimization [S2]
    # Lock geometry (positions, covariances, opacities, normals)
    locked_gaussians = freeze_gaussian_parameters(gaussians, ['pos', 'cov', 'opacity', 'normal'])
    # [G] Inverse rendering optimization of BRDF and lighting parameters using pre-computed visibility
    material_params, lighting_params = optimize_inverse_rendering(locked_gaussians, images, optimized_poses)

    # Stage 2: Scene Detail Refinement [S1, unofficial]
    # [G] Explicit 3D Gaussian primitives densification and pruning strategies from [28] to refine scene details
    gaussians = apply_densification_pruning(gaussians, strategy='from_ref_28')

    return optimized_poses, gaussians, material_params, lighting_params
```

**Parameters:**
*   **Seed Image Pose:** Fixed during Stage 1 [S1, unofficial].
*   **Densification/Pruning Strategy:** From [28] (Not given in the sources) [S1, unofficial].
*   **Visibility Domain:** Hemispherical domain determined by normal $\mathbf{n}$ [S2].

**Edge Cases:**
*   **Accumulated Pose Errors:** Addressed by Stage 1 pose optimization [S1, unofficial].
*   **Coarse Geometry:** Addressed by Stage 2 densification/pruning and material optimization [S1, unofficial].
*   **GPU Memory Limitations:** Initial scene regressor uses low-resolution images, necessitating Stage 2 refinement [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2].
*   **Memory Complexity:** Not given in the sources, though GPU memory limitations are cited as a constraint for using low-resolution images in the initial scene regressor [S1, unofficial].
*   **Performance:** Improves rendering quality beyond coarse geometry [S1, unofficial]. Enables realistic relighting [S2].
*   **Strengths:** Corrects accumulated pose errors and refines coarse geometry [S1, unofficial]. Enables realistic relighting [S2].
*   **Limitations:** Requires two stages, increasing complexity. Initial geometry may be coarse [S1, unofficial].
*   **When to Use:** When finalizing reconstruction after incremental registration or when relighting is required [S1, unofficial][S2].
*   **When Not to Use:** Not given in the sources [S1, unofficial][S2].

## Background
*   **Origin:** Proposed in [S1, unofficial] for finalizing neural scene reconstruction and in [S2] for point-based relighting.
*   **History:** Developed to address limitations of incremental registration and coarse geometry in scene regressors [S1, unofficial].
*   **Usage:** Used in 3DGS-based pose-free methods and point-based relighting pipelines [S1, unofficial][S2].

## Sources
[S1] ZeroGS: Training 3D Gaussian Splatting from Unposed Images, https://doi.org/10.48550/arxiv.2411.15779, fetched 2026-10-26 (unofficial)
[S2] Relightable 3D Gaussians: Realistic Point Cloud Relighting with BRDF Decomposition and Ray Tracing, https://doi.org/10.1007/978-3-031-72995-9_5, fetched 2026-10-26
