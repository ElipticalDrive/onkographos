# PERF with Cauchy Loss and Hierarchical Planes

Also called: Implementation details for PERF additions, PERF additions, PERF with difference planes and Cauchy loss

## Overview
This method extends the PERF algorithm by integrating difference planes and a per-voxel weighted Cauchy loss into its non-linear least-squares framework to mitigate shape-radiance ambiguity in view-dependent radiance fields [S1, unofficial]. It distinguishes itself from standard PERF by explicitly separating view-dependent appearance via hierarchical difference planes and employing a robust loss function to handle outliers and maintain sparsity in real-world captures [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera poses and intrinsics (calibrated via COLMAP [S1, unofficial]), input images, and an initial grid representation inherited from PERF [S1, unofficial].
*   **Outputs:** An optimized grid representation, difference planes (view-dependent residuals), and a weight buffer for the loss function [S1, unofficial].

**Data Structures:**
1.  **Grid Representation:** A 3D voxel grid inherited from the base PERF method [S1, unofficial].
2.  **Difference Planes:** A set of 2D planes corresponding to each hierarchical level, storing view-dependent color residuals [S1, unofficial].
3.  **Weight Buffer:** A buffer storing one float per voxel to represent the per-voxel weight for the Cauchy loss [S1, unofficial].

**Hierarchical Structure:**
The method uses four hierarchical levels with a highest resolution of $256^3$ [S1, unofficial]. The resolution of the added difference planes follows camera resolutions through hierarchical steps to approximately match the voxel resolution at any given level [S1, unofficial]. Values for each new hierarchical level are upsampled using linear interpolation from the previous level [S1, unofficial].

**Formulas:**
1.  **Difference Planes (Equation 4):** These planes capture residual view-dependent color information; the exact formulation is not provided in the sources [S1, unofficial].
2.  **Cauchy Loss with Per-Voxel Weight (Equation 7):** This loss incorporates per-voxel weights $w_i$; the exact mathematical formulation is not provided in the sources [S1, unofficial].
3.  **Visibility Term (Equation 8):** $L_s = \lambda_s (-4(T - 0.5)^2 + 1)$ with $\lambda_s = 0.1$ [S1, unofficial]. This quadratic term on total visibility $T$ mitigates smoke-like artifacts and keeps real scenes sparse [S1, unofficial].

**Parameters:**
*   **Hierarchical Levels:** 4 [S1, unofficial].
*   **Highest Level Resolution:** $256^3$ [S1, unofficial].
*   **Visibility Term Weight ($\lambda_s$):** 0.1 [S1, unofficial].
*   **Baseline Cauchy Loss Weight:** 0.0001 (used for fair comparison with baseline PERF) [S1, unofficial].

**Algorithm Steps:**
1.  Calibrate scenes using COLMAP [S1, unofficial].
2.  Initialize the grid representation and difference planes [S1, unofficial].
3.  Iterate through hierarchical levels:
    a.  For levels starting from the second level, run Algorithm 1 and Equation 6 from PERF once at the beginning [S1, unofficial].
    b.  Compute per-voxel weights and store them in a buffer [S1, unofficial].
    c.  Upsample difference planes from the previous level using linear interpolation [S1, unofficial].
4.  In each optimization iteration:
    a.  Evaluate the Cauchy loss (Equation 7) using the pre-computed per-voxel weights [S1, unofficial].
    b.  Evaluate the visibility term (Equation 8) [S1, unofficial].
    c.  Update the grid representation and difference planes using non-linear least-squares optimization [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_perf_hierarchical(levels=4, highest_res=256):
    grid = initialize_grid(highest_res)
    planes = [initialize_planes(level) for level in range(levels)]
    
    for level in range(1, levels):
        # Run Algorithm 1 and Equation 6 from PERF once at the beginning of each level (except first)
        # [G] Base PERF optimization step; exact implementation not provided in sources
        run_base_perf_step(grid)
        
        # Compute per-voxel weights and store in a buffer
        # [G] Weight computation step; exact formula not provided in sources
        weights = compute_per_voxel_weights(grid)
        weight_buffer = weights  # One float per voxel
        
        # Upsample values of each new hierarchical level using linear interpolation
        planes[level] = linear_interpolate_upsample(planes[level - 1])
        
        while not check_convergence():
            # Evaluate Cauchy loss (Equation 7) in each iteration with these weights
            loss_cauchy = evaluate_cauchy_loss(planes[level], weight_buffer)
            # Evaluate visibility quadratic term (Equation 8)
            loss_visibility = evaluate_visibility_quadratic(grid)
            # Update parameters using non-linear least-squares framework
            update_parameters_nonlinear_least_squares(grid, planes[level], loss_cauchy, loss_visibility)
```

**Edge Cases and Pitfalls:**
*   **Real Scenes:** Real scenes contain more camera poses than artificial scenes, resulting in an extra overhead of about 20-30% in reconstruction time [S1, unofficial].
*   **Baseline Comparison:** To ensure a fair comparison with baseline PERF, the Cauchy loss must be added with a constant weight $w = 0.0001$ to the baseline case [S1, unofficial].

## Subtopics

### S3PRecon
Introduces an iterative training scheme for grouping pixels and optimizing the reconstruction network via a superplane constraint, which yields better performance than using explicit 3D plane supervision which is costly to obtain [S2].

## Operating characteristics
*   **Time Complexity:** The method generally converges faster than baseline PERF for artificial scenes, resulting in shorter reconstruction times [S1, unofficial]. For real scenes, there is an additional overhead of 20-30% due to extra computations [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Reconstruction times on an Nvidia GTX 1080:
    *   Artificial scenes (w/ planes vs w/o planes): Lego: 154s vs 194s, Ficus: 107s vs 208s, Hotdog: 267s vs 355s, Drums: 121s vs 273s, Chair: 90s vs 229s [S1, unofficial].
    *   Real scenes (w/ planes vs w/o planes): Material: 243s vs 478s, Ignatius: 228s vs 172s, Family: 154s vs 131s [S1, unofficial].
    *   The source text notes that artificial scenes show higher performance due to faster convergence, while real scenes exhibit the stated 20-30% overhead, despite mixed timing results in the provided table [S1, unofficial].
*   **Strengths:** Mitigates shape-radiance ambiguity, separates view-dependent information effectively, and reduces smoke-like artifacts [S1, unofficial].
*   **Limitations:** Incurs additional overhead for real scenes and requires careful calibration via COLMAP [S1, unofficial].

## Background
This method was introduced in the paper "Addressing the Shape-Radiance Ambiguity in View-Dependent Radiance Fields" [S1, unofficial]. It builds upon the PERF (Plenoxels Optimization Framework) algorithm [S1, unofficial]. The work aims to improve the quality of view-dependent radiance field reconstruction by explicitly handling the ambiguity between shape and appearance [S1, unofficial].

## Sources
[S1] Addressing the Shape-Radiance Ambiguity in View-Dependent Radiance Fields, https://doi.org/10.48550/arxiv.2203.01553, fetched 2026-10-29 (unofficial)
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
