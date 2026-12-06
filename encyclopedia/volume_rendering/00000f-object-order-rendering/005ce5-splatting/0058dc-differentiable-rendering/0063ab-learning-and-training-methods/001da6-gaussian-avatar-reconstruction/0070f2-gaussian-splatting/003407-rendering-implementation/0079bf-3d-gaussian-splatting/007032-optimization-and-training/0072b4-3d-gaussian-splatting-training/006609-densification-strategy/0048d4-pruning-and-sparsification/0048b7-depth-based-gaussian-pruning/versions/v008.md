# Depth-Based Gaussian Pruning

Also called: Depth-adaptive pruning, Relative depth pruning

## Overview
Depth-Based Gaussian Pruning is a strategy that varies the pruning threshold based on the relative depth (z-axis value) of 3D Gaussians to preserve points at the far plane in forward-facing scenes [S1]. It addresses the sparsity of 3D Gaussians at the far end of the scene by applying a lower pruning threshold to distant points, ensuring they are not erroneously removed during the periodic densification and pruning cycles [S1].

## How it works
**Inputs:**
*   Set of 3D Gaussians $\mathcal{G}$, each with position $\mathbf{p}_k$, covariance $\mathbf{\Sigma}_k$, opacity $\alpha_k$, and view-dependent color [G].
*   Base pruning threshold $t_p$ [S1].
*   Depth-based multiplier parameter $w_p$ [S1].

**Outputs:**
*   Pruned set of 3D Gaussians $\mathcal{G}'$ [G].

**Data Structures:**
*   Each Gaussian $k$ stores its 3D position $\mathbf{p}_k = (x_k, y_k, z_k)$ [G].

**Steps:**
1.  **Calculate Relative Depth:** For each Gaussian $k$, determine its relative depth $d_k$ based on its z-axis value $z_k$ [S1]. In forward-facing scenes, $z_k$ represents the depth from the viewpoint [S1].
2.  **Compute Depth-Dependent Threshold:** Calculate the effective pruning threshold $t_k$ for each Gaussian using the base threshold $t_p$ and a multiplier $w_p$ determined by the relative depth [S1]. The multiplier scales the threshold such that the lowest threshold is applied to the farthest point [S1].
    *   Formula: $t_k = t_p \cdot w_p(d_k)$ [S1].
    *   $t_k$ is the effective threshold for Gaussian $k$ [S1].
    *   $t_p$ is the base pruning threshold [S1].
    *   $w_p(d_k)$ is the depth-dependent multiplier [S1].
3.  **Prune:** Evaluate each Gaussian against the standard opacity thresholding rule using the computed effective threshold $t_k$ [G]. Remove Gaussian $k$ if $\alpha_k < t_k$ [G].

**Parameters:**
*   $t_p$: Base 3D Gaussian pruning threshold.
    *   Value: $5 \times 10^{-3}$ for real defocus blur dataset [S1].
    *   Value: $1 \times 10^{-2}$ for real camera motion blur dataset [S1].
*   $w_p$: Pruning threshold multiplier based on depth.
    *   Value: $3$ [S1]. The source states $w_p$ is set to $3$ and is determined depending on the relative depth, with the lowest threshold applied to the farthest point [S1].

**Edge Cases and Pitfalls:**
*   **Scene Type:** This method relies on the assumption that the z-axis value represents relative depth from any viewpoint, which is valid primarily for forward-facing scenes [S1].
*   **Threshold Selection:** The choice of $t_p$ impacts the trade-off between preserving far-plane details and removing noise; higher $t_p$ values (e.g., $10^{-2}$) are used for motion blur datasets compared to defocus blur ($5 \times 10^{-3}$) [S1].

## Subtopics

### [Advance Floater Pruning](17398-advance-floater-pruning.md)
Advance Floater Pruning is an explicit and adaptive operator designed to identify and eliminate undesired floating artifacts (misplaced Gaussians) in 3D Gaussian Splatting (3DGS) representations, particularly in sparse-view synthesis settings.

## Operating characteristics
*   **Complexity:** The pruning step requires iterating over all Gaussians to check their depth and opacity, resulting in $O(N)$ complexity where $N$ is the number of Gaussians [G].
*   **Performance:** By preserving far-plane points, this method improves reconstruction quality in sparse-view or deblurring scenarios where distant geometry is often under-reconstructed [S1].
*   **Limitations:** It is specific to forward-facing scenes due to the reliance on z-axis depth [S1].

## Background
This method was introduced in the context of Deblurring 3D Gaussian Splatting to compensate for the sparsity of 3D Gaussians lying on the far end of the scene in forward-facing benchmarks like DeblurNeRF [S1]. It modifies the standard 3D Gaussian Splatting pruning mechanism by introducing depth-awareness [S1].

## Sources
[S1] Deblurring 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-73636-0_8, fetched 2026-10-26
