# 2D-GES Anti-Aliasing via Object Space Filtering

Also called: Back-projected EWA filter, Object space scaling adjustment

## Overview
This method provides a training-free, test-time anti-aliasing technique for 2D Gaussian Splatting (2D-GES) by avoiding screen-space filters [S1]. It back-projects the screen-space Elliptical Weighted Average (EWA) filter into object space, implementing the anti-aliasing effect as a scaling adjustment of the 2D Gaussians [S1]. Screen-space filters are unsuitable for per-splat rendering in 2D-GES due to the use of planar depth and accurate perspective projection [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Original 2D Gaussian parameters: covariance $\Sigma_i$, scaling parameters, opacity $\sigma_i$, the affine approximation of the object-to-screen transformation $J_i$, and the EWA filter size $r$ [S1].
*   **Output:** Adjusted scaling parameters and opacity values ready for rendering, which eliminate aliasing artifacts [S1].

**Data Structures:**
*   **Covariance Matrix ($\Sigma_i$):** A $2 \times 2$ symmetric positive-definite matrix representing the Gaussian spread in object space [S1].
*   **Scaling Matrix ($\mathbf{S}_i$):** A diagonal matrix $\text{diag}(s_{i,1}, s_{i,2})$ used to approximate the filtered covariance [S1].
*   **Transformation Matrix ($J_i$):** The $2 \times 2$ affine approximation of the object-to-screen transformation [S1].
*   **Filter Size ($r$):** A scalar representing the EWA filter radius [S1].

**Parameters:**
*   **$r$:** EWA filter size [S1]. Typical value is not explicitly given in the sources, but it is a standard parameter in EWA splatting [G].
*   **$\Sigma_i$:** Set to Identity matrix $I$ for the unit 2D Gaussian in object space [S1].

**Numbered Steps:**

1.  **Compute Screen-Space Filtered Covariance:** Calculate the effective covariance of the Gaussian in screen space [S1]. The filtered Gaussian in screen space is defined as:
    $$ \rho_i(\hat{\mathbf{x}}) = \frac{1}{|J_i^{-1}|} G_{J_i \Sigma_i J_i^T + rI}(\hat{\mathbf{x}} - \hat{\mathbf{p}}) $$
    where $\hat{\mathbf{x}}$ is the pixel position in screen space, $\hat{\mathbf{p}}$ is the rasterized position of the Gaussian center in screen space, $J_i$ is the affine approximation of the object-to-screen transformation, $r$ is the EWA filter size, $I$ is the $2 \times 2$ identity matrix, and $|J_i^{-1}|$ is the determinant of the inverse transformation matrix [S1].

2.  **Back-Project to Object Space:** Transform the screen-space filter back into the local Gaussian object space [S1]. The filtered Gaussian in object space $\rho'_i(\mathbf{x})$ is given by:
    $$ \rho'_i(\mathbf{x}) = G_{\Sigma_i + r J_i^{-1} J_i^{-T}}(\mathbf{x} - \mathbf{p}) $$
    where $\mathbf{x}$ is the position in object space, $\mathbf{p}$ is the Gaussian center in object space, and $J_i^{-T}$ denotes $(J_i^{-1})^T$ [S1].

3.  **Approximate with Scaling Matrix:** Since the method uses a unit 2D Gaussian in object space, set $\Sigma_i = I$ [S1]. The covariance matrix of the filtered Gaussian becomes $I + r J_i^{-1} J_i^{-T}$ [S1]. To simplify computation, approximate this covariance matrix using a diagonal scaling transformation $\mathbf{S}_i = \text{diag}(s_{i,1}, s_{i,2})$ such that $\mathbf{S}_i \mathbf{S}_i^T \approx I + r J_i^{-1} J_i^{-T}$ [S1].

4.  **Adjust Rendering Parameters:** Multiply the original scaling of the 2D Gaussians by $\mathbf{S}_i$ and multiply the original opacity $\sigma_i$ by $1/(s_{i,1}s_{i,2})$ before rendering to eliminate aliasing artifacts [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_object_space_filtering(original_scale, gaussian_opacity, J_inv, r):
    # Step 1 & 2: Compute back-projected covariance in object space: I + r * (J_inv @ J_inv.T)
    # Since Sigma_i = I, we start with identity
    j_inv_t = [[J_inv[0][0], J_inv[1][0]], [J_inv[0][1], J_inv[1][1]]]
    j_inv_sq = [[0.0, 0.0], [0.0, 0.0]]
    for i in range(2):
        for k in range(2):
            for j in range(2):
                j_inv_sq[i][j] += J_inv[i][k] * j_inv_t[k][j]
    
    cov_00 = 1.0 + r * j_inv_sq[0][0]
    cov_11 = 1.0 + r * j_inv_sq[1][1]
    
    # Step 3: Approximate with diagonal scaling S_i = diag(s1, s2)
    # We take the square root of the diagonal elements as the scale factors
    s1 = max(cov_00, 1e-6) ** 0.5
    s2 = max(cov_11, 1e-6) ** 0.5
    
    # Step 4: Adjust scaling and opacity
    # Multiply original scaling by S_i
    new_scale = [original_scale[0] * s1, original_scale[1] * s2]
    
    # Adjust opacity
    new_opacity = gaussian_opacity / (s1 * s2)
    
    return new_scale, new_opacity
```

**Edge Cases and Pitfalls:**
*   **Precision:** Ensure $s_{i,1}$ and $s_{i,2}$ are positive [G]. If the back-projected covariance diagonal elements are negative due to numerical error, clamp them to a small positive value [G].
*   **Boundaries:** The method assumes the affine approximation $J_i$ is valid [G]. For highly non-linear projections, this approximation may introduce artifacts [G].
*   **Degenerate Input:** If $J_i$ is singular (e.g., Gaussian is viewed edge-on or at infinity), $J_i^{-1}$ is undefined [G]. Check for singularity before inversion [G].

## Subtopics

### Alias-free 4D Gaussian Splatting
Extends anti-aliasing to 4D (3D space + time) by modifying the 4D Gaussian representation [G]. Choose when temporal consistency and 4D scenes are required [G]. [Link](9872-alias-free-4d-gaussian-splatting.md)

### Adaptive-Scale Color Offset
Adjusts color based on scale to reduce aliasing [G]. Choose when color bleeding is a primary concern [G]. [Link](13019-adaptive-scale-color-offset.md)

## Operating characteristics
*   **Time Complexity:** $O(1)$ per Gaussian, as it involves matrix multiplication and square root operations [G].
*   **Memory Complexity:** $O(1)$ additional memory per Gaussian for storing the scaling factors [G].
*   **Measured Performance:** The method is described as concise and efficient for shader implementation [S1]. It does not increase the number of primitives [S1]. Table 6 in [S1] shows that 2D-GES uses 0.18M surfels + 2.21M Gaussians for the Garden scene, comparable to other methods [S1].
*   **Strengths:** Training-free, test-time plugin, efficient shader implementation, no need for screen-space filtering [S1].
*   **Limitations:** Relies on the affine approximation $J_i$, which may be inaccurate for extreme perspectives [G]. Approximates the covariance with a diagonal scaling matrix, potentially losing rotational information [G].
*   **When to use:** When rendering 2D Gaussian Splatting scenes with high-frequency details and aliasing artifacts are visible, and a lightweight, training-free solution is preferred [G].
*   **When not to use:** When high accuracy in rotational covariance is required, or when the scene contains extreme perspective distortions that violate the affine approximation [G].

## Background
The method originates from the paper "When Gaussian Meets Surfel: Ultra-fast High-fidelity Radiance Field Rendering" [S1]. It builds on the concept of back-projecting screen-space filters into object space, a technique previously used in [Ren et al. 2002b] for EWA splatting [S1]. The specific application to 2D-GES addresses the limitations of screen-space filters in per-splat rendering with planar depth and accurate perspective projection [S1].

## Sources
[S1] When Gaussian Meets Surfel: Ultra-fast High-fidelity Radiance Field Rendering, https://doi.org/10.1145/3730925, fetched 2026-10-26
