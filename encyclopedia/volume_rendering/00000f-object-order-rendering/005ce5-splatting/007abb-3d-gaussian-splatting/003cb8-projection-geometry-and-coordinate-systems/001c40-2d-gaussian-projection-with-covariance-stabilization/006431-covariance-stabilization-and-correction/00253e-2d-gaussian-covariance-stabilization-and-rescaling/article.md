# 2D Gaussian Covariance Stabilization and Rescaling

Also called: Conic Matrix and Rescale Factor, Covariance Rescaling, Gaussian Covariance Pre-filtering, Pixel-spanning Gaussian

## Overview
This method computes the screen-space conic matrix (inverse covariance) and a rescale factor for a 2D Gaussian, applying a low-pass filter to the covariance matrix to ensure a minimum pixel coverage [S1, S2, unofficial]. It modifies the screen-space 2D Gaussian sizes to ensure they span the width of a single pixel, thereby reducing aliasing artifacts during rasterization [S2, unofficial]. It differs from its sibling [2D Covariance Correction via Linear Regression](9912-2d-covariance-correction-via-linear-regression.md) by applying a fixed additive diagonal bias to the covariance matrix rather than learned coefficients [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2x2 symmetric positive semi-definite covariance matrix $\Sigma^{2D}$ representing the projected 2D Gaussian in screen space [S1, G, unofficial].
*   **Output:** A 4-component vector `conic_and_rescale` containing the elements of the inverse covariance matrix (conic matrix) and a scalar rescale factor [S1, unofficial]. Specifically, `[inv_cov[0,0], inv_cov[0,1], inv_cov[1,1], rescale]` [S1, unofficial]. Note that the conic matrix is symmetric, so `inv_cov[0,1]` equals `inv_cov[1,0]` [G].

**Data Structures:**
*   `gaussian_covariance`: A 2x2 matrix [G].
*   `conic_and_rescale`: A 4-element vector (or array) [G].

**Parameters:**
*   `s` (or `0.3`): The low-pass filter strength added to the diagonal elements. The default value is 0.3 [S1, S2, unofficial]. This value is set during training to ensure the 2D Gaussian's size spans the width of a single pixel [S2, unofficial].

**Steps:**
1.  Compute the determinant of the input covariance matrix:
    $$ \text{det\_cov\_prefilter} = \det(\Sigma^{2D}) $$ [S1, S2, unofficial]
2.  Apply the low-pass filter by adding the scalar `s` to the diagonal elements of the covariance matrix:
    $$ \Sigma^{2D}_{\text{filtered}} = \Sigma^{2D} + s \cdot \mathbf{I} $$ [S2, unofficial]
    Where $\mathbf{I}$ is the 2x2 identity matrix [S2, unofficial]. Specifically:
    $$ \Sigma^{2D}_{\text{filtered}}[0,0] = \Sigma^{2D}[0,0] + s $$
    $$ \Sigma^{2D}_{\text{filtered}}[1,1] = \Sigma^{2D}[1,1] + s $$ [S1, unofficial]
3.  Compute the determinant of the filtered covariance matrix:
    $$ \text{det\_cov} = \det(\Sigma^{2D}_{\text{filtered}}) $$ [S1, S2, unofficial]
4.  Compute the rescale factor. This factor adjusts the opacity/weight of the Gaussian to account for the volume change caused by the low-pass filtering:
    $$ \text{rescale} = \sqrt{\max(0.0, \frac{\text{det\_cov\_prefilter}}{\text{det\_cov}})} $$ [S1, S2, unofficial]
5.  Compute the inverse covariance (conic) matrix analytically for the 2x2 filtered matrix [S1, unofficial]. For a 2x2 matrix $A = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$, the inverse is $\frac{1}{\det(A)} \begin{pmatrix} d & -b \\ -c & a \end{pmatrix}$ [G]. Since the covariance is symmetric ($b=c$):
    $$ \text{inv\_cov} = \frac{1}{\text{det\_cov}} \begin{pmatrix} \Sigma^{2D}_{\text{filtered}}[1,1] & -\Sigma^{2D}_{\text{filtered}}[0,1] \\ -\Sigma^{2D}_{\text{filtered}}[1,0] & \Sigma^{2D}_{\text{filtered}}[0,0] \end{pmatrix} $$ [S1, G, unofficial]
6.  Return the result as a 4-element vector: `[inv_cov[0,0], inv_cov[0,1], inv_cov[1,1], rescale]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_conic_and_rescale(cov_2d, s=0.3):
    """
    Computes the conic matrix and rescale factor for a 2D Gaussian.
    
    Args:
        cov_2d: 2x2 numpy array or tensor representing the 2D covariance matrix.
        s: Scalar value added to diagonal elements for low-pass filtering (default 0.3).
        
    Returns:
        conic_and_rescale: 4-element vector [inv_cov_00, inv_cov_01, inv_cov_11, rescale].
    """
    # Step 1: Compute pre-filter determinant
    det_cov_prefilter = cov_2d[0, 0] * cov_2d[1, 1] - cov_2d[0, 1] * cov_2d[1, 0]
    
    # Step 2: Apply low-pass filter (add s to diagonal)
    # Note: cov_2d is assumed symmetric, so cov_2d[0,1] == cov_2d[1,0]
    cov_filtered_00 = cov_2d[0, 0] + s
    cov_filtered_11 = cov_2d[1, 1] + s
    cov_filtered_01 = cov_2d[0, 1] # Off-diagonal remains unchanged
    
    # Step 3: Compute post-filter determinant
    det_cov = cov_filtered_00 * cov_filtered_11 - cov_filtered_01 * cov_filtered_01
    
    # Step 4: Compute rescale factor
    # Use max(0.0, ...) to handle potential numerical issues where det_cov might be slightly negative or zero
    ratio = det_cov_prefilter / det_cov
    rescale = (max(0.0, ratio)) ** 0.5
    
    # Step 5: Compute inverse covariance (conic) matrix analytically
    # inv_cov = (1/det_cov) * [[cov_filtered_11, -cov_filtered_01], [-cov_filtered_01, cov_filtered_00]]
    inv_cov_00 = cov_filtered_11 / det_cov
    inv_cov_01 = -cov_filtered_01 / det_cov
    inv_cov_11 = cov_filtered_00 / det_cov
    
    # Step 6: Return conic_and_rescale as vec4
    return [inv_cov_00, inv_cov_01, inv_cov_11, rescale]
```

**Edge Cases and Pitfalls:**
*   **Singularity:** If the filtered determinant `det_cov` is zero or negative (due to numerical precision issues with very small covariances), the division in the rescale factor and conic matrix computation will fail or produce NaNs. The use of `max(0.0, ratio)` and the inherent positivity of `det_cov` after adding `s > 0` to the diagonal of a PSD matrix mitigates this, but explicit clamping or epsilon addition might be required in practice [G].
*   **Precision:** The rescale factor compensates for the change in the integral of the Gaussian. If the rescale factor is not applied, the rendered opacity will be incorrect because the low-pass filtering spreads the Gaussian's mass over a larger area [G].

## Subtopics

### [Conical Frustum to Gaussian](12183-conical-frustum-to-gaussian.md)
Approximates a conical frustum as a 3D Gaussian distribution to enable differentiable volume rendering with integrated positional encoding. It lifts a 1D Gaussian defined along the ray axis and a radial variance into 3D space, aligning the covariance with the ray direction. It differs from the parent method by operating in 3D ray space to produce the full covariance tensor required for 3D Gaussian Splatting, whereas the parent operates on 2D screen-space covariances. Choose it when rendering conical frustums with positional encoding. See [Conical Frustum to Gaussian](12183-conical-frustum-to-gaussian.md).

### [Gaussian Preprocessing](18539-gaussian-preprocessing.md)
A CUDA kernel that preprocesses 3D Gaussian parameters into voxel-space coordinates, conic matrices, and bounding radii for efficient tile-based rasterization. It transforms world-space attributes into voxel-space data structures required by the splatting pass, differing from sibling methods by operating directly on voxel-space transformations and conic matrix inversion rather than frustum approximation. Choose it for tile-based rasterization pipelines. See [Gaussian Preprocessing](18539-gaussian-preprocessing.md).

### [Surface Jacobian Covariance Stabilization](21481-surface-jacobian-covariance-stabilization.md)
Computes a floor for the layer-0 Gaussian covariance matrix based on the image-space Jacobian of the target surface, ensuring Gaussians are not smaller than the surface detail implied by the depth map. It builds on the parent method by incorporating explicit surface geometry constraints into the covariance rescaling process. Choose it when surface geometry constraints are needed. See [Surface Jacobian Covariance Stabilization](21481-surface-jacobian-covariance-stabilization.md).

### BOGausS Precision Matrix Derivation
A method to define the minimal size of 3D Gaussians based on reconstruction confidence to prevent the 'needle' effect (thin Gaussians appearing when zooming in), using Variational Bayesian estimation principles [S3]. It calculates the inverse precision matrix for localization as $\Sigma_i^{(XYZ)^{-1}} = \sum_c \left( z_i^{(c)^2} \sigma^{(w)^2} W_c^T \begin{pmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 0 \end{pmatrix} W_c \right)^{-1}$, where $W_c$ is the world transformation matrix for camera $c$, and $z_i^{(c)}$ is the distance of the Gaussian along the z-axis of camera $c$ [S3]. The precision matrix for size is identical: $\Sigma_i^{(\sigma)} = \Sigma_i^{(XYZ)}$ [S3]. A scaling factor $\alpha$ is set to 2 to accommodate modeling approximations and occlusions [S3].

### Global Blurriness/Sharpness Modulation via MLP Offsets
Manipulates overall scene blurriness or sharpness by applying global transformations to per-Gaussian offsets $\delta r_j$ and $\delta s_j$ predicted by a compact MLP [S4]. $\delta r_j$ controls local rotation adjustments alongside scale, and $\delta s_j$ controls local scale adjustments alongside rotation [S4].

### Anisotropy Hard Clamping
A post-optimization constraint that clamps the ratio between the largest and smallest scale of each Gaussian to a maximum allowed value, ensuring isotropy limits [S5, unofficial]. It checks if `aniso_lambda > 0`, calculates `max_ratio = 1.0 + (20.0 - 1.0) * (1.0 - aniso_lambda)`, computes the current scale ratio `ratio = s_max / s_min`, identifies splats needing fix, computes median scale `mid`, computes allowed bounds `allowed_max = mid * sqrt(max_ratio)` and `allowed_min = mid / sqrt(max_ratio)`, and clamps the scales to these bounds before converting back to log space [S5, unofficial]. `aniso_lambda` is a slider where 0 allows ratio 20 and 1 forces ratio 1 (isotropic) [S5, unofficial].

### EWA Filtering
An EWA (Elliptical Weighted Average) filter used in 3D-GS for training stability to prevent projected Gaussians from becoming too small to cover an entire pixel [S6]. The EWA filter reduces spectral entropy and increases condition number during zooming in, causing view inconsistencies and pronounced needle-like artifacts [S6].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per Gaussian, as it involves a fixed number of arithmetic operations (determinant, addition, square root, matrix inversion for 2x2) [G].
*   **Memory Complexity:** $O(1)$ per Gaussian, storing the 2x2 covariance and the resulting 4-element vector [G].
*   **Strengths:** Ensures a 2D Gaussian's size spans the width of a single pixel to reduce aliasing [S2, unofficial].
*   **Limitations:** The fixed value of `s=0.3` may not be optimal for all resolutions or scenes [S2, unofficial]. It does not account for anisotropy beyond the diagonal bias [G].
*   **When to use:** When rendering 2D Gaussians for anti-aliasing in Gaussian Splatting, particularly when training with a default setting [S2, unofficial].
*   **When not to use:** When precise control over the minimum Gaussian size based on scene geometry or camera parameters is required (see [Surface Jacobian Covariance Stabilization](21481-surface-jacobian-covariance-stabilization.md) or [BOGausS Precision Matrix Derivation](12183-conical-frustum-to-gaussian.md)) [S3].

## Background
The method originates from the core Gaussian Splatting framework, where 3D Gaussians are projected to 2D and rasterized [G]. The low-pass filtering (adding `s` to the diagonal) is a standard technique in EWA (Elliptical Weighted Average) splatting to handle the Nyquist limit and prevent aliasing when Gaussians are smaller than a pixel [S2, unofficial][S3]. The rescale factor ensures that the integral of the Gaussian (and thus its opacity contribution) is preserved despite the modification of the covariance matrix [S1, S2, unofficial]. The specific implementation with `s=0.3` is adopted in open-source libraries like `gsplat` [S2, unofficial] and Taichi-based implementations [S1, unofficial].

## Sources
[S1] wanmeihuali/taichi_3d_gaussian_splatting, https://github.com/wanmeihuali/taichi_3d_gaussian_splatting, fetched 2026-10-27 (unofficial)
[S2] gsplat: An Open-Source Library for Gaussian Splatting, https://doi.org/10.48550/arXiv.2409.06765, fetched 2026-10-29 (unofficial)
[S3] BOGausS: Better Optimized Gaussian Splatting, https://doi.org/10.23919/eusipco63237.2025.11226626, fetched 2026-10-26
[S4] Deblurring 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-73636-0_8, fetched 2026-10-26
[S5] SpaceCollectors/dust3r-3dgs, https://github.com/SpaceCollectors/dust3r-3dgs, fetched 2026-10-27 (unofficial)
[S6] Spectral-GS: Taming 3D Gaussian Splatting with Spectral Entropy, https://doi.org/10.1145/3757377.3763907, fetched 2026-10-29
