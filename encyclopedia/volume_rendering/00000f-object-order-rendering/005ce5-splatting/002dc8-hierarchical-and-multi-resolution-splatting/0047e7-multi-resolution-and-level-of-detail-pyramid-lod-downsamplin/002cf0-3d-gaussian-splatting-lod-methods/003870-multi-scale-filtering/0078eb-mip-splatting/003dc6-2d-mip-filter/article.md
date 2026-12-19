# 2D Mip Filter

Also called: Mip-Splatting 2D filter, View-dependent 2D Gaussian filter

## Overview
The 2D Mip Filter is an anti-aliasing technique for 3D Gaussian Splatting that mitigates visual artifacts when rendering Gaussians from distances or focal lengths different from those used during training [S1, unofficial]. It extends the standard 2D Gaussian filter by introducing a view-dependent opacity compensation factor, ensuring that Gaussians do not become excessively blurry or aliased as they move further away or as the camera zooms [S1, unofficial]. Unlike the basic 2D filter which dilates every Gaussian by a fixed variance, the 2D Mip Filter dynamically scales opacity based on the ratio of the original projected covariance determinant to the dilated covariance determinant [S1, unofficial].

## How it works
The method modifies the standard 2D Gaussian splatting projection to account for resolution and focal length changes [S1, unofficial]. It operates by adjusting the covariance matrix and the opacity of each Gaussian during the rendering pass [S1, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   $\Sigma_{2D}$: The projected 2D covariance matrix of a Gaussian in screen space.
    *   $o$: The original opacity of the Gaussian.
    *   $\kappa_{3D}$: The variance parameter for the 2D dilation kernel.
*   **Outputs**:
    *   $\hat{\Sigma}_{2D}$: The dilated covariance matrix used for rasterization.
    *   $\hat{o}$: The compensated opacity used for blending.

### Data Structures
The Gaussian attributes required are:
*   $\Sigma_{2D}$: A $2 \times 2$ symmetric matrix (stored as 4 floats or 3 floats due to symmetry).
*   $o$: A scalar float in $[0, 1]$.
*   $\kappa_{3D}$: A scalar float parameter.

### Parameters
*   $\kappa_{3D}$: The variance added to the diagonal of the covariance matrix.
    *   Default value: $0.1$ when combined with the 3D smoothing filter [S1, unofficial].
    *   Original 3DGS default: $0.3$ [S1, unofficial].
    *   Note: The 2D Mip Filter is typically used in conjunction with the 3D smoothing filter, necessitating the smaller $\kappa_{3D}$ value to prevent over-blurring [S1, unofficial].

### Steps
1.  **Compute Dilated Covariance**: Add the variance $\kappa_{3D}$ to the identity matrix and add it to the projected covariance $\Sigma_{2D}$ [S1, unofficial].
    $$ \hat{\Sigma}_{2D} = \Sigma_{2D} + \kappa_{3D} \mathbf{I} $$
    where $\mathbf{I}$ is the $2 \times 2$ identity matrix [S1, unofficial].

2.  **Compute Compensation Factor**: Calculate the ratio of the determinants of the original and dilated covariance matrices [S1, unofficial].
    $$ \text{factor} = \sqrt{\frac{|\Sigma_{2D}|}{|\hat{\Sigma}_{2D}|}} $$
    where $|\cdot|$ denotes the determinant [S1, unofficial].

3.  **Compute Compensated Opacity**: Multiply the original opacity $o$ by the compensation factor [S1, unofficial].
    $$ \hat{o} = \text{factor} \cdot o = \sqrt{\frac{|\Sigma_{2D}|}{|\hat{\Sigma}_{2D}|}} o $$
    [S1, unofficial]

4.  **Bounding Box Update**: Use the smaller compensated opacity $\hat{o}$ when computing opacity-aware bounding boxes for culling [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_2d_mip_filter(sigma_2d, opacity, kappa_3d):
    """
    Computes the dilated covariance and compensated opacity for 2D Mip Filtering.
    
    Args:
        sigma_2d: 2x2 list of lists representing the projected 2D covariance matrix.
        opacity: Float, the original opacity of the Gaussian.
        kappa_3d: Float, the variance parameter for dilation (default 0.1).
        
    Returns:
        hat_sigma_2d: 2x2 list of lists, the dilated covariance matrix.
        hat_opacity: Float, the compensated opacity.
    """
    # Step 1: Compute dilated covariance
    # sigma_2d is 2x2, I is 2x2 identity
    hat_sigma_2d = [[0.0, 0.0], [0.0, 0.0]]
    
    # Matrix addition: Sigma_2D + kappa_3D * I
    for i in range(2):
        for j in range(2):
            term = kappa_3d if i == j else 0.0
            hat_sigma_2d[i][j] = sigma_2d[i][j] + term

    # Step 2: Compute determinants
    det_sigma = sigma_2d[0][0] * sigma_2d[1][1] - sigma_2d[0][1] * sigma_2d[1][0]
    det_hat_sigma = hat_sigma_2d[0][0] * hat_sigma_2d[1][1] - hat_sigma_2d[0][1] * hat_sigma_2d[1][0]

    # Step 3: Compute compensation factor
    # factor = sqrt(|Sigma_2D| / |hat_Sigma_2D|)
    ratio = det_sigma / det_hat_sigma
    factor = math.sqrt(ratio)

    # Step 4: Compute compensated opacity
    hat_opacity = factor * opacity

    return hat_sigma_2d, hat_opacity
```

### Gradient Stabilization
The analytical derivatives of the opacity compensation factor (Eq. 11 in [S1, unofficial]) with respect to $\Sigma_{2D}$ are numerically unstable and can cause gradients to explode during training [S1, unofficial].
*   **Original Implementation**: Clips extreme values [S1, unofficial].
*   **Re-implementations**: Use non-analytical gradients [S1, unofficial].
*   **Recommended Approach**: Detach the compensation factor from the gradient computation for $\Sigma_{2D}$ [S1, unofficial]. This ensures stable gradients while maintaining the analytical form for other parameters [S1, unofficial]. A stable implementation for the full analytical derivative can be optionally enabled if required [S1, unofficial].

## Subtopics

### 2D Mip Filter Gradient Stabilization
A technique to prevent exploding gradients in the 2D Mip filter by detaching the compensation factor from the gradient computation for the 2D covariance matrix $\Sigma_{2D}$ [S1, unofficial]. Unlike the original implementation which clips extreme values or re-implementations which use non-analytical gradients, this method detaches the factor to ensure stable gradients while maintaining the analytical form [S1, unofficial].

### Mip-GES
An extension of GES (Gaussian and Surfel) that achieves antialiasing in rendering [S2]. It combines the filtering algorithm for Gaussian splatting with standard multi-sampling anti-aliasing (MSAA) for surfel rasterization [S2]. Specifically, it uses 4x MSAA in surfel rendering and a screen-space fixed-size EWA filter for 3D Gaussian rasterization [S2]. To reduce dilation or high-frequency artifacts at varying scales, it applies the world space filter and approximated screen space box filter from MipSplat to 3D Gaussians [S2].

### Spatial Anisotropic Mipmap Filtering
A fixed four-level anisotropic mipmap filter driven by learned neural-view scalars baked into surfels, used to spatially filter the current frame for the denoised path [S3, unofficial]. The neural-view tensor $\mathbf{V}$ is a 4-channel tensor per surfel/Gaussian, adding 10 floats per Gaussian [S3, unofficial]. $V_0, V_1, V_2$ are absolute dot products of three learnable per-surfel view vectors with the camera basis (up, right, forward), with $V_0, V_1$ normalized by per-pixel depth and $V_2$ controlling film-space x-y correlation [S3, unofficial]. $V_3$ is a learned scalar controlling blur strength [S3, unofficial]. The filter execution involves: 1) Applying a fixed $3 \times 3$ Gaussian blur to the neural-view tensor to get smoothed scalars; 2) Building a $2 \times 2$ covariance matrix from smoothed scalars; 3) Performing eigen-decomposition to parameterize the filter; 4) Probing a 4-level mipmap pyramid of the current frame's YCoCg color along the covariance's major axis [S3, unofficial]. The per-pixel filtering cost is bounded by 32 texel reads [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: When combined with the 3D smoothing filter, the method maintains training efficiency comparable to the baseline, with reported training times of 4m31s versus 19m56s for the original implementation [S1, unofficial]. In quantitative comparisons on the Mip-NeRF360 dataset, the full anti-aliasing approach (including 2D Mip Filter) maintains high PSNR at different resolutions (e.g., 28.39 at 0.5x resolution) [S1, unofficial].
*   **Strengths**: Effectively reduces aliasing artifacts when rendering at resolutions different from training resolution [S1, unofficial]. Prevents excessive blurring at large distances by compensating opacity [S1, unofficial].
*   **Limitations**: Requires careful handling of gradient stability during training [S1, unofficial]. The choice of $\kappa_{3D}$ is critical; using the default 3DGS value (0.3) with the 2D Mip Filter may lead to over-blurring [S1, unofficial].

## Background
The 2D Mip Filter was introduced by Yu et al. as part of the Mip-Splatting method [S1, unofficial]. It extends the 2D Gaussian filter originally used in 3D Gaussian Splatting (3DGS) by Kerbl et al. [S1, unofficial]. The original 3DGS 2D filter dilates every Gaussian by a fixed variance $\kappa_{3D}$ (0.3 by default) to prevent aliasing caused by projected 2D Gaussians falling between pixels [S1, unofficial]. However, this dilation causes aliasing issues during inference when the camera moves further away, as the Gaussian becomes smaller and the dilated covariance is dominated by the dilation kernel, leading to increasingly blurry renderings [S1, unofficial]. Yu et al. addressed this by introducing the view-dependent opacity compensation factor [S1, unofficial]. The method is part of the broader Mip-Splatting framework, which also includes a 3D smoothing filter [S1, unofficial].

## Sources
[S1] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26 (unofficial)
[S2] When Gaussian Meets Surfel: Ultra-fast High-fidelity Radiance Field Rendering, https://doi.org/10.1145/3730925, fetched 2026-10-26
[S3] Ultra-fast Neural Inference for Stochastic Gaussian Splatting Denoising, https://arxiv.org/abs/2609.25604, fetched 2026-10-29 (unofficial)
