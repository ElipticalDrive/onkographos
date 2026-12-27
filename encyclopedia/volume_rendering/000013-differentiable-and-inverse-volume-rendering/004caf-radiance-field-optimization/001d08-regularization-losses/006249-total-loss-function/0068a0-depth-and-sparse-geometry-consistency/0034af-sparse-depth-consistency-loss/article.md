# Sparse Depth Consistency Loss

Also called: Overall Loss Function, Sparse Depth Loss

## Overview
Sparse Depth Consistency Loss enforces geometric plausibility in radiance field optimization by aligning rendered depth maps with sparse, noisy depth estimates derived from Structure-from-Motion (SfM) pipelines [S1]. It distinguishes itself from dense depth supervision methods by relying exclusively on sparse point-cloud-derived depth values, making it suitable for scenarios where dense ground-truth depth is unavailable [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   $z_m$: Depth map rendered from the main radiance field model [S1].
    *   $z_a$: Depth map rendered from an augmented radiance field model [S1].
    *   $\hat{z}$: Sparse depth map obtained from an SfM model [S1].
*   **Outputs:**
    *   Scalar loss value $L_{sd}$ [S1].

**Data Structures**
*   **Depth Maps:** $z_m, z_a, \hat{z}$ are 2D arrays of size $H \times W$ representing depth along the viewing ray [G].
*   **Sparse Depth Mask:** Pixels without corresponding SfM points are excluded from the computation [G].

**Steps**
1.  **Render Depth:** Render the depth map $z_m$ from the main model and $z_a$ from the augmented model for the current camera pose [S1].
2.  **Retrieve Sparse Depth:** For each pixel, retrieve the corresponding sparse depth value $\hat{z}$ from the SfM-derived depth map [S1].
3.  **Compute L2 Error:** Calculate the L2 norm between the rendered depths and the sparse depth for both models [S1].
4.  **Aggregate Loss:** Sum the L2 errors to form the total sparse depth consistency loss [S1].

**Formula**
The loss is defined as [S1]:
$$
L_{sd} = ||z_m - \hat{z}||_2 + ||z_a - \hat{z}||_2
$$
Where:
*   $||\cdot||_2$ denotes the L2 norm of the difference vector across valid pixels [G].
*   $z_m$ is the rendered depth from the main model [S1].
*   $z_a$ is the rendered depth from the augmented model [S1].
*   $\hat{z}$ is the sparse depth from the SfM model [S1].

**Parameters**
*   **Weight $\lambda_{sd}$:** The loss is scaled by a hyperparameter $\lambda_{sd}$ in the total objective [S1]. The total loss is $L = \lambda_m L_m + \lambda_a L_a + \lambda_{sd} L_{sd} + \lambda_{aug} L_{aug} + \lambda_{cfc} L_{cfc} + \lambda_{mc} L_{mc}$ [S1]. Typical values for $\lambda_{sd}$ are not given in the sources [S1].

**Edge Cases and Pitfalls**
*   **Sparse Coverage:** The loss is only computed for pixels where $\hat{z}$ exists [G].
*   **Floater Mitigation:** The augmented model $z_a$ is trained with lower-resolution tensors initially to learn smoother geometry and mitigate depth discontinuities and floaters caused by overfitting [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sparse_depth_consistency_loss(z_m, z_a, z_sparse, valid_mask):
    """
    Computes the Sparse Depth Consistency Loss.
    
    Args:
        z_m (array): Rendered depth from main model, shape (H, W).
        z_a (array): Rendered depth from augmented model, shape (H, W).
        z_sparse (array): Sparse depth from SfM, shape (H, W).
        valid_mask (array): Boolean array, shape (H, W), True where sparse depth is valid.
        
    Returns:
        float: Scalar loss value.
    """
    # Filter to valid pixels where sparse depth is defined
    z_m_valid = z_m[valid_mask]
    z_a_valid = z_a[valid_mask]
    z_sparse_valid = z_sparse[valid_mask]
    
    # Compute difference vectors
    diff_m = z_m_valid - z_sparse_valid
    diff_a = z_a_valid - z_sparse_valid
    
    # Compute L2 norms of the difference vectors
    # ||x||_2 = sqrt(sum(x_i^2))
    norm_m = (diff_m ** 2).sum() ** 0.5
    norm_a = (diff_a ** 2).sum() ** 0.5
    
    return norm_m + norm_a
```

## Subtopics

### [EndoGaussian Optimization](9760-endogaussian-optimization.md)
EndoGaussian Optimization is a training procedure for dynamic endoscopic scene reconstruction using 3D Gaussians, designed to handle non-rigid tissue deformation and tool occlusion in real-time. It distinguishes itself from standard Gaussian Splatting by incorporating binocular and monocular depth constraints alongside spatiotemporal Total Variation (TV) regularization, specifically tailored for endoscopic video sequences where absolute depth consistency is challenging but structural coherence is critical. The method employs a warmup phase for canonical Gaussians followed by joint optimization of the full deformable framework.

### [LiDAR4D Optimization Loss](18497-lidar4d-optimization-loss.md)
The LiDAR4D Optimization Loss is the total reconstruction loss function used to train the dynamic neural field in LiDAR4D for novel space-time view LiDAR synthesis. It solves the problem of accurately reconstructing dynamic 3D scenes from sparse, noisy LiDAR data by combining depth, intensity, ray-drop, flow, and refinement losses. It is distinguished from its parent [Sparse Depth Consistency Loss](7294-sparse-depth-consistency-loss.md) by its specific inclusion of a ray-drop refinement term and its focus on dynamic neural fields rather than static radiance fields, and from its sibling [EndoGaussian Optimization](9760-endogaussian-optimization.md) by its use of multi-planar representations and hash grids instead of Gaussian splatting.

## Operating characteristics
Not given in the sources.

## Background
The Sparse Depth Consistency Loss is introduced in the Simple-RF framework to regularize sparse input radiance fields and mitigate artifacts like floaters [S1]. It leverages SfM models to provide sparse geometric priors [S1]. The method is part of a composite loss that also includes photometric, regularization, and augmentation terms [S1].

## Sources
[S1] Simple-RF: Regularizing Sparse Input Radiance Fields with Simpler Solutions, https://arxiv.org/abs/2404.19015v5, fetched 2026-10-27
[S2] Improved Neural Radiance Fields Using Pseudo-depth and Fusion, https://core.ac.uk/download/577699041.pdf, fetched 2026-10-30 (unofficial)
[S3] VolRecon: Volume Rendering of Signed Ray Distance Functions for Generalizable Multi-View Reconstruction, https://doi.org/10.1109/cvpr52729.2023.01601, fetched 2026-10-26
[S4] 2DGH: 2D Gaussian-Hermite Splatting for High-Quality Rendering and Better Geometry Features, https://doi.org/10.1109/tvcg.2025.3622157, fetched 2026-10-27
