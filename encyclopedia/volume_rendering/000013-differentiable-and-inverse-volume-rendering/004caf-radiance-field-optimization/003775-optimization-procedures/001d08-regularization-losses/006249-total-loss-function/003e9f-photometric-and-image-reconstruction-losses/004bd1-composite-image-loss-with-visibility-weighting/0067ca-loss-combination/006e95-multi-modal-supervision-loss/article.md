# Multi-Modal Supervision Loss

Also called: Multi-Modal Supervision Losses

## Overview
Multi-Modal Supervision Loss is a composite objective function used to jointly optimize volumetric scene representations (such as sparse voxel grids or octrees) and auxiliary models end-to-end [S1]. It combines photometric, geometric, and sky prior constraints into a single scalar loss [S1]. Unlike standard photometric losses, it explicitly incorporates sparse LiDAR depth, pseudo-ground-truth surface normals, and sky transmittance to enforce geometric alignment and eliminate floating artifacts [S1]. It builds on [Loss Combination](19944-loss-combination.md) by extending the scalar combination to include non-photometric modalities [S1].

## How it works
The method computes a weighted sum of four distinct loss terms: color reconstruction, sparse depth supervision, surface normal consistency, and sky transmittance [S1].

**Inputs:**
*   Rendered color image $C$ and ground-truth observed image $C_{\text{gt}}$ [S1].
*   Rendered depth map $D$ and sparse LiDAR depth map $D_{\text{LiDAR}}$ [S1].
*   Rendered voxel normals $N_{\text{rendered}}$ and pseudo-ground-truth normals $N_{\text{pseudo}}$ [S1].
*   Sky mask $M_{\text{sky}}$ identifying sky pixels (derived from zero-depth values) [S1].
*   Global ray transmittance $T$ for sky regions [S1].

**Data Structures:**
*   $C, C_{\text{gt}}$: 2D arrays of shape $(H, W, 3)$ representing RGB colors [S1].
*   $D, D_{\text{LiDAR}}$: 2D arrays of shape $(H, W)$ representing depth values [S1].
*   $N_{\text{rendered}}, N_{\text{pseudo}}$: 2D arrays of shape $(H, W, 3)$ representing normalized surface normal vectors [S1].
*   $M_{\text{sky}}$: 2D boolean array or mask of shape $(H, W)$ where `True` indicates sky pixels [S1].

**Parameters:**
*   $\lambda_{\text{color}}$: Weight for color loss. Not given in the sources.
*   $\lambda_{\text{depth}}$: Weight for depth loss. Not given in the sources.
*   $\lambda_{\text{normal}}$: Weight for normal loss. Not given in the sources.
*   $\lambda_{\text{sky}}$: Weight for sky loss. Not given in the sources.
*   $\lambda_{\text{MSE}}$: Weight for MSE component within color loss. Not given in the sources.
*   $\lambda_{\text{SSIM}}$: Weight for SSIM component within color loss. Not given in the sources.

**Steps:**

1.  **Compute Color Reconstruction Loss ($\mathcal{L}_{\text{color}}$):**
    Calculate the L1 pixel-wise difference and the Structural Similarity (SSIM) index between the rendered image $C$ and the ground-truth image $C_{\text{gt}}$ [S1]. The source formula contains a typographical error ($\lambda_{\text{MSE}} \lambda_{\text{MSE}}$); the text explicitly specifies an L1 pixel loss [S1].
    $$ \mathcal{L}_{\text{color}} = \lambda_{\text{MSE}} \| C - C_{\text{gt}} \|_1 + \lambda_{\text{SSIM}} (1 - \text{SSIM}(C, C_{\text{gt}})) $$

2.  **Compute Sparse Depth Supervision Loss ($\mathcal{L}_{\text{depth}}$):**
    Calculate the L1 loss between the rendered depth $D$ and the sparse LiDAR depth $D_{\text{LiDAR}}$ [S1].
    $$ \mathcal{L}_{\text{depth}} = \| D - D_{\text{LiDAR}} \|_1 $$

3.  **Compute Normal Consistency Loss ($\mathcal{L}_{\text{normal}}$):**
    Maximize the cosine similarity between the rendered voxel normals $N_{\text{rendered}}$ and the pseudo-ground-truth normals $N_{\text{pseudo}}$ obtained from DepthAnythingV2 [S1].
    $$ \mathcal{L}_{\text{normal}} = 1 - \frac{N_{\text{rendered}} \cdot N_{\text{pseudo}}}{\| N_{\text{rendered}} \| \| N_{\text{pseudo}} \|} $$

4.  **Compute Sky Transmittance Loss ($\mathcal{L}_{\text{sky}}$):**
    Identify sky pixels using a mask $M_{\text{sky}}$ derived from zero-depth values [S1]. Apply an MSE loss on the global ray transmittance $T$ for these pixels to enforce maximum transparency (transmittance $\approx 1$) in sky regions, thereby eliminating floating voxels [S1].
    $$ \mathcal{L}_{\text{sky}} = \| M_{\text{sky}} \odot (T - 1) \|^2 $$

5.  **Compute Total Loss:**
    Combine the terms:
    $$ \mathcal{L} = \lambda_{\text{color}}\mathcal{L}_{\text{color}} + \lambda_{\text{depth}}\mathcal{L}_{\text{depth}} + \lambda_{\text{normal}}\mathcal{L}_{\text{normal}} + \lambda_{\text{sky}}\mathcal{L}_{\text{sky}} $$
    [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_modal_supervision_loss(
    C, C_gt, D, D_lidar, N_rendered, N_pseudo, M_sky, T,
    lambda_color, lambda_depth, lambda_normal, lambda_sky,
    lambda_mse, lambda_ssim
):
    # 1. Color Loss: L1 + SSIM
    l1_term = mean(abs(C - C_gt))  # Mean over spatial dimensions [G]
    ssim_val = ssim(C, C_gt)       # Structural similarity index [G]
    L_color = lambda_mse * l1_term + lambda_ssim * (1.0 - ssim_val)

    # 2. Depth Loss: L1
    L_depth = mean(abs(D - D_lidar))  # Mean over spatial dimensions [G]

    # 3. Normal Loss: 1 - Cosine Similarity
    N_rendered_norm = normalize(N_rendered, p=2, dim=-1)  # L2 normalization [G]
    N_pseudo_norm = normalize(N_pseudo, p=2, dim=-1)
    cos_sim = sum(N_rendered_norm * N_pseudo_norm, dim=-1)
    cos_sim = clamp(cos_sim, -1.0, 1.0)
    L_normal = mean(1.0 - cos_sim)

    # 4. Sky Loss: MSE on transmittance in sky regions
    sky_error = T - 1.0
    L_sky = mean((M_sky * sky_error) ** 2)

    # 5. Total Loss
    L_total = (lambda_color * L_color +
               lambda_depth * L_depth +
               lambda_normal * L_normal +
               lambda_sky * L_sky)
    return L_total
```

**Edge Cases and Pitfalls:**
*   **Sparse Depth Alignment:** The LiDAR points must be correctly projected into the camera coordinate system to match the rendered depth $D$ [S1].
*   **Sky Mask Accuracy:** The sky mask $M_{\text{sky}}$ relies on zero-depth values; missing depth in non-sky regions may cause false sky classification [S1].
*   **Normal Estimation Quality:** The pseudo-ground-truth normals from DepthAnythingV2 may contain errors in textureless regions [S1].
*   **Weight Tuning:** The relative weights $\lambda$ are critical for balancing modalities [S1].

## Subtopics

### Multi-Loss Joint Training
A variant where the backbone and auxiliary network branches are trained jointly from scratch using a weighted sum of multiple loss terms, including photometric consistency, rendering consistency, depth rendering consistency, SSIM, smoothness, and data augmentation losses [S2]. It employs specific augmentation-based consistency losses, such as $\mathcal{L}_{DA}$ computed via color fluctuation augmentation [S2]. Choose this when training a depth estimation network end-to-end without pseudo-labels or pre-training [S2].

## Operating characteristics
*   **Time Complexity:** Dominated by the rendering pass and the computation of SSIM and normal similarity [S1].
*   **Memory Complexity:** Requires storing rendered images, depths, normals, and masks for the batch size [G].
*   **Performance:** Improves geometric accuracy and reduces floating artifacts compared to photometric-only losses [S1].
*   **Strengths:** Robust to textureless regions via depth/normal priors, handles dynamic scenes and sky backgrounds [S1].
*   **Limitations:** Relies on quality of auxiliary data (LiDAR, DepthAnythingV2) [S1]. Computationally heavier due to multiple loss terms [S1, S2].
*   **When to Use:** When high-fidelity geometry is required and auxiliary sensors or pre-trained models are available [S1].

## Background
The Multi-Modal Supervision Loss was introduced in the context of the DrivingVoxels framework for dynamic driving scene reconstruction [S1]. It was designed to address the limitations of single-modal supervision in inverse volume rendering, particularly for autonomous driving scenarios where dynamic objects and sky backgrounds pose challenges [S1]. The method jointly optimizes a multi-octree representation and a spherical sky model [S1]. The Multi-Loss Joint Training variant was proposed in RC-MVSNet for unsupervised multi-view stereo [S2].

## Sources
[S1] DrivingVoxels: Compositional Sparse Voxel Rasterization for Dynamic Driving Scene Reconstruction, https://doi.org/10.48550/arxiv.2606.23031, fetched 2026-10-26
[S2] RC-MVSNet: Unsupervised Multi-View Stereo with Neural Rendering, https://doi.org/10.1007/978-3-031-19821-2_38, fetched 2026-10-30
