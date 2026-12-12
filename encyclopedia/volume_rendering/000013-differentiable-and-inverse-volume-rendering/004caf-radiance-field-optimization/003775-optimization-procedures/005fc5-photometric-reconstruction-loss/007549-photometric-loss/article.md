# Photometric Loss
Also called: Image reconstruction loss

## Overview
Photometric loss minimizes the difference between rendered pixels and observed input images during the joint optimization of radiance fields or Gaussian splats [S1][S3][S4][S6]. It serves as the primary supervision signal for color fidelity, ensuring the synthesized view matches the ground truth [S1]. Unlike its sibling [Weighted Photometric Loss](14119-weighted-photometric-loss.md), which dynamically up-weights hard samples to accelerate convergence, the standard photometric loss applies a uniform weighting across all pixels [S1].

## How it works
**Inputs and Outputs:**
- `C̃(r)`: Rendered color of ray `r` [S2, unofficial][S3][S4][S6].
- `C(r)`: Ground-truth color of ray `r` [S2, unofficial][S3][S4][S6]. (Note: Source [S5, unofficial] swaps the tilde notation, defining `C̃(r)` as ground truth; we follow the standard convention used in [S2, unofficial][S3][S4][S6].)
- `R`: Set of rays passing through image pixels [S5, unofficial].
- `λ`: Hyperparameter controlling the balance between `L_1` and SSIM terms [S2, unofficial][S3][S6].
- Output: Scalar loss value `L_photo` (also denoted `L_c`, `L_pho`, or `L_img`) [S2, unofficial][S3][S4][S6].

**Data Structures:**
Not given in the sources.

**Steps:**
1. For each ray `r ∈ R`, compute the rendered color `C̃(r)` using the current volume rendering or Gaussian splatting parameters [S5, unofficial].
2. Retrieve the ground-truth color `C(r)` from the input image corresponding to ray `r` [S5, unofficial].
3. Compute the `L_1` loss between `C̃(r)` and `C(r)` [S2, unofficial][S3][S4][S6].
4. Compute the SSIM loss (specifically D-SSIM or LD-SSIM in some implementations) between the rendered and ground-truth images [S2, unofficial][S3][S4][S6].
5. Combine the losses using the hyperparameter `λ` [S2, unofficial][S3][S6].

**Formulas:**
The photometric loss is defined as a weighted combination of `L_1` and SSIM losses [S2, unofficial][S3][S6]:
$$
L_{\text{photo}} = (1 - \lambda) L_1 + \lambda L_{\text{SSIM}}
$$
Where:
- `L_1` is the `L_1` loss (mean absolute error) between rendered and ground-truth colors [S2, unofficial][S3][S6].
- `L_SSIM` is the SSIM loss (often D-SSIM or LD-SSIM) [S2, unofficial][S4][S6].
- `λ` is a hyperparameter [S2, unofficial][S3][S6].

Alternative notation found in literature includes `L_c = (1 - λ) L_1 + λ L_SSIM` [S2, unofficial] and `L_img = λ_1 L_1 + (1 - λ_1) L_D-SSIM` [S4], where `λ_1` controls the weight of the `L_1` loss [S4].

**Parameters:**
- `λ`: Typically set to `0.2` [S3]. Some implementations use `λ_1` for the `L_1` weight instead [S4].

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_photometric_loss(rendered_img, gt_img, lambda_param):
    """
    Computes the photometric loss between rendered and ground-truth images.
    
    Args:
        rendered_img (list of lists of lists): Rendered RGB image of shape (H, W, 3), values in [0, 1].
        gt_img (list of lists of lists): Ground-truth RGB image of shape (H, W, 3), values in [0, 1].
        lambda_param (float): Weight for SSIM term (1-lambda for L1).
        
    Returns:
        float: Scalar photometric loss value.
    """
    H = len(rendered_img)
    W = len(rendered_img[0])
    C = len(rendered_img[0][0])
    
    # 1. Compute L1 loss (mean absolute error)
    l1_sum = 0.0
    count = H * W * C
    for i in range(H):
        for j in range(W):
            for k in range(C):
                l1_sum += abs(rendered_img[i][j][k] - gt_img[i][j][k])
    l1_loss = l1_sum / count
    
    # 2. Compute SSIM loss using a standard windowed metric [G]
    window_size = 11
    ssim_val = 0.0
    ssim_count = 0
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    for i in range(window_size // 2, H - window_size // 2):
        for j in range(window_size // 2, W - window_size // 2):
            # Extract patches per channel
            patch_r = []
            patch_g = []
            for c in range(C):
                for di in range(-window_size // 2, window_size // 2 + 1):
                    for dj in range(-window_size // 2, window_size // 2 + 1):
                        patch_r.append(rendered_img[i + di][j + dj][c])
                        patch_g.append(gt_img[i + di][j + dj][c])
            
            # Compute local means and variances [G]
            mu_r = sum(patch_r) / len(patch_r)
            mu_g = sum(patch_g) / len(patch_g)
            var_r = sum((x - mu_r) ** 2 for x in patch_r) / len(patch_r)
            var_g = sum((x - mu_g) ** 2 for x in patch_g) / len(patch_g)
            cov_rg = sum((x - mu_r) * (y - mu_g) for x, y in zip(patch_r, patch_g)) / len(patch_r)
            
            # Standard SSIM formula [G]
            ssim_patch = ((2 * mu_r * mu_g + C1) * (2 * cov_rg + C2)) / \
                         ((mu_r ** 2 + mu_g ** 2 + C1) * (var_r + var_g + C2))
            ssim_val += ssim_patch
            ssim_count += 1
            
    ssim_loss = 1.0 - (ssim_val / ssim_count)
    
    # 3. Combine losses
    return (1.0 - lambda_param) * l1_loss + lambda_param * ssim_loss
```

## Subtopics

### [Weighted Photometric Loss](14119-weighted-photometric-loss.md)
Applies per-sample re-scaling weights to focus on hard samples (large color errors) to accelerate convergence. Choose this when training is slow to converge on complex regions.

### [Low-frequency-aware photometric reweighting](low-frequency-aware-photometric-reweighting.md)
Down-weights edges to preserve flat regions [G]. Choose this when edge preservation is critical.

## Operating characteristics
- **Time Complexity:** O(N) per pixel, where N is the number of samples per ray [G].
- **Memory Complexity:** O(1) per ray for intermediate buffers [G].
- **Measured Performance:** Effective for novel view synthesis on datasets like DTU, Tanks & Temples, and Mip-NeRF 360 [S3][S6].
- **Strengths:** Provides strong color fidelity and structural similarity, which are crucial for high-quality rendering [S3][S4].
- **Limitations:** Photometric supervision alone is insufficient to constrain geometry, often requiring additional geometric regularization terms (e.g., normal consistency, depth distortion) [S2, unofficial][S6].
- **When to use:** Standard training for radiance fields and Gaussian splats where color accuracy is the primary goal [S2, unofficial][S3][S4][S6].

## Background
The photometric loss is a fundamental component in differentiable rendering and inverse graphics, originating from the need to supervise neural radiance fields (NeRFs) and Gaussian splats with 2D image data [S1][S2, unofficial][S3][S4][S6]. It was popularized by the original NeRF paper and adopted by 3D Gaussian Splatting as a standard loss term [S2, unofficial][S4]. The combination of `L_1` and SSIM losses has become a de facto standard for photometric reconstruction in these methods [S2, unofficial][S3][S4][S6].

## Sources
[S1] VGOS: Voxel Grid Optimization for View Synthesis from Sparse Inputs, https://doi.org/10.24963/ijcai.2023/157, fetched 2026-10-26
[S2] Geometry-Grounded Gaussian Splatting, https://arxiv.org/abs/2601.17835v2, fetched 2026-10-26 (unofficial)
[S3] GBR: Generative Bundle Refinement for High-Fidelity Gaussian Splatting With Enhanced Mesh Reconstruction, https://doi.org/10.1109/tcsvt.2025.3596613, fetched 2026-10-29
[S4] OMeGa: Joint Optimization of Explicit Meshes and Gaussian Splats for Robust Scene-Level Surface Reconstruction, https://doi.org/10.1109/WACV61042.2026.00427, fetched 2026-10-30
[S5] SelfNeRF: Fast Training NeRF for Human from Monocular Self-rotating Video, https://doi.org/10.48550/arxiv.2210.01651, fetched 2026-10-30 (unofficial)
[S6] Fourier Splatting: Generalized Fourier encoded primitives for scalable radiance fields, https://doi.org/10.48550/arXiv.2603.19834, fetched 2026-10-30
