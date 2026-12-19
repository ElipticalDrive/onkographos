# SVG-IR Training Loss
Also called: SVG-IR Objective
## Overview
The SVG-IR Training Loss is the composite objective function used to optimize the Spatially-Varying Gaussian Splatting representation for inverse rendering [S1]. It jointly optimizes geometric, photometric, and material properties from multi-view images by combining photometric data fidelity with regularization constraints for surface normals, albedo, and roughness [S1].
## How it works
**Inputs and Outputs:**
*   **Inputs:** Rendered image, ground truth image, predicted surface normals, pseudo-normals, albedo map, roughness map, normal offsets $\Delta N_M$, and secondary Gaussian outgoing radiance $L'_{ind}(x_j, \omega_{ik})$ [G].
*   **Outputs:** Scalar loss value $L$ for backpropagation [G].

**Data Structures:**
*   **Loss Weights:** $\lambda_1, \lambda_{ssim}, \lambda_{rc}, \lambda_n, \lambda_{s,a}, \lambda_{s,r}, \lambda_{reg,n}$ [S1].
*   **Radiance Consistency:** Uses primary Gaussian outgoing radiance $L_{ind}(x_j, \omega_i)$ and secondary Gaussian outgoing radiance $L'_{ind}(x_j, \omega_{ik})$ [S1].

**Formulas:**
The total loss is defined as [S1]:
$$ L = \lambda_1 L_1 + \lambda_{ssim} L_{ssim} + \lambda_{rc} L_{rc} + \lambda_n L_n + \lambda_{s,a} L_{s,a} + \lambda_{s,r} L_{s,r} + \lambda_{reg,n} L_{reg,n} $$

Where:
*   $L_1$: L1 loss between rendered image and ground truth [S1].
*   $L_{ssim}$: SSIM loss between rendered image and ground truth [S1].
*   $L_{rc}$: Radiance consistency loss. Defined as the sum of absolute values of the secondary Gaussian outgoing radiance: $L_{rc} = \sum |L'_{ind}(x_j, \omega_{ik})|$ [S1]. (The source explicitly provides this magnitude form in Eq. 14; supplementary material contains further details [S1].)
*   $L_n$: $1 - \text{cosine similarity}$ between predicted normal and pseudo-normal [S1].
*   $L_{s,a}$: Total Variation (TV) loss on albedo [S1].
*   $L_{s,r}$: Total Variation (TV) loss on roughness [S1].
*   $L_{reg,n}$: L2 regular term of normal offsets $\Delta N_M$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def svg_ir_training_loss(rendered_image, gt_image, normals, pseudo_normals, albedo, roughness, normal_offsets, secondary_radiance, lambda_1, lambda_ssim, lambda_rc, lambda_n, lambda_s_a, lambda_s_r, lambda_reg_n):
    # 1. Photometric Data Terms
    l1_loss = sum(abs(rendered_image - gt_image)) / rendered_image.size  # L1 loss [S1]
    ssim_loss = 1.0 - structural_similarity(rendered_image, gt_image)    # SSIM loss [S1]

    # 2. Radiance Consistency
    # Source defines L_rc as the magnitude of secondary Gaussian outgoing radiance [S1]
    l_rc = sum(abs(secondary_radiance)) / secondary_radiance.size

    # 3. Geometric Regularization
    cosine_sim = sum(normals * pseudo_normals) / (norms(normals) * norms(pseudo_normals))
    l_n = 1.0 - cosine_sim

    # 4. Material Regularization
    l_s_a = sum(abs(albedo[:, 1:, :] - albedo[:, :-1, :])) + sum(abs(albedo[:, :, 1:] - albedo[:, :, :-1])) # TV loss on albedo [S1]
    l_s_r = sum(abs(roughness[:, 1:, :] - roughness[:, :-1, :])) + sum(abs(roughness[:, :, 1:] - roughness[:, :, :-1])) # TV loss on roughness [S1]

    # 5. Normal Offset Regularization
    l_reg_n = sum(normal_offsets ** 2) / normal_offsets.size # L2 regular term [S1]

    # 6. Composite Loss
    total_loss = (lambda_1 * l1_loss + lambda_ssim * ssim_loss + lambda_rc * l_rc +
                  lambda_n * l_n + lambda_s_a * l_s_a + lambda_s_r * l_s_r + lambda_reg_n * l_reg_n)
    return total_loss

def norms(v):
    return sum(v ** 2) ** 0.5

def structural_similarity(a, b):
    # Placeholder for standard SSIM computation; returns value in [0, 1] [G]
    return 1.0
```

**Parameters:**
*   Optimizer: Adam [S1].
*   Hardware: RTX 4090 [S1].
*   Weights ($\lambda$): Not given in the sources.

**Edge Cases:**
*   Ambiguity between albedo and lighting is addressed by rescaling relighting images according to both the ground truth and predicted albedo [S1].
*   Radiance consistency loss details are in the supplementary material [S1].
## Subtopics

### IGR Training Loss
The IGR Training Loss is used for representing surfaces as level sets of neural networks (INRs) [S2]. It is chosen when optimizing Signed Distance Functions (SDFs) from oriented point clouds $\{p_i, N_i\}$ [S2]. The data term enforces $f(p_i) = 0$ and $\nabla f(p_i) = N_i$ [S2]. Link: [IGR](igr-training-loss.md).

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The method achieves SOTA relighting results on synthetic data (TensoIR Synthetic and ADT datasets) compared to TensoIR and GS-IR [S1]. Visual comparisons show smoother and more detailed renderings [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Produces smoother and more detailed relighting renderings due to spatially-varying Gaussian representation and physically-based illumination [S1].
*   **Limitations:** GS-IR shows noticeable artifacts due to constant color on a single Gaussian; TensoIR produces renderings with missing details and unnatural lighting effects [S1].
*   **When to use:** When inverse rendering with spatially-varying materials and high-fidelity relighting is required using Gaussian primitives [S1].
*   **When not:** When computational resources are extremely limited and implicit methods are preferred, or when constant color per primitive is acceptable [S1].
## Background
The SVG-IR method was introduced in the paper "SVG-IR: Spatially-Varying Gaussian Splatting for Inverse Rendering" [S1]. It builds upon Gaussian Splatting and inverse rendering techniques [S1]. The IGR method, referenced for comparison in subtopics, was introduced by [11] and SIREN [49] for representing surfaces as level sets [S2].
## Sources
[S1] SVG-IR: Spatially-Varying Gaussian Splatting for Inverse Rendering, https://doi.org/10.1109/cvpr52734.2025.01505, fetched 2026-10-29
[S2] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
