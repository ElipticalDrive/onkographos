# ExtremeNeRF

Also called: Few-shot NeRF under varying-illumination, NeRF Extreme

## Overview
ExtremeNeRF is a few-shot view synthesis framework that generates novel views from sparse multi-view images captured under unconstrained, varying illumination [S1]. It solves the problem of illumination-induced geometry distortion in standard NeRF by enforcing multi-view albedo consistency, assuming albedo is an intrinsic, illumination-invariant property of the scene [S1]. Unlike methods requiring massive image collections (e.g., NeRF-W) or those that fail with limited data (e.g., RegNeRF, FreeNeRF), ExtremeNeRF uses a two-stage intrinsic decomposition pipeline: an offline Full-image Intrinsic Decomposition Network (FIDNet) to generate pseudo-albedo ground truths, and an online Patch-wise Intrinsic Decomposition Network (PIDNet) to guide NeRF optimization via albedo consistency losses [S1].

## How it works
ExtremeNeRF builds on the baseline NeRF architecture [Parent](3065-nerf-hyperparameters.md) but augments the training objective with intrinsic decomposition constraints [S1]. The method consists of an offline stage to prepare ground truths and an online stage where NeRF and PIDNet are optimized jointly [S1].

### Inputs and Outputs
**Inputs:**
*   A set of $N$ input images $\{I_i\}_{i=1}^N$ with known camera poses $(K_i, T_i)$ and intrinsics $K_i$ [S1].
*   $N$ is small (few-shot, e.g., 3 views) [S1].

**Outputs:**
*   A trained NeRF MLP $F_\Theta$ mapping $(\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$ [S1].
*   A trained PIDNet $F_{PID}$ mapping color patches to intrinsic components [S1].

### Data Structures
1.  **NeRF MLP ($F_\Theta$):** Standard coordinate-based MLP [S1].
    *   Input: 3D position $\mathbf{x} \in \mathbb{R}^3$, viewing direction $\mathbf{d} \in \mathbb{R}^3$ [G].
    *   Output: Volume density $\sigma \in \mathbb{R}$, view-dependent color $\mathbf{c} \in \mathbb{R}^3$ [G].
2.  **FIDNet:** Pre-trained intrinsic decomposition network based on the IIDWW model [S1].
    *   Input: Full input image $I_i$ [S1].
    *   Output: Pseudo-albedo map $A_i^{pseudo} \in \mathbb{R}^{H \times W \times 3}$ [S1].
3.  **PIDNet ($F_{PID}$):** Patch-wise intrinsic decomposition network [S1].
    *   Input: Color patch $\hat{c}(x)$ of size $S_{patch} \times S_{patch}$ [S1].
    *   Output: Extracted albedo $\hat{a}(x)$ and shading $\hat{s}(x)$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_extreme_neRF(input_images, camera_poses, intrinsics):
    # Stage 1: Offline Pseudo-Albedo Generation [S1]
    pseudo_albedos = []
    for img in input_images:
        pseudo_albedos.append(FIDNet(img))  # FIDNet is pre-trained IIDWW, frozen [S1]

    # Stage 2: Joint NeRF and PIDNet Optimization [S1]
    for iteration in range(70000):
        # Ray sampling and NeRF rendering [G]
        rays = sample_rays(input_images)
        rendered_colors, rendered_depths = render_neRF(rays, NeRF_MLP)  # Standard volume rendering [G]

        # Geometric Alignment & Projection Error [S1]
        for x in novel_view_pixels:
            x_bar = [x.x, x.y, 1.0]
            x_prime = (K_prime @ T_prime_inv @ T) * rendered_depths[x] @ K_inv @ x_bar
            E_proj[x_prime] = (rendered_depths[x_prime] - projected_depths[x_prime])**2

        # Visibility Mask Weight [S1]
        for x in novel_view_pixels:
            omega[x] = r_e * (1.0 - E_proj[x_prime] / M_proj)
            if x_prime is out_of_fov or corresponds_to_occlusion:
                omega[x] = 0.0

        # PIDNet Intrinsic Decomposition [S1]
        for x in novel_view_pixels:
            patch = get_patch(rendered_colors, x, S_patch)
            a_hat, s_hat = PIDNet(patch)

        # Loss Computation [S1]
        L_color = sum(||rendered_colors[x] - gt_colors[x]||^2 for x in S)
        L_ac = sum(omega[x] * ||a_hat[x] - pseudo_albedos[x_prime]||^2 for x in P)
        L_dc = sum((E_proj[y] - E_proj[x_prime])^2 for x_prime in P_prime for y in N(x_prime))
        L_total = L_color + lambda_ac * L_ac + lambda_dc * L_dc + L_ds + L_edge + L_pid + L_chrom + freq_reg

        # Update [S1]
        backpropagate(L_total)
        r_e = decay(r_e)  # Diminishes toward end of training [S1]
```

### Formulas and Definitions
*   **Intrinsic Decomposition (Lambertian):** $\log c(x) = \log a(x) + \log s(x)$ [S1].
*   **Intrinsic Decomposition (Real-world):** $\log c(x) = \log a(x) + \log s(x) + l + R$, where $l$ is light color vector and $R$ is non-Lambertian residuals [S1].
*   **Pixel Correspondence:** $x' = (K' T'^{-1} T) \hat{d}(x) K^{-1} \bar{x}$ [S1].
*   **3D Point Projection:** $\mathbf{x}_w = T \hat{d}(x) K^{-1} \bar{x}$ [S1].
*   **Inverse Projection:** $x = K T^{-1} \mathbf{x}_w$ [S1].
*   **Color Loss:** $L_{color} = \sum_{x \in S} \|\hat{c}(x) - c_{gt}(x)\|_2^2$ [S1].
*   **Projection Error:** $E_{proj}(x') = (\hat{d}(x') - \tilde{d}(x'))^2$, where $\hat{d}(x')$ is rendered depth and $\tilde{d}(x')$ is projected depth [S1].
*   **Visibility Mask Weight:** $\omega(x) = r_e (1 - E_{proj}(x)/M_{proj})$ [S1].
*   **Depth Consistency Loss:** $L_{dc} = \sum_{x' \in P'} \sum_{y \in N(x')} (E_{proj}(y) - E_{proj}(x'))^2$, where $y$ indicates one of the 4-neighbor adjacent pixels $N(x')$ for $x'$ [S1].

### Parameters
*   $S_{patch}$: Patch size for PIDNet input/output. Value: $32 \times 32$ [S1].
*   Training Resolution: Image size. Value: $300 \times 400$ [S1].
*   Training Duration: 70,000 iterations per scene [S1].
*   Hardware: 4 NVIDIA A100 GPUs [S1].
*   $r_e$: Error rate coefficient. Diminishes toward end of training [S1].
*   $M_{proj}$: Maximum projection error. Not given in the sources.

### Edge Cases and Pitfalls
*   **Projection Errors:** Incorrect synthesized depth leads to projection errors [S1]. If $x'$ falls outside the field of view or corresponds to an occluded region, $\omega(x)$ should be 0 or low [S1].
*   **Occlusion Handling:** Direct minimization of $E_{proj}$ causes smoothing of unrelated surfaces [S1]. $L_{dc}$ and $\omega(x)$ mitigate this [S1].
*   **Geometry Rectification:** As geometry improves, $r_e$ diminishes, reducing the weight of cross-view consistency for pairs with high projection error, allowing occlusions to persist without forcing consistency [S1].
*   **FIDNet Substitution:** Replacing FIDNet with other intrinsic decomposition models (e.g., Das et al. 2022) degrades performance [S1].
*   **Additional Regularization:** The method incorporates depth smoothness ($L_{ds}$), edge-preserving ($L_{edge}$), intrinsic smoothness ($L_{pid}$), chromaticity consistency ($L_{chrom}$), and frequency regularization [S1].

## Operating characteristics
*   **Training Time:** 1.5 hours for 3 views on 4 NVIDIA A100 GPUs [S1]. This is faster than RegNeRF (2.4 hours) and FreeNeRF (2 hours), and significantly faster than most other methods requiring 10–20 hours [S1].
*   **Memory:** Not given in the sources.
*   **Strengths:**
    *   Works with few-shot inputs (sparse multi-view images) under unconstrained illumination [S1].
    *   Faster training than most other few-shot NeRF methods [S1].
    *   FIDNet provides global context-aware guidance, outperforming MLP-based albedo synthesis [S1].
*   **Limitations:**
    *   Relies on the quality of the pre-trained FIDNet (IIDWW) [S1].
    *   Performance degrades if FIDNet is replaced with less suitable intrinsic decomposition models [S1].
    *   Requires careful tuning of visibility mask weights and projection error thresholds [S1].
*   **When to use:** Few-shot view synthesis with varying illumination where computational efficiency is important [S1].
*   **When not to use:** When high-quality intrinsic decomposition models are unavailable or when dense multi-view inputs are available [S1].

## Background
ExtremeNeRF was introduced in 2024 at the AAAI conference [S1]. It addresses the limitations of NeRF, which requires constrained illumination and extensive multi-view images, and previous few-shot methods that rely on large datasets or yield sub-optimal results with limited data [S1]. The method builds on the concept of intrinsic image decomposition, separating albedo and shading, and applies it to NeRF optimization via a two-stage pipeline [S1]. It was evaluated on the Phototourism F3 and the newly created NeRF Extreme benchmark, the first in-the-wild benchmark for novel view synthesis under varying illumination [S1].

## Sources
[S1] Few-Shot Neural Radiance Fields under Unconstrained Illumination, https://doi.org/10.1609/aaai.v38i4.28075, fetched 2026-10-27
