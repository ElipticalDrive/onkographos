# HeadGaS change all

Also called: Ours change all

## Overview
"HeadGaS change all" (also called "Ours change all") is an ablation variant of the HeadGaS method [S1]. It modifies the parameter prediction strategy by using the learned feature basis $F$ to predict color, opacity, position shifts $\Delta \boldsymbol{\mu}$, and rotation quaternions $\boldsymbol{q}$ directly from a blended feature $\boldsymbol{f}_i$, rather than relying on a fixed basis with only positional and rotational shifts [S1]. It serves as a baseline to verify the efficacy of the full blending mechanism compared to simpler conditioning or no blending [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Blended feature vector $\boldsymbol{f}_i$ for each Gaussian $i$ [S1].
*   **Output:** Spherical Harmonic (SH) coefficients for color, opacity scalar, 3 values for position shift $\Delta \boldsymbol{\mu}$, and 4 values for rotation represented as a quaternion $\boldsymbol{q}$ [S1].

**Data Structures:**
*   **Blended Feature $\boldsymbol{f}_i$:** A latent vector derived from expression parameters and encoded position, passed through the learned feature basis $F$ [S1]. Its exact dimensionality is not specified in the sources [S1].
*   **MLP $\phi''(\cdot)$:** A multi-layer perceptron that maps $\boldsymbol{f}_i$ to the output parameters [S1]. Its internal architecture is not detailed beyond the output dimensions [S1].

**Steps:**
1.  **Feature Blending:** Compute the blended feature $\boldsymbol{f}_i$ using the learned feature basis $F$ of HeadGaS [S1].
2.  **Parameter Prediction:** Feed $\boldsymbol{f}_i$ into the MLP $\phi''(\cdot)$ [S1]. The MLP outputs SH coefficients for color, an opacity scalar, 3 values for $\Delta \boldsymbol{\mu}$, and 4 values for $\boldsymbol{q}$ [S1].
3.  **Transformation Application:** Apply the position shift $\Delta \boldsymbol{\mu}$ and rotation $\boldsymbol{R}$ (derived from $\boldsymbol{q}$) to the base Gaussian parameters in the same manner as described in the "Ours w/ $\Delta(\boldsymbol{\mu}, \boldsymbol{R})$" variant [S1].
4.  **Regularization:** Apply the regularization term in the loss function as defined in equation (10) of the source [S1].

**Formulas:**
$$ [\text{Color}_{SH}, \alpha, \Delta \boldsymbol{\mu}, \boldsymbol{q}] = \phi''(\boldsymbol{f}_i) $$
Where $\text{Color}_{SH}$ are SH coefficients, $\alpha$ is opacity, $\Delta \boldsymbol{\mu}$ is the position shift vector, and $\boldsymbol{q}$ is the rotation quaternion [S1]. The position $\boldsymbol{\mu}$ and rotation $\boldsymbol{R}$ are updated using these deltas as specified in the parent method's transformation logic [S1].

**Parameters:**
*   **MLP Architecture:** Not explicitly defined for $\phi''(\cdot)$ [S1].
*   **Feature Basis $F$:** Learned during training to blend features based on expression parameters [S1].

**Edge Cases and Pitfalls:**
*   **Quaternion Normalization:** Quaternions must be normalized to ensure valid rotations [G].
*   **Blending Stability:** The mechanism relies on the learned basis $F$; degenerate inputs or out-of-distribution parameters may cause unstable blends [G].

## Subtopics

### HeadGaS Ablation (No Perceptual Loss)
An ablation variant of HeadGaS where the perceptual loss component is disabled from the total loss function [S1]. The total loss is defined as $\mathcal {L}_\text {total} = \lambda _{1} \mathcal {L}_{1}(I_\text {r}, I_\text {gt}) + \lambda _{s} \mathcal {L}_\text {SSIM} (I_\text {r}, I_\text {gt})$, where $\lambda_1$ and $\lambda_s$ are weights, $\mathcal{L}_1$ is L1 loss, $\mathcal{L}_{SSIM}$ is SSIM loss, $I_r$ is the rendered image, and $I_{gt}$ is the ground truth image [S1]. On the INSTA dataset with 234k Gaussians, it achieves a rendering time of 0.019s and a PSNR of 29.83 [S1].

### HeadGaS w/o blending
An ablation variant that verifies using expression parameters as a weight for blending Gaussian features works better than using it as a simple condition to the MLP [S1]. It does not use a basis of latent features $F$ [S1]. Instead, the expression vector $\boldsymbol{e}_i$ and the encoded position $\boldsymbol{\mu}$ are fed directly into an MLP $\phi(\cdot)$ to predict color and opacity [S1]. The MLP consists of five linear layers, each followed by a leaky ReLU, extended to reach a performance plateau [S1]. On the INSTA dataset with 135k Gaussians, it achieves a rendering time of 0.008s and a PSNR of 29.38 [S1].

### HeadGaS Ablation (No Perceptual Loss)
An ablation variant of HeadGaS where all Gaussian parameters are changed/blended, implied by the name and context of other ablations like $\Delta(\mu, R)$ [S1]. On the INSTA dataset with 97k Gaussians, it achieves a rendering time of 0.012s and a PSNR of 29.65 [S1].

### DualGS
A human-centric volumetric video representation using motion-aware joint Gaussians for global motion and appearance-aware skin Gaussians for visual detail [S2, unofficial]. It employs a coarse-to-fine optimization strategy: Stage 1 optimizes joint Gaussians using a locally as-rigid-as-possible regularizer; Stage 2 jointly optimizes joint and skin Gaussians [S2, unofficial]. It achieves a 120-fold compression ratio for immersive VR experiences [S2, unofficial].

## Operating characteristics
*   **Performance:** On the INSTA dataset, "HeadGaS change all" uses 97k Gaussians, has a rendering time of 0.012s, and achieves a PSNR of 29.65 [S1].
*   **Comparison:** It uses more Gaussians and has a lower PSNR than the primary HeadGaS method ("Ours"), which uses 28k Gaussians, 0.004s rendering time, and 32.50 PSNR [S1]. It uses fewer Gaussians than "Ours w/o blending" (135k) and "Ours w/o MLP" (295k) [S1].
*   **Strengths:** Provides a baseline for evaluating the impact of the full blending mechanism on Gaussian parameters [S1].
*   **Limitations:** Lower PSNR and higher Gaussian count compared to the primary HeadGaS method [S1].

## Background
"HeadGaS change all" is an ablation study component of the HeadGaS method, introduced by Dhamo et al. in 2024 [S1]. The method is part of a series of ablations designed to understand the contributions of different components of the HeadGaS architecture, such as the blending mechanism and the MLP structure [S1].

## Sources
[S1] HeadGaS: Real-Time Animatable Head Avatars via 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-72627-9_26, fetched 2026-10-27
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
