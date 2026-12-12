# Model Regularization

Also called: Residual Rotation Regularization, Rotation Regularization

## Overview
Model regularization applies additive penalty terms to the internal parameters of a scene representation (e.g., Gaussian covariances, neural network weights, or grid features) during optimization to prevent overfitting, enforce physical plausibility, or stabilize training [S2, S3, S4, S5, S6][S7, unofficial][S8]. Unlike output noise regularization, which targets the rendered image or gradient stability, model regularization acts directly on the latent scene parameters [S1, unofficial]. It is distinct from sibling methods like [Regularised Gaussian Fitting Loss](3104-regularised-gaussian-fitting-loss.md) by focusing on the structural integrity of the representation itself rather than the fidelity of the rendering process [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene parameters $\Theta$ (e.g., Gaussian positions, scales, rotations, colors, or neural network weights); hyperparameters $\lambda$ (loss weights); configuration-specific caps or thresholds [S1, unofficial][S2][S3][S4][S7, unofficial].
*   **Outputs:** A scalar regularization loss value $\mathcal{L}_{reg}$ and its gradient $\nabla_\Theta \mathcal{L}_{reg}$ [G].

**Data Structures:**
The specific data structures depend on the representation:
*   **Gaussian Splatting:** A list of $N$ Gaussians, each with position $\mathbf{p}_n$, scale $s_n$, rotation $\mathbf{r}_n$ (often as 6D residuals), and spherical harmonics coefficients $c$ [S2].
*   **Neural Radiance Fields (NeRF):** Neural network weights $W$ and biases $b$ [G].
*   **Grid-based Fields (e.g., Triplanes, TensoRF):** Feature grids $F$ with dimensions $C \times H \times W$ or tensor factors [S6][S7, unofficial].

**Numbered Steps:**
1.  **Forward Pass:** Render the scene or query the neural network to obtain intermediate representations (e.g., predicted rotations, feature values, or density fields) [S1, unofficial][S2].
2.  **Compute Regularization Terms:** Calculate specific loss components based on the parameter constraints [S2, S3, S4, S5, S6][S7, unofficial][S8].
3.  **Weight and Aggregate:** Iterate over each name-value pair in the regularization dictionary, multiply the value by the corresponding $\lambda$ from the configuration, and add to the total loss [S1, unofficial]:
    $$ \mathcal{L}_{total} = \mathcal{L}_{data} + \sum_{i} \lambda_i \mathcal{L}_{reg, i} $$
4.  **Backward Pass:** Compute gradients $\nabla_\Theta \mathcal{L}_{total}$ and update $\Theta$ using an optimizer (e.g., Adam) [G].

**Formulas:**
*   **Rotation Regularization:**
    $$ \mathcal{L}_{\mathrm{rot}} = \frac{1}{N}\sum_{n=1}^{N}\|\mathbf{r}_n\|_2^2 $$
    where $\mathbf{r}_n$ is the residual 6D rotation for the $n$-th Gaussian [S2].
*   **Scale Regularization:**
    $$ \mathcal{L}_{\mathrm{scale}} = \frac{1}{N}\sum_{n=1}^{N} \max (\log s_n - \log s_{\max },0)^2 $$
    where $s_n$ is the scale and $s_{\max}$ is the predefined maximum scale [S2].
*   **SH Soft-Cap Regularization:**
    $$ \mathcal{L}_{\mathrm{SH}} = \mathbb {E}\left [ \left ( \operatorname {softplus}\left (\frac {|c|-c_{\max }}{\tau _{\mathrm {SH}}}\right )\tau _{\mathrm {SH}} \right )^p \right ] $$
    where $c$ is the SH coefficient magnitude, $c_{\max}$ is the cap, and $\tau_{\mathrm{SH}}$ is the temperature [S2].
*   **Uncertainty Regularization (Zero Regularization):**
    $$ \mathcal{L}_0 = \sum_{r \in \mathcal{R}} \sum_{i=1}^N \max(\delta_{c_i}, 0) $$
    where $\delta_{c_i}$ is the predicted uncertainty for query point $c_i$ [S3].
*   **Volume Regularization (Scaffold-GS):**
    $$ \mathcal{L}_{vol} = \sum_{i=1}^N \text{Prod}(s_i) $$
    where $\text{Prod}(s_i)$ is the product of scale dimensions for the $i$-th Gaussian [S4].
*   **Anatomy-Aware Regularization:**
    $$ \mathcal{L} = \mathcal{L}_{photo} + \lambda_1 \mathcal{L}_{sparse} + \lambda_2 \mathcal{L}_{TV} $$
    where $\mathcal{L}_{photo}$ is MSE, $\mathcal{L}_{sparse}$ is L1 on density components, and $\mathcal{L}_{TV}$ is Total Variation [S7, unofficial].

**Parameters:**
*   **Rotation Weight:** Not explicitly given in [S2], but described as a "small quadratic penalty."
*   **Scale Cap ($s_{\max}$):** Predefined maximum scale [S2].
*   **SH Cap ($c_{\max}$):** Prescribed cap for SH coefficient magnitude [S2].
*   **SH Temperature ($\tau_{\mathrm{SH}}$):** Temperature parameter for the softplus function [S2].
*   **Uncertainty Weight ($\alpha_2$):** 0.01 (with $\alpha_1=1.0$) [S3].
*   **Volume Weight:** 0.01 [S4].
*   **Anatomy Weights:** $\lambda_1 = 1 \times 10^{-4}$ (sparse), $\lambda_2 = 1 \times 10^{-5}$ (TV) [S7, unofficial].

**Edge Cases and Pitfalls:**
*   **Gradient Flow:** In anatomy-aware regularization, if the density parameterization correction ($\Delta=0$) is not applied, neither the sparsity nor TV terms receive meaningful gradient signals because density is zero [S7, unofficial].
*   **Instability:** Without SH soft-cap, appearance coefficients can become unstable [S2].
*   **Blow-up:** Uncertainty predictions can "blow up" without the $\mathcal{L}_0$ regularization [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_model_regularization_loss(params, config):
    """
    Computes model regularization losses for a given set of parameters.
    params: dict containing 'gaussians', 'uncertainty', 'sh_coeffs', etc.
    config: dict containing hyperparameters like 'lambda_rot', 'c_max', etc.
    """
    total_loss = 0.0
    
    # 1. Rotation Regularization (Gaussian Splatting)
    if 'gaussians' in params:
        residuals = params['gaussians'].rotation_residuals
        n = len(residuals)
        # L_rot = (1/N) * sum(||r_n||_2^2)
        rot_loss = sum(sum(r**2 for r in res) for res in residuals) / n
        total_loss += config.get('lambda_rot', 1e-4) * rot_loss

    # 2. Scale Regularization (Gaussian Splatting)
    if 'gaussians' in params:
        scales = params['gaussians'].scales
        s_max = config.get('s_max', 1.0)
        log_s_max = math.log(s_max)
        # L_scale = (1/N) * sum(max(log(s_n) - log(s_max), 0)^2)
        scale_loss = sum(max(math.log(s) - log_s_max, 0)**2 for s in scales) / len(scales)
        total_loss += config.get('lambda_scale', 1e-4) * scale_loss

    # 3. SH Soft-Cap Regularization
    if 'sh_coeffs' in params:
        coeffs = params['sh_coeffs']
        c_max = config.get('c_max', 1.0)
        tau_sh = config.get('tau_sh', 0.1)
        p = config.get('p', 2)
        # L_SH = E[ (softplus((|c| - c_max) / tau_SH) * tau_SH)^p ]
        sh_terms = [(math.log(1 + math.exp((abs(c) - c_max) / tau_sh)) * tau_sh) ** p for c in coeffs]
        sh_loss = sum(sh_terms) / len(sh_terms)
        total_loss += config.get('lambda_sh', 1e-4) * sh_loss

    # 4. Uncertainty Regularization (NeRF)
    if 'uncertainty' in params:
        delta = params['uncertainty']
        # L_0 = sum(max(delta_ci, 0))
        unc_loss = sum(max(d, 0) for d in delta)
        total_loss += config.get('lambda_unc', 0.01) * unc_loss

    # 5. Volume Regularization (Scaffold-GS)
    if 'gaussians' in params:
        scales = params['gaussians'].scales
        # L_vol = sum(Prod(s_i))
        vol_loss = sum(math.prod(s) for s in scales)
        total_loss += config.get('lambda_vol', 0.01) * vol_loss

    return total_loss
```

## Subtopics

### [L1 Norm Regularization for Transfer Functions](7273-l1-norm-regularization-for-transfer-functions.md)
Applies L1 penalty to transfer function opacity/color to simplify interpretation.

### [Neural Latent Regularization](10334-neural-latent-regularization.md)
Uses an auxiliary network to reconstruct grid features, preventing overfitting without affecting inference speed.

### [L1 Regularization on Residual Grids](11655-l1-regularization-on-residual-grids.md)
Applies L1 penalty to temporal residual grids to enforce continuity in dynamic radiance fields.

### [Component Ablation Diagnostics](14949-component-ablation-diagnostics.md)
Systematically removes components to analyze their contribution, rather than imposing continuous constraints.

### [MLP Output Regularization](16242-mlp-output-regularization.md)
Constrains neural network outputs (e.g., deformation fields) for physical plausibility.

### Zero Regularization Loss
Applies a penalty $\mathcal{L}_0 = \sum_{r \in \mathcal{R}} \sum_{i=1}^N \max(\delta_{c_i}, 0)$ to encourage predicted uncertainty $\delta_{c_i}$ to be close to zero, preventing it from "blowing up" [S3].

### Scaffold-GS Volume Regularization
Applies a volume regularization loss $\mathcal{L}_{vol} = \sum_{i=1}^N \text{Prod}(s_i)$ to 3D Gaussians, weighted at 0.01, to control Gaussian volume [S4].

### Compactness Regularizer
A training detail adopted from 3D-GS-MCMC that adds a compactness regularizer based on volume and opacity. Adding it raises PSNR by 0.05 dB and reduces Gaussian count by 2.5% [S5].

### SH Soft-Cap Regularization
Softly penalizes spherical harmonics coefficients $c$ whose magnitude exceeds a cap $c_{\max}$ using $\mathcal{L}_{\mathrm{SH}} = \mathbb {E}\left [ \left ( \operatorname {softplus}\left (\frac {|c|-c_{\max }}{\tau _{\mathrm {SH}}}\right )\tau _{\mathrm {SH}} \right )^p \right ]$ to avoid unstable appearance [S2].

### Triplane Regularization
Applies Total Variation (TV) regularization to triplane features during diffusion model training to simplify the data manifold and remove spurious high-frequency information [S6].

### Anatomy-Aware Regularization
Combines sparsity ($\mathcal{L}_{sparse}$) and Total Variation ($\mathcal{L}_{TV}$) penalties on density fields for medical imaging, with weights $\lambda_1 = 10^{-4}$ and $\lambda_2 = 10^{-5}$ [S7, unofficial].

### Regularization Terms
Includes shading underlying geometry, randomly dropping out texture, smoothing surface normals, and coarse-to-fine fitting to improve reconstruction stability [S8].

### Kinematic and Behavioral Regularization
Applies penalties for high yaw angular speed ($>\pi$ rad/s), L2 regularization on joint angles towards a default pose, and walking rewards to encourage specific velocities (0.3 m/s) in robot simulation [S9].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Prevents overfitting, stabilizes training, improves generalization, and enforces physical plausibility (e.g., compact Gaussians, stable SH coefficients) [S2, S5][S7, unofficial].
*   **Limitations:** Requires careful tuning of hyperparameters ($\lambda$) to balance with data fidelity [S1, unofficial]. Incorrectly applied terms (e.g., without density correction) may provide no gradient signal [S7, unofficial].
*   **When to Use:** When training is unstable, overfitting occurs, or physical constraints (e.g., scale limits, rotation smoothness) are required [S2, S5].
*   **When Not to Use:** When the regularization term conflicts with the data fidelity term [S7, unofficial].

## Background
Model regularization originates from general neural network training and is applied to differentiable volume rendering to handle sparse views and noise [S3][S7, unofficial]. The introduction of 3D Gaussian Splatting brought new regularization needs, such as controlling Gaussian scale and rotation to prevent degenerate shapes [S2, S4]. It is used in medical imaging for anatomy-aware density constraints [S7, unofficial], in diffusion-based triplane generation to simplify data manifolds [S6], and in robot sim2real transfer to encourage stable kinematic behavior [S9].

## Sources
[S1] bennyguo/instant-nsr-pl, https://github.com/bennyguo/instant-nsr-pl, fetched 2026-10-27 (unofficial)
[S2] GlobalSplat: Efficient Feed-Forward 3D Gaussian Splatting via Global Scene Tokens, https://doi.org/10.1007/978-3-032-37595-7_10, fetched 2026-10-29
[S3] Recursive-NeRF: An Efficient and Dynamically Growing NeRF, https://doi.org/10.1109/tvcg.2022.3204608, fetched 2026-10-26
[S4] Octree-GS: Towards Consistent Real-time Rendering with LOD-Structured 3D Gaussians, https://doi.org/10.1109/tpami.2025.3568201, fetched 2026-10-27
[S5] DART-3DGS: Distance-Aware Replication and Age-Gated Densification for 3D Gaussian Splatting, https://europepmc.org/article/PMC/PMC13705904, fetched 2026-10-27
[S6] 3D Neural Field Generation Using Triplane Diffusion, https://doi.org/10.1109/cvpr52729.2023.02000, fetched 2026-10-26
[S7] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
[S8] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30
[S9] NeRF2Real: Sim2real Transfer of Vision-guided Bipedal Motion Skills using Neural Radiance Fields, https://doi.org/10.1109/icra48891.2023.10161544, fetched 2026-10-29
