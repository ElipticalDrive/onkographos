# Model Regularization

Also called: Residual Rotation Regularization, Rotation Regularization

## Overview
Model regularization applies additional constraints during the optimization of radiance fields to improve reconstruction quality, stability, and generalization [S8]. It addresses the problem of overfitting to training data, unstable appearance coefficients, or physically implausible deformations by penalizing specific model parameters or outputs [S2, S5]. It differs from sibling methods like [Output Noise Regularization](928-output-noise-regularization.md) or [Masked Opacity Regularization](11046-masked-opacity-regularization.md) by targeting the internal model structure (e.g., rotation residuals, scale bounds, or feature manifolds) rather than just the output noise or opacity masks [S2, S5].

## How it works
Model regularization is implemented as a set of auxiliary loss terms added to the primary rendering loss [S1, unofficial][S8]. The specific terms depend on the radiance field representation (e.g., Gaussian Splatting, NeRF, Triplanes) and the desired constraint (e.g., compactness, stability, sparsity) [S2, S5][S7, unofficial].

### Inputs and Outputs
- **Inputs**: Model parameters (e.g., Gaussian scales, rotation residuals, spherical harmonics coefficients, grid features), hyperparameters (e.g., caps, weights, thresholds), and optionally ground-truth data or auxiliary networks [S2, S3, S5][S7, unofficial][S8].
- **Outputs**: A scalar regularization loss value (or dictionary of losses) to be summed with the primary loss [S1, unofficial].

### Data Structures
The regularization terms operate on the same data structures as the primary model:
- **Gaussian Splatting**: Scales $s_n$, rotation residuals $\mathbf{r}_n$, spherical harmonics coefficients $c$ [S2].
- **NeRF/Grid**: Density/uncertainty predictions $\delta_{c_i}$, feature planes [S3, S6][S7, unofficial].
- **Triplanes**: Feature tensor values [S6].

### Steps
1. Compute the primary rendering loss (e.g., photometric or perceptual loss) [S7, unofficial][S8].
2. Call the model's regularization routine to obtain a dictionary of regularization losses [S1, unofficial].
3. Iterate over each name-value pair in the regularization losses [S1, unofficial].
4. Log the loss, multiply the value by the corresponding lambda from the configuration, and add it to the total loss [S1, unofficial].
5. Optimize model parameters using gradient descent (e.g., Adam) [S7, unofficial].

### Formulas
The specific formulas vary by variant. Common examples include:

**Rotation Regularization (Gaussian Splatting)**: Penalizes raw residual 6D rotations predicted by the decoder to prevent instability [S2].
$$ \mathcal{L}_{\mathrm{rot}} = \frac{1}{N}\sum_{n=1}^{N}\|\mathbf{r}_n\|_2^2 $$
where $\mathbf{r}_n$ is the residual rotation for the $n$-th Gaussian [S2].

**Scale Regularization (Gaussian Splatting)**: Penalizes scales that exceed a predefined maximum $s_{\max}$ [S2].
$$ \mathcal{L}_{\mathrm{scale}} = \frac{1}{N}\sum_{n=1}^{N} \max (\log s_n - \log s_{\max },0)^2 $$
where $s_n$ is the scale parameter for the $n$-th Gaussian [S2].

**SH Soft-Cap Regularization (Gaussian Splatting)**: Softly penalizes spherical harmonics coefficients $c$ whose magnitude exceeds a cap $c_{\max}$ [S2].
$$ \mathcal{L}_{\mathrm{SH}} = \mathbb {E}\left [ \left ( \operatorname {softplus}\left (\frac {|c|-c_{\max }}{\tau _{\mathrm {SH}}}\right )\tau _{\mathrm {SH}} \right )^p \right ] $$
where $\tau_{\mathrm{SH}}$ is a temperature parameter and $p$ is an exponent (typically 2) [S2].

**Compactness Regularization (Gaussian Splatting)**: Encourages compact Gaussians by penalizing volume and opacity [S5]. Adopted from 3D-GS-MCMC [S5].

**Uncertainty Regularization (NeRF)**: Encourages uncertainty predictions $\delta_{c_i}$ to be close to zero to prevent blowing up [S3].
$$ \mathcal{L}_0 = \sum_{r \in \mathcal{R}} \sum_{i=1}^N \max(\delta_{c_i}, 0) $$
where $\delta_{c_i}$ is the predicted uncertainty for query coordinate $c_i$ on ray $r$ [S3].

**Anatomy-Aware Regularization (TensoRF/NeRF)**: Combines sparsity and total variation (TV) penalties on density components [S7, unofficial].
$$ \mathcal{L} = \mathcal{L}_{\mathrm{photo}} + \lambda_1 \mathcal{L}_{\mathrm{sparse}} + \lambda_2 \mathcal{L}_{\mathrm{TV}} $$
where $\mathcal{L}_{\mathrm{photo}} = \mathrm{MSE}(\hat{I}, I)$, $\mathcal{L}_{\mathrm{sparse}}$ is an $\ell_1$ penalty on tensorial density components, and $\mathcal{L}_{\mathrm{TV}}$ is a total variation penalty [S7, unofficial].
Parameters: $\lambda_1 = 1 \times 10^{-4}$, $\lambda_2 = 1 \times 10^{-5}$ [S7, unofficial].

**Triplane Regularization**: Total variation (TV) regularization on feature planes to simplify the data manifold for diffusion models [S6].

### Parameters
- **Rotation Regularization**: None (quadratic penalty) [S2].
- **Scale Regularization**: $s_{\max}$ (predefined maximum scale) [S2].
- **SH Soft-Cap**: $c_{\max}$ (cap for SH coefficient magnitude), $\tau_{\mathrm{SH}}$ (temperature) [S2].
- **Uncertainty Regularization**: $\alpha_1 = 1.0$, $\alpha_2 = 0.01$ (weights for uncertainty loss) [S3].
- **Anatomy-Aware**: $\lambda_1 = 1 \times 10^{-4}$, $\lambda_2 = 1 \times 10^{-5}$ [S7, unofficial].

### Edge Cases and Pitfalls
- **Gradient Flow**: In anatomy-aware regularization, if the density parameterization correction ($\Delta=0$) is not applied, neither the sparsity nor TV regularization terms receive a meaningful gradient signal because density is zero [S7, unofficial].
- **Unstable Coefficients**: Without SH soft-cap regularization, appearance coefficients can become unstable [S2].
- **Blowing Up**: Without uncertainty regularization, uncertainty predictions can blow up [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def softplus(x):
    return math.log(1.0 + math.exp(x))

def compute_model_regularization_loss(model, config):
    """
    Computes model regularization losses based on the model type and configuration.
    """
    losses = {}
    
    if model.type == "gaussian_splatting":
        # Rotation Regularization: L_rot = (1/N) * sum(||r_n||_2^2)
        r_n = model.rotation_residuals
        n = len(r_n)
        losses['rot'] = sum(sum(r**2 for r in rn) for rn in r_n) / n
        
        # Scale Regularization: L_scale = (1/N) * sum(max(log(s_n) - log(s_max), 0)^2)
        s_n = model.scales
        s_max = config.scale_max
        log_s_max = math.log(s_max)
        scale_terms = [max(math.log(max(s, 1e-8)) - log_s_max, 0)**2 for s in s_n]
        losses['scale'] = sum(scale_terms) / len(scale_terms)
        
        # SH Soft-Cap Regularization: L_SH = E[(softplus((|c| - c_max)/tau_SH) * tau_SH)^p]
        c = model.sh_coefficients
        c_max = config.sh_cap
        tau_SH = config.sh_tau
        p = 2
        sh_terms = []
        for coeff_set in c:
            for coeff in coeff_set:
                abs_c = math.sqrt(sum(x**2 for x in coeff))
                val = softplus((abs_c - c_max) / tau_SH) * tau_SH
                sh_terms.append(val**p)
        losses['sh'] = sum(sh_terms) / len(sh_terms)
        
    elif model.type == "nerf":
        # Uncertainty Regularization: L_0 = sum_{r} sum_{i} max(delta_ci, 0)
        delta_ci = model.uncertainty_predictions
        losses['uncertainty'] = sum(max(d, 0) for row in delta_ci for d in row)
        
    elif model.type == "tensorf":
        # L_sparse: L1 penalty on tensorial density components
        density_components = model.density_tensors
        losses['sparse'] = sum(abs(d) for d in density_components)
        
        # L_TV: Total variation penalty (simplified 1D differences)
        density_field = model.density_field
        D = len(density_field)
        tv_sum = 0.0
        for i in range(D-1):
            for j in range(D):
                for k in range(D):
                    tv_sum += abs(density_field[i+1][j][k] - density_field[i][j][k])
        for i in range(D):
            for j in range(D-1):
                for k in range(D):
                    tv_sum += abs(density_field[i][j+1][k] - density_field[i][j][k])
        for i in range(D):
            for j in range(D):
                for k in range(D-1):
                    tv_sum += abs(density_field[i][j][k+1] - density_field[i][j][k])
        losses['tv'] = tv_sum
        
    return losses

def compute_total_loss(model, config, primary_loss):
    """
    Aggregates primary loss with weighted regularization losses per [S1, unofficial].
    """
    reg_losses = compute_model_regularization_loss(model, config)
    total_loss = primary_loss
    for name, value in reg_losses.items():
        lambda_val = config.system.loss.get(f"lambda_{name}", 0.0)
        total_loss += value * lambda_val
    return total_loss
```

## Subtopics

### [L1 Norm Regularization for Transfer Functions](7273-l1-norm-regularization-for-transfer-functions.md)
L1 Norm Regularization for Transfer Functions applies an L1 penalty to the opacity and color parameters of a transfer function to avoid unnecessary complexity when a simpler transfer function yields a similar result. It addresses the problem where optimization algorithms converge to complex transfer functions with multiple opacity peaks and redundant color mappings that are difficult for users to interpret.

### [Neural Latent Regularization](10334-neural-latent-regularization.md)
Neural Latent Regularization is a technique that uses a small auxiliary neural network to reconstruct grid features from canonical coordinates and timestamps, preventing overfitting of the radiance field without affecting inference speed. It distinguishes itself from sibling methods like L1 Norm Regularization for Transfer Functions by regularizing the grid feature representation itself rather than the transfer function or output colors.

### [L1 Regularization on Residual Grids](11655-l1-regularization-on-residual-grids.md)
This method applies L1 regularization to residual grids ($R_t$) during the optimization of dynamic radiance fields to enforce temporal continuity and minimize the magnitude of temporal changes. It is a core component of the JointRF training objective, distinguishing itself from static regularization by explicitly targeting the temporal residual structure to facilitate compression. Builds on [Model Regularization](2912-model-regularization.md).

### [Component Ablation Diagnostics](14949-component-ablation-diagnostics.md)
Component ablation diagnostics systematically removes or modifies individual components, loss terms, or architectural choices within a differentiable volume rendering or radiance-field optimization pipeline to isolate their contribution to overall performance. It distinguishes itself from general regularization by focusing on empirical post-hoc or in-training analysis of discrete model parts rather than imposing continuous constraints on the latent space. It builds on [Model Regularization](2912-model-regularization.md) by providing the quantitative evidence required to justify specific architectural or loss-function design choices.

### [MLP Output Regularization](16242-mlp-output-regularization.md)
MLP Output Regularization applies specific loss terms to the outputs of a neural network (typically a scene manipulator or deformation field) to enforce physical plausibility or stability. It solves the problem of unrealistic deformations or artifacts by constraining translation residuals, rotation residuals, and ambient occlusion factors. It differs from general model regularization by targeting the semantic meaning of the output vectors rather than the network weights directly [G].

### Zero Regularization Loss
Formula: $\sigma_0 = \sum_{r \in \sigma} \sum_{i=1}^N \max(\delta_{c_i}, 0)$ encourages $\delta_i$ to be as close to zero as possible to prevent blowing up [S3].

### Scaffold-GS Volume Regularization
Formula: Volume regularization loss: $L_{vol} = \sum_{i=1}^N \text{Prod}(s_i)$, weighted at 0.01 [S4].

### Compactness Regularizer
Definition: A training detail adopted from 3D-GS-MCMC [9] that adds a compactness regularizer based on volume and opacity to the loss function [S5]. Number: Adding the regularizer to the full model (Ours without Reg → Ours) raises PSNR by 0.05 dB (to 27.80) and reduces final Gaussian count by 2.5% (3.23M to 3.15M) [S5]. The regularizer improves SSIM by 0.001 but worsens LPIPS by only 0.001 (0.203 to 0.204) [S5].

### SH Soft-Cap Regularization
Definition: A regularization term to avoid unstable appearance coefficients by softly penalizing spherical harmonics coefficients whose magnitude exceeds a prescribed cap [S2]. Formula: Compute SH loss: $L_{SH} = \mathbb {E}\left [ \left ( \operatorname {softplus}\left (\frac {|c|-c_{\max }}{\tau _{\mathrm {SH}}}\right )\tau _{\mathrm {SH}} \right )^p \right ]$ [S2]. Parameter: $c_{\max}$: Prescribed cap for SH coefficient magnitude [S2]. Parameter: $\tau_{\mathrm{SH}}$: Temperature parameter for the softplus function [S2].

### Triplane Regularization
Definition: Regularization applied to triplane features during optimization to simplify the data manifold for the diffusion model, ensuring feature planes do not contain spurious high-frequency information and discouraging outlier values [S6].

### Anatomy-Aware Regularization
Formula: Total loss $L = L_{photo} + \lambda_1 L_{sparse} + \lambda_2 L_{TV}$ [S7, unofficial]. Parameter: $L_{photo}$: MSE($\hat{I}, I$) [S7, unofficial]. Parameter: $\lambda_1$ (sparse weight): $1 \times 10^{-4}$ [S7, unofficial]. Parameter: $\lambda_2$ (TV weight): $1 \times 10^{-5}$ [S7, unofficial]. Pitfall: Without $\Delta=0$ correction, neither regularization term receives meaningful gradient signal because density is zero [S7, unofficial].

### Regularization Terms
Definition: Additional constraints applied during training to improve reconstruction quality and stability [S8]. Step: Shade the underlying geometry during training [S8]. Step: Randomly drop out texture during training [S8]. Step: Smooth the normals of the surface [S8]. Step: Fit the model in a coarse-to-fine fashion, capturing overall structure first and fine-grained details later [S8].

### Kinematic and Behavioral Regularization
Step: Apply a constant penalty whenever the robot’s yaw angular speed is larger than $\pi$ rad s$^{-1}$ to encourage the robot to turn slowly [S9]. Step: Apply L2 regularization on joint angles towards a default standing pose [S9]. Step: Apply a walking reward encouraging the average of feet velocities in the robot’s forward direction to be 0.3 m s$^{-1}$ [S9]. Parameter: Yaw angular speed threshold: $\pi$ rad s$^{-1}$ [S9]. Parameter: Target feet velocity: 0.3 m s$^{-1}$ [S9].

## Operating characteristics
- **Time Complexity**: Adds minimal overhead to the forward pass, as regularization terms are typically simple aggregations (sums, means) of model parameters [S2, S3][S7, unofficial].
- **Memory Complexity**: Negligible additional memory, as it operates on existing model parameters [S2, S3][S7, unofficial].
- **Measured Performance**: Compactness Regularizer raises PSNR by 0.05 dB and reduces Gaussian count by 2.5% [S5]. Anatomy-Aware Regularization converges in ~8 minutes per patient on an NVIDIA T4 GPU [S7, unofficial].
- **Strengths**: Improves reconstruction quality, stability, and generalization; prevents overfitting; enforces physical plausibility [S2, S5][S7, unofficial][S8].
- **Limitations**: Requires careful tuning of hyperparameters (e.g., weights, caps); some terms may not provide gradient signals if not properly integrated (e.g., anatomy-aware without $\Delta=0$ correction) [S7, unofficial].
- **When to Use**: When overfitting is observed, when model parameters become unstable, or when physical plausibility is required [S2, S5][S7, unofficial][S8].
- **When Not to Use**: When computational resources are extremely limited and the primary loss is sufficient, or when the regularization terms do not align with the data distribution [S2, S3][S7, unofficial].

## Background
Model regularization applies additional constraints during the optimization of radiance fields to improve reconstruction quality, stability, and generalization [S8]. In the context of radiance fields, it has been applied to Gaussian Splatting (e.g., GlobalSplat, DART-3DGS), NeRF (e.g., Recursive-NeRF, Anatomy-Aware TensoRF), and Triplane-based methods (e.g., 3D Neural Field Generation) [S2, S3, S5, S6][S7, unofficial]. The specific techniques vary depending on the representation and the desired constraint [S2, S5][S7, unofficial].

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
