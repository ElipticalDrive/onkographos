# Loss Function Configuration

Also called: L2 Loss Optimization, Loss Function Simplification, Loss Weighting Scheme, Loss function parameter configuration, Removing Repulsion Loss, Total Training Loss, Training Loss Weights, w/o Lrep

## Overview
Loss Function Configuration specifies the composition, weighting, and parameterization of the objective function used to optimize radiance fields and related 3D representations [G]. It balances pixel-wise fidelity, perceptual quality, geometric consistency, and regularization constraints to prevent artifacts such as sphere clumping [S3] or ambiguous scene decomposition [S10]. It sets itself apart from sibling methods by focusing on the selection and tuning of loss terms (e.g., replacing SSIM with L2, removing repulsion terms, or adjusting weights for specific stages) rather than deriving new loss metrics or defining the overall training schedule [S4][S3].

## How it works
The method configures the total loss $\mathcal{L}$ as a weighted sum of individual loss components, where the specific terms, weights, and parameters depend on the representation and optimization stage [G].

### Inputs and Outputs
- **Inputs**: Rendered image $\hat{I}$, ground-truth image $I$, predicted normals $\hat{N}$, ground-truth normals $N$, depth maps, scene masks, optimization iteration count $t$, and a configuration dictionary containing weights and flags [G].
- **Outputs**: Scalar loss value $\mathcal{L}$ and its gradient $\nabla_{\theta} \mathcal{L}$ with respect to the scene parameters $\theta$ [G].

### Data Structures
The loss configuration is stored as a dictionary or struct containing active loss term flags, scalar weights, stage identifiers, and hybrid gradient mode selectors [G].

### Formulas and Parameters
The general form is:
$$ \mathcal{L} = \sum_{i} w_i \mathcal{L}_i $$

**1. Appearance Loss Configuration (RT-Splatting) [S1, unofficial]**
For joint reflection-transmission modeling, the appearance loss $\mathcal{L}_{\text{img}}$ combines L1, D-SSIM, and Perceptual losses [S1, unofficial]:
$$ \mathcal{L}_{\text{img}} = (1 - \lambda) \mathcal{L}_1 + \lambda \mathcal{L}_{\text{D-SSIM}} + \lambda_{\text{perc}} \mathcal{L}_{\text{perc}} $$
- $\lambda$ (D-SSIM weight): 0.2 [S1, unofficial].
- $\lambda_{\text{perc}}$ (Perceptual weight): 0.01 [S1, unofficial].
- $\mathcal{L}_{\text{perc}}$ is the Learned Perceptual Image Patch Similarity (LPIPS) loss from EnvGS [S1, unofficial].

**2. Total Loss with Regularization (RT-Splatting) [S1, unofficial]**
The total loss includes normal consistency $\mathcal{L}_n$ and transparent mask regularization $\mathcal{L}_{\text{mask}}$ [S1, unofficial]:
$$ \mathcal{L} = \mathcal{L}_{\text{img}} + \lambda_n \mathcal{L}_n + \lambda_{\text{mask}} \mathcal{L}_{\text{mask}} $$
- $\lambda_n$ (Normal weight): 0.05 [S1, unofficial].
- $\lambda_{\text{mask}}$ (Mask weight): 0.01 [S1, unofficial].

**3. Simplified L2 Loss (Mip-Splatting) [S4]**
Standard 3DGS uses SSIM (0.8) and L1 (0.2) [S4]. Mip-Splatting simplifies this to a single L2 loss for optimization [S4].
- Performance on Mip-NeRF 360: L1 PSNR 28.57, SSIM 28.34, L1+SSIM 28.57, L2 28.57, L2+SSIM 27.17 [S4].

**4. Coarse-to-Fine Weighting (Neural Deformable Voxel Grid) [S2]**
Weights change between coarse and fine stages [S2]:
$$ \mathcal{L} = \mathcal{L}_{\text{photo}} + w_{ptc} \mathcal{L}_{\text{ptc}} + w_{bg} \mathcal{L}_{\text{bg}} + w_{d\_norm} \mathcal{L}_{d\_norm} + w_{d\_tv} \mathcal{L}_{d\_tv} $$
- **Coarse Stage**: $w_{ptc}=0.1, w_{bg}=0.01, w_{d\_norm}=0.1, w_{d\_tv}=1$ [S2].
- **Fine Stage**: $w_{ptc}=0.01, w_{bg}=0.001, w_{d\_norm}=0.01, w_{d\_tv}=1$ [S2].
- **Large Motion Scenes** ('Hell Warrior', 'Jumping Jacks', 'T-Rex'): $w_{d\_norm}$ reduced to 0.01 (coarse) and 0.001 (fine) [S2].

**5. Defocus Blur Configuration (Diffraction-Engineered Holography) [S5]**
Uses MSE loss (MS-SSIM was tried but caused defects) [S5].
- Number of varifocal images: 21 (1 pixel larger than max blur diameter of 15) [S5].
- $\gamma$ (focus penalty): 40 [S5].
- $\beta$ (in-focus weight): 20 (compensates for 20 out-of-focus vs 1 in-focus image) [S5].

**6. Hybrid Gradients (Differentiable Rendering) [S6]**
Switches derivative calculation strategies based on iteration count [S6].
- First 75% iterations: RGBXY derivatives [S6].
- Last 25% iterations: Standard derivatives [S6].

**7. Offset Regularization (StyleRF-VolVis) [S9]**
$$ \mathcal{L}_{\text{offset}} = \lambda_\delta \sum \| \delta \|^2 $$
- $\lambda_\delta$: 0.1 [S9].

**8. Shape Part Addition (Editing Conditional Radiance Fields) [S8]**
$$ \mathcal{L}_{\text{add}} = \sum_{r \in y_f} \| \hat{C}(r, z(s), z(c)) - c_f \|^2 + \sum_{r \in y_b} \| \hat{C}(r, z(s), z(c)) - c_b \|^2 + \lambda_{\text{reg}} \mathcal{L}_{\text{reg}} $$
- $\lambda_{\text{reg}}$: 10 [S8].
- Optimized using Adam with learning rate $10^{-2}$ [S8].

**9. Color Palette Sparsity (LAENeRF) [S7]**
$$ \mathcal{L}_{\text{sp}} = \frac{\sum_{i=1}^{N_{\hat{P}}} \hat{w}_i}{\sum_{i=1}^{N_{\hat{P}}} \hat{w}_i^2} - 1 $$
- $\hat{w}_i$: Per-palette weight [S7].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_total_loss(rendered, gt, normals, gt_normals, stage, iteration, total_iterations, config):
    # Standard mathematical operations (self-contained)
    def mse(a, b): return sum((a - b)**2) / len(a)
    def l1(a, b): return sum(abs(a - b)) / len(a)
    # SSIM computation is a standard perceptual metric; exact implementation varies by library [G].
    def ssim(a, b): return 0.0
    # LPIPS computation is a standard perceptual metric; exact implementation varies by library [G].
    def lpips(a, b): return 0.0
    def tv(x): return sum(abs(x[i+1] - x[i]) for i in range(len(x)-1)) / len(x)
    def mask_reg(r): return sum(r) / len(r)
    def offset_reg(o): return sum(o**2) / len(o)
    def entropy_loss(s, d): return sum(s*log(s+1e-8) + d*log(d+1e-8)) / len(s)
    def shape_addition_loss(r, g, fg, bg, zs, zc):
        fg_loss = sum((r[i]-g[i])**2 for i in fg) / len(fg)
        bg_loss = sum((r[i]-g[i])**2 for i in bg) / len(bg)
        return fg_loss + bg_loss

    total_loss = 0.0

    # 1. Appearance Loss Configuration (RT-Splatting)
    if config.get('loss_type') == 'l2':
        total_loss += config.get('w_photo', 1.0) * mse(rendered, gt)
    elif config.get('loss_type') == 'rt_splatting':
        l_img = (1 - config['lambda']) * l1(rendered, gt) + config['lambda'] * ssim(rendered, gt) + config['lambda_perc'] * lpips(rendered, gt)
        total_loss += config.get('w_photo', 1.0) * l_img

    # 2. Coarse-to-Fine Weighting (Neural Deformable Voxel Grid)
    if stage == 'coarse':
        w_ptc, w_bg, w_d_norm, w_d_tv = 0.1, 0.01, 0.1, 1.0
    else:
        w_ptc, w_bg, w_d_norm, w_d_tv = 0.01, 0.001, 0.01, 1.0

    if config.get('large_motion'):
        w_d_norm *= 0.1

    total_loss += w_ptc * lpips(rendered, gt)
    total_loss += w_bg * mask_reg(rendered)
    total_loss += w_d_norm * l1(normals, gt_normals)
    total_loss += w_d_tv * tv(normals)

    # 3. Normal Consistency (RT-Splatting)
    if config.get('use_normal_consistency'):
        total_loss += config.get('lambda_n', 0.05) * l1(normals, gt_normals)

    # 4. Transparent Mask Regularization (RT-Splatting)
    if config.get('use_mask_reg'):
        total_loss += config.get('lambda_mask', 0.01) * mask_reg(rendered)

    # 5. Hybrid Gradients Switch (Differentiable Rendering)
    # Controls gradient computation strategy, not the loss value directly.
    use_rgbxy_derivatives = iteration < total_iterations * 0.75

    # 6. Offset Regularization (StyleRF-VolVis)
    if config.get('use_offset_reg'):
        total_loss += config.get('lambda_delta', 0.1) * offset_reg(config.get('offsets', []))

    # 7. Shape Part Addition (Editing Conditional Radiance Fields)
    if config.get('mode') == 'shape_addition':
        total_loss += shape_addition_loss(rendered, gt, config.get('fg_mask'), config.get('bg_mask'), config.get('z_s'), config.get('z_c'))

    # 8. Entropy Loss (Multi-Level Scene Graphs)
    if config.get('use_entropy'):
        total_loss += entropy_loss(config.get('static_radiance'), config.get('dynamic_radiance'))

    return total_loss
```

### Edge Cases and Pitfalls
- **Removing Repulsion Loss**: In sphere-guided training, removing the repulsion loss ($L_{rep}$) causes spheres to clump together instead of covering the object, leading to poor reconstructions [S3].
- **Offset Regularization Strength**: If $\lambda_\delta = 0$, the model over-relies on offsets and fails to predict correctly. If $\lambda_\delta$ is too large, it over-relies on palette colors, reducing accuracy [S9].
- **MS-SSIM Defects**: Using MS-SSIM instead of MSE for defocus-blur optimization leads to unclear effects and rendering defects [S5].
- **Hybrid Gradient Failure**: When initial and target shapes are already well-aligned, RGBXY derivatives (based on approximated optimal transport) may lead to inaccurate matching, making them less effective in late stages [S6].
- **Ambiguous Separation**: Without entropy loss ($L_{entr}$), the separation between static and dynamic radiance becomes ambiguous [S10].

## Subtopics

### [Two-Stage Photometric and Perceptual Training Strategy](9931-two-stage-photometric-and-perceptual-training-strategy.md)
A two-stage optimization procedure for feed-forward neural radiance fields (specifically SplatVoxel) that decouples the learning of geometric density and high-level semantic features to improve multi-view consistency and reduce aliasing. It sets itself apart from joint optimization methods by pre-training the multi-view transformer backbone on photometric loss before jointly fine-tuning it with a voxel transformer, using a combined Mean Squared Error (MSE) and Learned Perceptual Image Patch Similarity (LPIPS) loss.

### [Overall Training Objective](13444-overall-training-objective.md)
The Overall Training Objective defines the composite loss function used to optimize radiance fields by balancing pixel-wise fidelity, perceptual quality, and adversarial constraints. It addresses the ill-posed nature of inverse rendering by combining multiple metrics to supervise optimization, addressing the problem of generating high-fidelity, visually consistent rendered images.

### [Sky Loss](14229-sky-loss.md)
Sky Loss is a regularization term used in differentiable volume rendering to prevent the invalid allocation of sparse voxels in unbounded free space. It isolates the sky region and enforces maximum global ray transmittance, ensuring that background color generation is routed exclusively through a 2D environment map rather than learned 3D primitives. It differs from standard photometric losses by targeting the transmittance or accumulated weight field specifically in sky-masked pixels to suppress background noise.

### [Skinning Weights Weak Supervision](16251-skinning-weights-weak-supervision.md)
This method regularizes the skinning weights of 3D Gaussians by supervising them with ground-truth skinning weights from the SMPL parametric human model. It addresses the problem that training on a limited amount of gestures typically yields skinning weights that do not generalize well to novel poses. Unlike sibling methods that optimize photometric or perceptual image fidelity, this approach focuses specifically on the geometric consistency of deformation weights [G].

### Hybrid Gradients
A strategy combining RGBXY derivatives and standard derivatives to leverage global matching in early stages and precise local alignment in late stages [S6]. It uses RGBXY derivatives for the first 75% of optimization iterations and switches to standard derivatives for the last 25% [S6]. A pitfall is that when initial and target shapes are already aligned very well, the approximated optimal transport method may lead to inaccurate matching, making RGBXY derivatives less effective [S6].

### Color Palette Sparsity Loss
A loss metric adopted from PaletteNeRF to measure the sparsity of the learned color palette $\hat{P}$ [S7]. The formula is $\mathcal{L}_{\text{sp}} = \frac{\sum \hat{w}_i}{\sum \hat{w}_i^2} - 1$, where $\hat{w}_i$ is the per-palette weight [S7].

### Shape Part Addition Loss
Loss function for adding a local part to a shape instance, fitting the network to a composite image of the original and a copied region from another instance [S8]. The user selects a view, copies a local region by scribbling, and pastes it [S8]. The loss is optimized using Adam with learning rate $10^{-2}$ and regularization weight $\lambda_{\text{reg}}=10$ [S8].

### Offset Regularization
Regularization for offset loss with strength $\lambda_\delta$ (typical value 0.1) [S9]. If $\lambda_\delta=0$, the model fails by over-relying on offsets; if too large, it over-relies on palette colors [S9].

### Loss Term Configuration
Configures the inclusion of specific terms like entropy loss ($L_{entr}$) to encourage static and dynamic radiance separation, improving object renderings and scene decomposition [S10].

## Operating characteristics
- **Time Complexity**: Depends on the number of loss terms and their computational cost (e.g., SSIM is more expensive than L1) [G]. Hybrid gradients add overhead in early stages due to optimal transport calculations [S6].
- **Memory Complexity**: Minimal additional memory for loss configuration parameters [G]. Storing intermediate gradients for multiple loss terms may increase VRAM usage [S1, unofficial][S6].
- **Measured Performance**: L2 loss achieves PSNR 28.57 on Mip-NeRF 360, comparable to L1+SSIM (28.57) but simpler to configure [S4].
- **Scaling**: Coarse-to-fine weighting allows faster convergence in early stages (coarse) and higher fidelity in later stages (fine) [S2].
- **Strengths**: Simplifies optimization (L2) [S4], prevents artifacts (repulsion, mask regularization) [S3][S1, unofficial], improves multi-view consistency (two-stage) [S1, unofficial].
- **Limitations**: Sensitive to weight tuning (e.g., $\lambda_\delta$) [S9]. Some configurations (MS-SSIM) can introduce defects [S5].

## Background
Loss function configuration has evolved from simple L1/L2 reconstruction losses to complex multi-term objectives incorporating perceptual metrics (SSIM, LPIPS), geometric constraints (normals, depth), and regularization (TV, entropy) [S1, unofficial][S2][S3][S10]. Early 3DGS used SSIM (0.8) and L1 (0.2) [S4]. Recent works like RT-Splatting and Neural Deformable Voxel Grids introduce stage-specific weights and specialized terms for transparency and deformation [S1, unofficial][S2]. The removal of repulsion loss in sphere-guided training highlighted the importance of geometric regularization [S3].

## Sources
[S1] RT-Splatting: Joint Reflection-Transmission Modeling with Gaussian Splatting, https://github.com/WoojunePark/splat_papers/issues/71, fetched 2026-10-27 (unofficial)
[S2] Neural Deformable Voxel Grid for Fast Optimization of Dynamic View Synthesis, https://doi.org/10.1007/978-3-031-26319-4_27, fetched 2026-10-26
[S3] Sphere-Guided Training of Neural Implicit Surfaces, http://arxiv.org/abs/2209.15511v2, fetched 2026-10-27
[S4] Mipmap-GS: Let Gaussians Deform with Scale-Specific Mipmap for Anti-Aliasing Rendering, https://doi.org/10.1109/3dv66043.2025.00091, fetched 2026-10-27
[S5] Diffraction-engineered holography: Beyond the depth representation limit of holographic displays, https://www.nature.com/articles/s41467-022-33728-5, fetched 2026-10-29
[S6] Differentiable Rendering Using RGBXY Derivatives and Optimal Transport, https://doi.org/10.1145/3550454.3555479, fetched 2026-10-27
[S7] LAENeRF: Local Appearance Editing for Neural Radiance Fields, https://doi.org/10.1109/cvpr52733.2024.00475, fetched 2026-10-26
[S8] Editing Conditional Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00572, fetched 2026-10-26
[S9] StyleRF-VolVis: Style Transfer of Neural Radiance Fields for Expressive Volume Visualization., https://doi.org/10.1109/tvcg.2024.3456342, fetched 2026-10-26
[S10] Multi-Level Neural Scene Graphs for Dynamic Urban Environments, https://doi.org/10.1109/cvpr52733.2024.01996, fetched 2026-10-29
