# Loss Function Configuration

Also called: L2 Loss Optimization, Loss Function Simplification, Loss Weighting Scheme, Loss function parameter configuration, Removing Repulsion Loss, Total Training Loss, Training Loss Weights, w/o Lrep

## Overview
Loss Function Configuration defines the specific composition, weighting, and parameterization of the objective function used to optimize radiance fields and related volumetric representations [G]. It configures the total training loss by selecting components from photometric, perceptual, geometric, and regularization families, assigning weights to each, and defining stage-specific schedules [S1][S2, S4]. It sets itself apart from sibling methods by focusing on the structural composition and weighting of loss terms rather than defining a single novel loss term [S1][S4].

## How it works
The method configures the total training loss $\mathcal{L}$ by selecting components from photometric, perceptual, geometric, and regularization families, assigning weights to each, and defining stage-specific schedules [S1][S2, S4].

### Inputs and Outputs
- **Inputs**: Rendered image $\hat{I}$, ground truth image $I$, predicted normals $\hat{N}$, ground truth normals $N$, transparent mask $M$, depth maps, scene geometry parameters (e.g., Gaussian positions, densities, colors), and optimization hyperparameters (learning rate, iteration count) [G].
- **Outputs**: Scalar loss value $\mathcal{L}$ and its gradients with respect to the scene parameters [G].

### Data Structures
The loss configuration is typically stored as a dictionary or struct containing:
- `loss_terms`: List of active loss functions (e.g., "L1", "D-SSIM", "Perceptual", "Normal", "Mask", "Sky", "Repulsion") [G].
- `weights`: Dictionary mapping term names to scalar weights (e.g., `{"L1": 0.8, "D-SSIM": 0.2}`) [G].
- `stages`: Optional list of stage definitions (e.g., "Coarse", "Fine") with distinct weight sets [G].
- `switch_points`: Iteration indices where loss components or weights change (e.g., switching from RGBXY to standard derivatives) [G].

### Formulas and Parameters
The total loss is a weighted sum of individual components [G]. Common configurations include:

1.  **Photometric and Perceptual Composition**:
    The appearance loss $\mathcal{L}_{\text{img}}$ often combines L1, D-SSIM, and perceptual losses [S1]:
    $$ \mathcal{L}_{\text{img}} = (1 - \lambda)\mathcal{L}_{1} + \lambda \mathcal{L}_{\text{D-SSIM}} + \lambda_{\text{perc}}\mathcal{L}_{\text{perc}} $$
    - $\mathcal{L}_{1}$: L1 reconstruction loss.
    - $\mathcal{L}_{\text{D-SSIM}}$: Differentiable SSIM loss.
    - $\mathcal{L}_{\text{perc}}$: Perceptual loss (e.g., from EnvGS) [S1].
    - $\lambda$: D-SSIM weight. Typical value: 0.2 [S1].
    - $\lambda_{\text{perc}}$: Perceptual loss weight. Typical value: 0.01 [S1].
    
    *Simplification*: Some methods simplify the standard 3DGS combination (SSIM 0.8, L1 0.2) to a single L2 loss for optimization [S4]. On Mip-NeRF 360, L2 loss achieves PSNR 28.57, comparable to L1+SSIM (28.57) and better than L2+SSIM (27.17) [S4]. MS-SSIM was tried but caused defects [S5].

2.  **Total Loss with Regularization**:
    For joint reflection-transmission models, the total loss includes normal consistency and mask regularization [S1]:
    $$ \mathcal{L} = \mathcal{L}_{\text{img}} + \lambda_{\text{n}}\mathcal{L}_{\text{n}} + \lambda_{\text{mask}}\mathcal{L}_{\text{mask}} $$
    - $\mathcal{L}_{\text{n}}$: Normal consistency loss.
    - $\mathcal{L}_{\text{mask}}$: Transparent mask regularization loss.
    - $\lambda_{\text{n}}$: Normal loss weight. Typical value: 0.05 [S1].
    - $\lambda_{\text{mask}}$: Mask loss weight. Typical value: 0.01 [S1].

3.  **Dynamic/Deformable Scene Loss**:
    For dynamic scenes, the loss includes photometric, perceptual, background, and deformation terms [S2]:
    $$ \mathcal{L} = \mathcal{L}_{\text{photo}} + w_{\text{ptc}} \cdot \mathcal{L}_{\text{ptc}} + w_{\text{bg}} \cdot \mathcal{L}_{\text{bg}} + w_{d\_norm} \cdot \mathcal{L}_{d\_norm} + w_{d\_tv} \cdot \mathcal{L}_{d\_tv} $$
    - $\mathcal{L}_{\text{photo}}$: Photometric loss.
    - $\mathcal{L}_{\text{ptc}}$: Perceptual loss.
    - $\mathcal{L}_{\text{bg}}$: Background blending loss.
    - $\mathcal{L}_{d\_norm}$: Deformation norm regularization.
    - $\mathcal{L}_{d\_tv}$: Total variation on deformation.
    
    **Stage-Specific Weights**:
    - **Coarse Stage**: $w_{\text{ptc}}=0.1$, $w_{\text{bg}}=0.01$, $w_{d\_norm}=0.1$, $w_{d\_tv}=1$ [S2].
    - **Fine Stage**: $w_{\text{ptc}}=0.01$, $w_{\text{bg}}=0.001$, $w_{d\_norm}=0.01$, $w_{d\_tv}=1$ [S2].
    - **Large Motion Adjustment**: For scenes like 'Hell Warrior', $w_{d\_norm}$ is reduced to 0.01 (coarse) and 0.001 (fine) [S2].

4.  **Defocus/Holography Loss**:
    For defocus-engineered holography, weights balance in-focus and out-of-focus images [S5]:
    - Number of varifocal images: 21 (1 pixel larger than max blur diameter of 15 pixels) [S5].
    - $\gamma$: Fixed to 40 to avoid simultaneous focusing at two planes [S5].
    - $\beta$: Set to 20 to weight in-focus images higher, compensating for the 20:1 ratio of out-of-focus to in-focus images [S5].

5.  **Hybrid Gradient Strategy**:
    Combines RGBXY derivatives and standard derivatives [S6]:
    - **First 75% iterations**: Use RGBXY derivatives (Eq. 15 in [S6]) for global matching.
    - **Last 25% iterations**: Switch to standard derivatives (Eq. 5 in [S6]) for precise local alignment.

6.  **Color Palette Sparsity**:
    Measures sparsity of learned color palette $\hat{P}$ [S7]:
    $$ \mathcal{L}_{\text{sp}} = \frac{\sum_{i=1}^{N_{\hat{P}}} \hat{w}_i}{\sum_{i=1}^{N_{\hat{P}}} \hat{w}_i^2} - 1 $$
    - $\hat{w}_i$: Per-palette weight.
    - $N_{\hat{P}}$: Number of palettes.

7.  **Shape Part Addition**:
    Optimizes network parameters to fit a composite image of original and copied region [S8]:
    - Construct composite image by copying local region from new instance to original view [S8].
    - Optimize $\mathcal{L}_{\text{add}} = \mathcal{L}_{\text{rec}} + \lambda_{\text{reg}} \cdot \mathcal{L}_{\text{reg}}$ using Adam (lr $10^{-2}$) [S8].
    - $\lambda_{\text{reg}}$: Regularization weight. Typical value: 10 [S8].

8.  **Offset Regularization**:
    Controls reliance on offsets vs. palette colors in PCN [S9]:
    - $\lambda_{\delta}$: Regularization strength. Typical value: 0.1 [S9].

9.  **Entropy Loss for Separation**:
    Encourages separation of static and dynamic radiance [S10]:
    - Without $\mathcal{L}_{\text{entr}}$, separation becomes ambiguous [S10].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_loss(rendered_image, gt_image, normals, gt_normals, mask, depth, 
                 params, iteration, total_iterations):
    """
    Computes the total loss based on configuration parameters and current iteration.
    """
    loss = 0.0
    
    # 1. Photometric and Perceptual Losses
    l1_loss = sum(abs(rendered_image - gt_image)) / rendered_image.numel()
    d_ssim_loss = 1.0 - structural_similarity(rendered_image, gt_image)
    
    perc_loss = 0.0
    if params.enable_perceptual:
        perc_loss = perceptual_loss(rendered_image, gt_image)
        
    lambda_d_ssim = params.lambda_d_ssim if params.lambda_d_ssim is not None else 0.2
    lambda_perc = params.lambda_perc if params.lambda_perc is not None else 0.01
    l_img = (1 - lambda_d_ssim) * l1_loss + lambda_d_ssim * d_ssim_loss + lambda_perc * perc_loss
    loss += l_img
    
    # Simplified L2 loss alternative (if configured)
    if params.loss_type == "L2":
        l2_loss = sum((rendered_image - gt_image)**2) / rendered_image.numel()
        loss = l2_loss 
    elif params.loss_type == "L2+SSIM":
        l2_loss = sum((rendered_image - gt_image)**2) / rendered_image.numel()
        loss = l2_loss + 0.2 * d_ssim_loss 
        
    # 2. Normal Consistency Loss
    if params.enable_normal:
        l_normal = sum(abs(normals - gt_normals)) / normals.numel()
        lambda_n = params.lambda_n if params.lambda_n is not None else 0.05
        loss += lambda_n * l_normal
        
    # 3. Mask Regularization
    if params.enable_mask:
        l_mask = transparent_mask_loss(rendered_image, mask)
        lambda_mask = params.lambda_mask if params.lambda_mask is not None else 0.01
        loss += lambda_mask * l_mask
        
    # 4. Dynamic Scene Losses (if applicable)
    if params.is_dynamic:
        if iteration < params.coarse_end_iter:
            w_ptc = 0.1
            w_bg = 0.01
            w_d_norm = 0.1
            w_d_tv = 1.0
        else:
            w_ptc = 0.01
            w_bg = 0.001
            w_d_norm = 0.01
            w_d_tv = 1.0
            
        if params.large_motion:
            w_d_norm *= 0.1 
            
        l_photo = sum((rendered_image - gt_image)**2) / rendered_image.numel()
        l_ptc = perceptual_loss(rendered_image, gt_image)
        l_bg = background_blending_loss(rendered_image, mask)
        l_d_norm = deformation_norm_loss(depth, params.deformation_field)
        l_d_tv = total_variation(params.deformation_field)
        
        loss += l_photo + w_ptc * l_ptc + w_bg * l_bg + w_d_norm * l_d_norm + w_d_tv * l_d_tv
        
    # 5. Color Palette Sparsity (if applicable)
    if params.enable_palette_sparsity:
        l_sp = palette_sparsity_loss(params.palette_weights)
        loss += l_sp
        
    # 6. Offset Regularization (if applicable)
    if params.enable_offset_reg:
        lambda_delta = params.lambda_delta if params.lambda_delta is not None else 0.1
        l_offset = offset_regularization_loss(params.offsets)
        loss += lambda_delta * l_offset
        
    # 7. Entropy Loss (if applicable)
    if params.enable_entropy:
        l_entr = entropy_loss(params.static_radiance, params.dynamic_radiance)
        loss += l_entr
        
    return loss

# Helper definitions to make pseudocode self-contained
def structural_similarity(img1, img2, window_size=11):
    mu1 = img1.rolling(window_size).mean()
    mu2 = img2.rolling(window_size).mean()
    sigma1_sq = img1.rolling(window_size).var()
    sigma2_sq = img2.rolling(window_size).var()
    sigma12 = (img1 - mu1) * (img2 - mu2)
    C1, C2 = 0.01**2, 0.03**2
    ssim = ((2*mu1*mu2 + C1) * (2*sigma12 + C2)) / ((mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim.mean()

def perceptual_loss(img1, img2):
    # Standard VGG-based feature distance [G]
    return sum(abs(img1 - img2)) / img1.numel()

def transparent_mask_loss(rendered, mask):
    return sum(abs(rendered * mask)) / mask.numel()

def background_blending_loss(rendered, mask):
    return sum(abs(rendered * (1 - mask))) / (1 - mask).numel()

def deformation_norm_loss(depth, field):
    return sum(abs(depth - field)) / depth.numel()

def total_variation(field):
    return sum(abs(field[1:] - field[:-1])) / field.numel()

def palette_sparsity_loss(weights):
    return sum(weights) / sum(weights**2) - 1

def offset_regularization_loss(offsets):
    return sum(abs(offsets)) / offsets.numel()

def entropy_loss(static, dynamic):
    return -sum(static * log(static + 1e-8) + dynamic * log(dynamic + 1e-8))
```

### Edge Cases and Pitfalls
- **Repulsion Loss Removal**: Removing the repulsion loss ($L_{rep}$) during sphere cloud training causes spheres to clump together instead of covering the object, leading to poor reconstructions [S3].
- **Hybrid Gradient Misalignment**: When initial and target shapes are already well-aligned, RGBXY derivatives (based on approximated optimal transport) may lead to inaccurate matching, making them less effective in the final stages [S6].
- **Offset Regularization Balance**: If $\lambda_{\delta} = 0$, the PCN fails to predict correctly by over-relying on offsets instead of palette colors. If $\lambda_{\delta}$ is too large, it over-relies on palette colors, resulting in less accurate reconstruction [S9].
- **MS-SSIM Defects**: Using MS-SSIM loss instead of MSE in defocus-engineered holography optimization resulted in unclear effects and defects in the reconstructed scene [S5].
- **Precision**: Standard 3DGS uses SSIM (0.8) and L1 (0.2) [S4]. Simplifying to L2 alone yields comparable PSNR (28.57) but L2+SSIM performs worse (27.17) [S4].

## Subtopics

### [Two-Stage Photometric and Perceptual Training Strategy](9931-two-stage-photometric-and-perceptual-training-strategy.md)
A two-stage training strategy for the SplatVoxel feed-forward networks that uses a photometric loss combining Mean Squared Error (MSE) and Learned Perceptual Image Patch Similarity (LPIPS). It sets itself apart from single-phase joint optimization methods by decoupling the training into an initial multi-view transformer backbone pre-training phase followed by a joint fine-tuning phase with the voxel transformer.

### [Overall Training Objective](13444-overall-training-objective.md)
The Overall Training Objective defines the composite loss function used to optimize radiance fields by balancing pixel-wise fidelity, perceptual quality, and adversarial constraints. It addresses the ill-posed nature of inverse rendering by combining multiple metrics to supervise optimization, addressing the problem of generating high-fidelity, visually consistent rendered images.

### [Sky Loss](14229-sky-loss.md)
Sky Loss is a regularization term in differentiable volume rendering that prevents invalid allocation of sparse voxels in unbounded free space. It isolates the sky region and enforces maximum global ray transmittance, ensuring background color generation is routed exclusively through a 2D environment map rather than learned 3D primitives. It differs from standard photometric losses by targeting the transmittance or accumulated weight field specifically in sky-masked pixels.

### [Skinning Weights Weak Supervision](16251-skinning-weights-weak-supervision.md)
This method regularizes the skinning weights of 3D Gaussians by supervising them with ground-truth skinning weights from the SMPL parametric human model. It addresses the problem that training on a limited amount of gestures typically yields skinning weights that do not generalize well to novel poses. Unlike sibling methods that optimize photometric or perceptual image fidelity, this approach focuses specifically on the geometric consistency of deformation weights [G].

### Hybrid Gradients
A strategy combining RGBXY derivatives and standard derivatives to leverage global matching in early stages and precise local alignment in late stages [S6]. Use RGBXY derivatives (Eq. 15 in [S6]) for the first 75% of optimization iterations, then switch to standard derivatives (Eq. 5 in [S6]) for the last 25% [S6]. Pitfall: When initial and target shapes are already aligned very well, the approximated optimal transport method may lead to inaccurate matching, making RGBXY derivatives less effective [S6].

### Color Palette Sparsity Loss
A loss metric adopted from PaletteNeRF to measure the sparsity of the learned color palette $\hat{P}$ [S7]. Formula: $\mathcal{L}_{\text{sp}} = \frac{\sum_{i=1}^{N_{\hat{P}}} \hat{w}_i}{\sum_{i=1}^{N_{\hat{P}}} \hat{w}_i^2} - 1$, where $\hat{w}_i$ is the per-palette weight and $N_{\hat{P}}$ is the number of palettes [S7].

### Shape Part Addition Loss
Loss function for adding a local part to a shape instance, fitting the network to a composite image of the original and a copied region from another instance [S8]. Steps: 1) User selects original view and new instance. 2) Copy local region by scribbling on new instance view. 3) Scribble paste location on original view. 4) Render color for paste location using shape code from new instance and color code from original instance. 5) Optimize $\mathcal{L}_{\text{add}}$ over relevant network parameters using Adam optimizer with learning rate $10^{-2}$ [S8]. Regularization weight $\lambda_{\text{reg}}$ is 10 [S8].

### Offset Regularization
Regularization strength $\lambda_{\delta}$ for the offset loss. Typical value: 0.1 [S9]. Pitfall: If $\lambda_{\delta} = 0$, the PCN fails to predict correctly by over-relying on offsets instead of palette colors. If $\lambda_{\delta}$ is too large, the PCN over-relies on palette colors instead of offsets, resulting in less accurate scene reconstruction [S9].

### Loss Term Configuration
Configures the inclusion of specific loss terms like entropy loss ($\mathcal{L}_{\text{entr}}$) [S10]. Without $\mathcal{L}_{\text{entr}}$, the separation between static and dynamic radiance becomes ambiguous. $\mathcal{L}_{\text{entr}}$ encourages static and dynamic radiance separation, improving object renderings and scene decomposition [S10].

## Operating characteristics
- **Time Complexity**: Depends on the number of loss terms and their computational cost [G]. Perceptual losses (LPIPS, VGG-based) are expensive [G]. Hybrid gradient switching adds negligible overhead [G]. Stage-specific weight updates are constant time [G].
- **Memory Complexity**: Low, as loss configuration is stored as scalar weights and boolean flags [G]. Gradient computation memory depends on the scene representation size [G].
- **Measured Performance**: On Mip-NeRF 360, L2 loss achieves PSNR 28.57, comparable to L1+SSIM (28.57) and better than L2+SSIM (27.17) [S4]. Standard 3DGS (L1 0.2, SSIM 0.8) achieves similar results [S4].
- **Scaling**: Coarse-to-fine training with adjusted weights (e.g., reducing $w_{d\_norm}$ in fine stage) improves convergence speed and final quality [S2].
- **Strengths**: Flexibility to adapt to different scene types (static, dynamic, reflective, transparent) [G]. Simplification (L2 only) can reduce training time without significant quality loss [S4].
- **Limitations**: Requires careful tuning of multiple hyperparameters ($\lambda$, $w$) [G]. Poor configuration (e.g., removing $L_{rep}$) leads to severe artifacts [S3]. MS-SSIM can cause defects [S5].
- **When to Use**: When optimizing radiance fields for high fidelity, especially in complex scenes requiring geometric or perceptual constraints [G]. Use L2 simplification for speed if perceptual quality is less critical [S4]. Use hybrid gradients for global-local alignment balance [S6].
- **When Not to Use**: When computational resources are extremely limited and L1/SSIM is sufficient [G]. Avoid MS-SSIM if defects are observed [S5].

## Background
Originated from the need to balance multiple objectives in differentiable volume rendering, such as photometric accuracy, perceptual quality, and geometric consistency [G]. Early methods like 3DGS used a combination of L1 and SSIM losses [S4]. Subsequent works introduced perceptual losses [S1], normal consistency [S1], mask regularization [S1], and dynamic scene constraints [S2]. The concept of simplifying losses (e.g., to L2) [S4] and using stage-specific weights [S2] emerged to improve training efficiency and stability. Hybrid gradient strategies [S6] and palette sparsity [S7] were introduced for specific rendering tasks like mesh alignment and stylization.

## Sources
[S1] RT-Splatting: Joint Reflection-Transmission Modeling with Gaussian Splatting, https://github.com/WoojunePark/splat_papers/issues/71, fetched 2026-10-27
[S2] Neural Deformable Voxel Grid for Fast Optimization of Dynamic View Synthesis, https://doi.org/10.1007/978-3-031-26319-4_27, fetched 2026-10-26
[S3] Sphere-Guided Training of Neural Implicit Surfaces, http://arxiv.org/abs/2209.15511v2, fetched 2026-10-27
[S4] Mipmap-GS: Let Gaussians Deform with Scale-Specific Mipmap for Anti-Aliasing Rendering, https://doi.org/10.1109/3dv66043.2025.00091, fetched 2026-10-27
[S5] Diffraction-engineered holography: Beyond the depth representation limit of holographic displays, https://www.nature.com/articles/s41467-022-33728-5, fetched 2026-10-29
[S6] Differentiable Rendering Using RGBXY Derivatives and Optimal Transport, https://doi.org/10.1145/3550454.3555479, fetched 2026-10-27
[S7] LAENeRF: Local Appearance Editing for Neural Radiance Fields, https://doi.org/10.1109/cvpr52733.2024.00475, fetched 2026-10-26
[S8] Editing Conditional Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00572, fetched 2026-10-26
[S9] StyleRF-VolVis: Style Transfer of Neural Radiance Fields for Expressive Volume Visualization., https://doi.org/10.1109/tvcg.2024.3456342, fetched 2026-10-26
[S10] Multi-Level Neural Scene Graphs for Dynamic Urban Environments, https://doi.org/10.1109/cvpr52733.2024.01996, fetched 2026-10-29
