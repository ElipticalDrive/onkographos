# LangSplat Training Procedure

Also called: LangSplat Optimization

## Overview
LangSplat is a training method for 3D Gaussian Splatting that incorporates language features into the rendering pipeline, enabling semantic understanding alongside photometric rendering [S1, unofficial]. It distinguishes itself from sibling methods by directly optimizing Gaussian attributes against ground-truth language features extracted from foundation models (e.g., CLIP), rather than relying solely on class labels or distillation from pre-trained 2D models without explicit feature-level supervision [S1, unofficial]. Unlike methods that disable densification to preserve semantic consistency, LangSplat explicitly disables densification and pruning when language feature loss is active, treating the semantic field as a static attribute during optimization [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   Initial 3D Gaussian scene parameters $\Theta_i = \{x_i, q_i, s_i, \alpha_i, c_i, f_i\}$, where $f_i$ is the semantic feature vector [S1, unofficial].
*   Camera poses and intrinsics for training views.
*   Ground-truth RGB images for photometric supervision.
*   Ground-truth language feature maps (e.g., CLIP embeddings) aligned with training views, stored in a directory specified by `dataset.lf_path` [S1, unofficial].
*   Hyperparameters: `opt.include_feature` (bool), `opt.lambda_dssim` (float), `opt.densify_until_iter` (int), `opt.densify_from_iter` (int), `opt.densification_interval` (int), `opt.opacity_reset_interval` (int), `opt.densify_grad_threshold` (float), `dataset.feature_level` (int) [S1, unofficial].

**Outputs:**
*   Optimized Gaussian parameters $\Theta_i$ including semantic features $f_i$.
*   Rendered RGB images and language feature maps.

### Data Structures
The Gaussian attributes are stored in standard 3DGS structures, augmented with a semantic feature field $f_i \in \mathbb{R}^d$ (where $d$ is the embedding dimension, e.g., 512 for CLIP) [S1, unofficial]. The rendering pipeline computes both color $C$ and semantic feature $F_s$ using the same front-to-back alpha blending equation [S1, unofficial]:
$$ F_s = \sum_{i \in \mathcal{N}} f_i \alpha_i T_i $$
where $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the transmittance and $\mathcal{N}$ is the set of sorted Gaussians overlapping the pixel [S1, unofficial].

### Training Loop
The training loop iterates over a specified number of iterations. For each iteration:
1.  **Initialization:** Load scene checkpoint if provided. Set background color. Initialize CUDA timing events [S1, unofficial].
2.  **Learning Rate:** Update learning rates for Gaussian parameters [S1, unofficial].
3.  **SH Degree:** Increase the spherical harmonic (SH) degree every 1000 iterations [S1, unofficial].
4.  **Camera Selection:** Pick a random camera from the training set [S1, unofficial].
5.  **Rendering:** Render the scene to obtain the image, language feature map, viewspace points, visibility filter, and radii for each Gaussian [S1, unofficial].
6.  **Loss Computation:**
    *   If `opt.include_feature` is true:
        *   Retrieve ground-truth language feature $F_{gt}$ and mask $M$ from the camera's language feature directory using `dataset.lf_path` and `dataset.feature_level` [S1, unofficial].
        *   Compute L1 loss: $L_{l1} = \| F_s \odot M - F_{gt} \odot M \|_1$ [S1, unofficial].
        *   Total loss $L = L_{l1}$ [S1, unofficial].
    *   If `opt.include_feature` is false:
        *   Retrieve ground-truth RGB image $I_{gt}$ [S1, unofficial].
        *   Compute L1 loss: $L_{l1} = \| I_s - I_{gt} \|_1$ [S1, unofficial].
        *   Compute SSIM loss: $L_{ssim} = 1 - \text{SSIM}(I_s, I_{gt})$ [S1, unofficial].
        *   Total loss $L = (1.0 - \text{opt.lambda\_dssim}) \cdot L_{l1} + \text{opt.lambda\_dssim} \cdot L_{ssim}$ [S1, unofficial].
7.  **Backpropagation:** Backpropagate the loss to update Gaussian parameters [S1, unofficial].
8.  **Logging:** Update exponential moving average (EMA) of the loss. Log metrics and save checkpoints [S1, unofficial].
9.  **Densification and Pruning:**
    *   If `opt.include_feature` is true, skip densification and pruning [S1, unofficial].
    *   If `opt.include_feature` is false and `iteration < opt.densify_until_iter`:
        *   Update max radii: $\text{max\_radii2D}[\text{visibility\_filter}] = \max(\text{max\_radii2D}[\text{visibility\_filter}], \text{radii}[\text{visibility\_filter}])$ [S1, unofficial].
        *   Accumulate densification stats: $\text{add\_densification\_stats}(\text{viewspace\_point\_tensor}, \text{visibility\_filter})$ [S1, unofficial].
        *   If `iteration > opt.densify_from_iter` and `iteration % opt.densification_interval == 0`:
            *   Set size threshold: $20$ if `iteration > opt.opacity_reset_interval`, else `None` [S1, unofficial].
            *   Perform densification and pruning: $\text{densify\_and\_prune}(\text{opt.densify\_grad\_threshold}, 0.005, \text{scene.cameras\_extent}, \text{size\_threshold})$ [S1, unofficial].
        *   If `iteration % opt.opacity_reset_interval == 0` or (`dataset.white_background` and `iteration == opt.densify_from_iter`):
            *   Reset opacity: $\text{reset\_opacity}()$ [S1, unofficial].
10. **Optimization Step:** Step the optimizer [S1, unofficial].
11. **Checkpoint:** Save checkpoint [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_langsplat(gaussians, viewpoint_cam, pipe, background, opt, dataset, iteration):
    # Update learning rate
    update_learning_rate(gaussians, iteration)
    
    # Increase SH degree every 1000 iterations
    if iteration % 1000 == 0:
        gaussians.oneupSHdegree()
    
    # Render scene
    render_pkg = render(viewpoint_cam, gaussians, pipe, background, opt)
    image, language_feature, viewspace_point_tensor, visibility_filter, radii = render_pkg
    
    # Compute loss
    if opt.include_feature:
        # Get ground-truth language feature and mask
        gt_language_feature, language_feature_mask = viewpoint_cam.get_language_feature(
            language_feature_dir=dataset.lf_path, 
            feature_level=dataset.feature_level
        )
        # Compute L1 loss with mask
        Ll1 = l1_loss(language_feature * language_feature_mask, gt_language_feature * language_feature_mask)
        loss = Ll1
    else:
        # Get ground-truth image
        gt_image = viewpoint_cam.original_image.cuda()
        # Compute L1 and SSIM loss
        Ll1 = l1_loss(image, gt_image)
        Lssim = 1.0 - ssim(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * Lssim
        
        # Densification and pruning logic
        if iteration < opt.densify_until_iter:
            # Update max radii
            gaussians.max_radii2D[visibility_filter] = torch.max(
                gaussians.max_radii2D[visibility_filter], 
                radii[visibility_filter]
            )
            # Accumulate densification stats
            gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
            
            if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                gaussians.densify_and_prune(
                    opt.densify_grad_threshold, 
                    0.005, 
                    scene.cameras_extent, 
                    size_threshold
                )
                
            if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                gaussians.reset_opacity()
    
    # Backpropagate and optimize
    loss.backward()
    optimizer.step()
    
    # Log and save
    update_ema_loss(loss)
    log_metrics(iteration, loss)
    save_checkpoint(iteration, gaussians)
```

### Parameters
*   `opt.include_feature` (bool): Whether to train with language feature loss. If true, densification is disabled [S1, unofficial].
*   `opt.lambda_dssim` (float): Weight for SSIM loss component. Default value not specified in sources [S1, unofficial].
*   `opt.densify_until_iter` (int): Iteration after which densification stops. Default value not specified in sources [S1, unofficial].
*   `opt.densify_from_iter` (int): Iteration after which densification begins. Default value not specified in sources [S1, unofficial].
*   `opt.densification_interval` (int): Interval between densification steps. Default value not specified in sources [S1, unofficial].
*   `opt.opacity_reset_interval` (int): Interval for resetting opacity. Default value not specified in sources [S1, unofficial].
*   `opt.densify_grad_threshold` (float): Gradient threshold for densification. Default value not specified in sources [S1, unofficial].
*   `dataset.feature_level` (int): Level of language feature to use. Default value not specified in sources [S1, unofficial].
*   `dataset.lf_path` (str): Path to language feature directory. Default value not specified in sources [S1, unofficial].

### Edge Cases and Pitfalls
*   **Densification Disabled:** When `opt.include_feature` is true, densification and pruning are explicitly disabled to prevent altering the semantic attribute distribution [S1, unofficial].
*   **Checkpoint Loading:** If loading a checkpoint with 12 model parameters, `opt.include_feature` must be true; otherwise, `first_iter` is reset to 0 [S1, unofficial].
*   **Precision:** Language features are typically normalized (e.g., CLIP embeddings divided by their norm) to ensure stable loss computation [S1, unofficial].
*   **Masking:** Language feature masks are used to ignore invalid regions (e.g., background or out-of-bounds pixels) during L1 loss computation [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Direct semantic supervision via language features; simple loss formulation (L1) for semantic field.
*   **Limitations:** Densification is disabled during semantic training, potentially limiting geometric refinement; requires pre-computed language feature maps.
*   **When to Use:** When semantic understanding via language features is required and geometric refinement via densification is secondary or handled in a separate phase.
*   **When Not to Use:** When high-fidelity geometric reconstruction via densification is critical during semantic training.

## Background
LangSplat was introduced by Minghan Qin et al. in the LangSplat repository [S1, unofficial]. It builds on the 3D Gaussian Splatting framework to incorporate language features, enabling semantic segmentation and understanding in 3D scenes [S1, unofficial]. The method uses CLIP embeddings as ground-truth language features and optimizes Gaussian attributes to match these features during rendering [S1, unofficial].

## Sources
[S1] minghanqin/LangSplat, https://github.com/minghanqin/LangSplat, fetched 2026-10-27 (unofficial)
