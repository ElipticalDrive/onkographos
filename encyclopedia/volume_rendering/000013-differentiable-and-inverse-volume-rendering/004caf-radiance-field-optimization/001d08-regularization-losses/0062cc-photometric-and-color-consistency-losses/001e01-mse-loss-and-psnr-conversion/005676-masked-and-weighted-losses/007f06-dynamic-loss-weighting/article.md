# Dynamic Loss Weighting

Also called: Piecewise Constant Loss Weight Schedule, Training Loop with Dynamic Loss Weights

## Overview
Dynamic Loss Weighting adjusts the contribution of multiple photometric and regularization loss terms during training based on the current iteration count using a piecewise constant schedule [S1, unofficial]. It differs from static weighting by enabling or disabling specific loss terms at defined training stages, and from gradient-based adaptive methods by relying on a deterministic iteration schedule [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Current training iteration $i$, configuration object `opt` containing weight schedules and thresholds, model predictions $\hat{y}$, and ground truth targets $y$ [S1, unofficial].
- Output: Scalar total loss $L$, dictionary of individual loss components `loss_reg` [S1, unofficial].

**Data Structures:**
- `opt`: Configuration object containing training hyperparameters and schedule thresholds [S1, unofficial].
  - `opt.iterations`: Total number of training iterations [S1, unofficial].
  - `opt.densify_until_iter`: Iteration threshold for densification [S1, unofficial].
  - `opt.opacity_reset_interval`: Interval for opacity resets [S1, unofficial].
  - `opt.densify_from_iter`: Iteration for initial densification [S1, unofficial].
- `loss_reg`: Dictionary mapping loss names to scalar values for logging [S1, unofficial].

**Numbered Steps:**
1. **Initialize Weights:** Look up dynamic weights $w_k(i)$ for each loss term $k$ from `config.opt` using a piecewise constant schedule function $C(iteration, value)$ [S1, unofficial].
2. **Compute Individual Losses:** Calculate each loss term $l_k$ only if $w_k(i) > 0$ [S1, unofficial].
   - L1 loss: $l_{L1} = \frac{1}{N} \sum |y - \hat{y}|$ [S1, unofficial].
   - DSSIM loss: $l_{DSSIM} = 1 - SSIM(y, \hat{y})$ [S1, unofficial].
   - Perceptual loss: Compute on cropped foreground regions if $w_{perc}(i) > 0$ [S1, unofficial].
   - Mask loss: Compute BCE or L1 on mask predictions if $w_{mask}(i) > 0$ [S1, unofficial].
   - Skinning loss: Compute deformation consistency loss if $w_{skin}(i) > 0$ [S1, unofficial].
3. **Aggregate Loss:** Compute the weighted sum $L = \sum_k w_k(i) \cdot l_k$. If all weights are zero, define $L = 0.0$ to prevent NaN gradients [G].
4. **Progressive Refinement:** Increase Spherical Harmonics (SH) degree every 1000 iterations [S1, unofficial]. Perform densification and pruning if $i < opt.densify\_until\_iter$ and $i > model.gaussian.delay$ [S1, unofficial]. Reset opacities if $i \% opt.opacity\_reset\_interval == 0$ or at $opt.densify\_from\_iter$ for white background scenes [S1, unofficial].
5. **Update Model:** Perform backpropagation and optimizer step [G].

**Formulas:**
- Total Loss: $L = \sum_{k \in \{L1, DSSIM, perc, mask, skin\}} w_k(i) \cdot l_k$ [S1, unofficial].
- L1 Loss: $l_{L1} = \frac{1}{N} \sum_{j=1}^{N} |y_j - \hat{y}_j|$ [S1, unofficial].
- DSSIM Loss: $l_{DSSIM} = 1 - SSIM(y, \hat{y})$ [S1, unofficial].
- Perceptual Loss: $l_{perc} = \mathcal{L}_{perc}(crop(y), crop(\hat{y}))$ [S1, unofficial].
- Mask Loss: $l_{mask} = BCE(y_{mask}, \hat{y}_{mask})$ or $L1(y_{mask}, \hat{y}_{mask})$ [S1, unofficial].
- Skinning Loss: $l_{skin} = \mathcal{L}_{skin}(y_{pose}, \hat{y}_{deform})$ [S1, unofficial].
All symbols defined. $w_k(i)$ is the dynamic weight for term $k$ at iteration $i$ [S1, unofficial].

**Parameters:**
- `iterations`: Total training steps [S1, unofficial].
- `densify_until_iter`: End of densification phase [S1, unofficial].
- `opacity_reset_interval`: Frequency of opacity reset [S1, unofficial].
- SH degree increment: Every 1000 iterations [S1, unofficial].

**Edge Cases and Pitfalls:**
- If all weights are zero, the loss is undefined; clamp to 0.0 to prevent NaN gradients [G].
- Densification logic must respect `densify_until_iter` to avoid over-pruning or instability [S1, unofficial].
- Opacity reset intervals must align with densification phases to prevent collapsing Gaussian distributions [S1, unofficial].
- Cropping foreground for perceptual loss requires valid bounding boxes; handle empty crops gracefully [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def compute_dynamic_loss(iteration, opt, predictions, targets, config):
    total_loss = 0.0
    loss_reg = {}

    # 1. Determine weights based on iteration (piecewise constant schedule)
    # Lookup weights from config.opt using C(iteration, value) [S1, unofficial]
    w_l1 = config.opt.get('w_l1', 1.0)
    w_dssim = config.opt.get('w_dssim', 0.2)
    w_perc = config.opt.get('w_perc', 1.0 if iteration > 5000 else 0.0)
    w_mask = config.opt.get('w_mask', 1.0 if iteration > 5000 else 0.0)
    w_skin = config.opt.get('w_skin', 1.0 if iteration > 5000 else 0.0)

    # 2. Compute individual losses if weight > 0
    if w_l1 > 0:
        l_l1 = torch.mean(torch.abs(predictions['render'] - targets['image']))
        total_loss += w_l1 * l_l1
        loss_reg['loss_l1'] = l_l1.item()

    if w_dssim > 0:
        mu_pred = F.avg_pool2d(predictions['render'], 3, 1, 1)
        mu_target = F.avg_pool2d(targets['image'], 3, 1, 1)
        sigma_pred = F.avg_pool2d(predictions['render']**2, 3, 1, 1) - mu_pred**2
        sigma_target = F.avg_pool2d(targets['image']**2, 3, 1, 1) - mu_target**2
        sigma_cross = F.avg_pool2d(predictions['render'] * targets['image'], 3, 1, 1) - mu_pred * mu_target
        C1, C2 = 0.01**2, 0.03**2
        ssim_val = ((2 * mu_pred * mu_target + C1) * (2 * sigma_cross + C2)) / \
                   ((mu_pred**2 + mu_target**2 + C1) * (sigma_pred + sigma_target + C2))
        l_dssim = 1.0 - torch.mean(ssim_val)
        total_loss += w_dssim * l_dssim
        loss_reg['loss_dssim'] = l_dssim.item()

    if w_perc > 0:
        fg_pred = predictions['render'][:, :, 10:90, 10:90]
        fg_target = targets['image'][:, :, 10:90, 10:90]
        l_perc = torch.mean(torch.abs(fg_pred - fg_target))
        total_loss += w_perc * l_perc
        loss_reg['loss_perc'] = l_perc.item()

    if w_mask > 0:
        l_mask = F.binary_cross_entropy(predictions['opacity'], targets['mask'])
        total_loss += w_mask * l_mask
        loss_reg['loss_mask'] = l_mask.item()

    if w_skin > 0:
        l_skin = torch.mean(torch.abs(predictions['deformation'] - targets['pose']))
        total_loss += w_skin * l_skin
        loss_reg['loss_skin'] = l_skin.item()

    # 3. Log losses
    log_loss = {f'loss/{k}': v for k, v in loss_reg.items()}

    # 4. Progressive updates
    if iteration % 1000 == 0:
        # Increase SH degree: update spherical harmonic expansion order [G]
        pass # Not given in the sources.

    if iteration < opt.densify_until_iter and iteration > 0:
        # Densify and prune: split high-gradient Gaussians, remove low-opacity ones [G]
        pass # Not given in the sources.

    if iteration % opt.opacity_reset_interval == 0 or \
       (config.dataset.white_background and iteration == opt.densify_from_iter):
        # Reset opacity: clamp or reset Gaussian opacity parameters [G]
        pass # Not given in the sources.

    return total_loss
```

## Subtopics

### Standard Training Loop with MSE Loss
A baseline variant where a single MSE loss is used without dynamic weighting [S2, unofficial]. It computes $L = \frac{1}{N} \sum (prediction - target)^2$ and updates parameters via backpropagation [S2, unofficial]. Suitable for simple scenes where structural and photometric consistency are equally important from the start [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of loss terms and samples [G].
- **Memory Complexity:** Constant, storing only current loss values and weights [G].
- **Strengths:** Enables iterative refinement by activating specific losses at later training stages [S1, unofficial].
- **Limitations:** Requires manual tuning of weight schedules; does not adapt to data-specific difficulties [S1, unofficial].
- **When to Use:** When training involves multiple heterogeneous loss terms with different convergence rates [S1, unofficial].
- **When Not to Use:** For simple regression tasks with a single loss term [S2, unofficial].

## Background
Implemented in 3D Gaussian Splatting avatar training workflows, where balancing L1, DSSIM, and perceptual losses is handled via iteration-based schedules [S1, unofficial]. Developed by the Inria GRAPHDECO research group and adapted by community contributors [S1, unofficial].

## Sources
[S1] mikeqzy/3dgs-avatar-release, https://github.com/mikeqzy/3dgs-avatar-release, fetched 2026-11-03 (unofficial)
[S2] Leonardo-Neves/NeuralRadianceFields, https://github.com/Leonardo-Neves/NeuralRadianceFields, fetched 2026-11-03 (unofficial)
