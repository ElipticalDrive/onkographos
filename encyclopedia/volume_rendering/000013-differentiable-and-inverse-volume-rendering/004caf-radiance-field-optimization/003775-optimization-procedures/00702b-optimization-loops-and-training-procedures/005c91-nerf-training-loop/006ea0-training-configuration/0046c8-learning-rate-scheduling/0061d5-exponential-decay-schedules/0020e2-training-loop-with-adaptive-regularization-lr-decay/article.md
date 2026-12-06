# Training Loop with Adaptive Regularization & LR Decay

Also called: NeRF Training Loop with Exponential LR Decay, Ray Batching Training, SimpleNeRF Training Configuration & Loss Schedule, Training Loop with Exponential LR Decay

## Overview
This method defines a training protocol for Neural Radiance Fields that combines an Adam optimizer with exponential learning rate decay, ray-batching rendering, and a two-phase adaptive regularization schedule [S2][S3, unofficial][S4, unofficial]. It addresses instability and floaters in sparse-input NeRF training by dynamically adjusting loss weights and enforcing structural constraints (orthogonality, sparsity, total variation) scaled relative to the learning rate [S2][S4, unofficial]. It differs from sibling schedules by integrating specific NeRF loss components and a phased activation of these losses, rather than relying solely on the learning rate curve [S2].

## How it works
**Inputs:**
- Training dataset: Images, camera poses, bounds, and depth priors; depth confidences are computed [S3, unofficial].
- Model: NeRF representation (e.g., MLPs, hash grids) [S2][S4, unofficial].
- Hyperparameters:
  - `learning_rate`: Initial learning rate (e.g., $5 \times 10^{-4}$) [S2].
  - `decay_rate`: Exponential decay factor (e.g., $0.1$) [S3, unofficial].
  - `decay_steps`: Steps over which decay compounds (e.g., $1000 \times$ `lrate_decay`) [S3, unofficial].
  - `batch_size`: Number of rays per batch ($N_{rand}$) [S3, unofficial].
  - `Ortho_reg_weight`: Initial orthogonality regularization strength [S4, unofficial].
  - `L1_reg_weight`: Initial L1 density regularization strength [S4, unofficial].
  - `TV_weight_density`, `TV_weight_app`: Initial Total Variation weights for density and appearance [S4, unofficial].
  - `lr_factor`: Multiplicative factor for TV weight decay and optimizer learning rates [S4, unofficial].
  - `nSamples`: Number of samples per ray [S4, unofficial].
  - `white_bg`: Boolean for background assumption [S4, unofficial].
  - `ndc_ray`: Boolean for NDC coordinate system [S4, unofficial].

**Outputs:**
- Trained NeRF model weights [S3, unofficial].
- Training metrics (PSNR, loss) [S3, unofficial][S4, unofficial].

**Data Structures:**
- `rays_train`: Tensor of shape `[batch_size, 6]` (origin + direction) [S4, unofficial].
- `rgb_train`: Tensor of shape `[batch_size, 3]` (target RGB) [S4, unofficial].
- `extras`: Dictionary containing raw network outputs, including transmittance `extras['raw'][...,-1]` [S3, unofficial].

**Numbered Steps:**
1. **Initialization:**
   - Load images, poses, bounds, and depth priors [S3, unofficial].
   - Compute depth confidences if priors are available [S3, unofficial].
   - Initialize Adam optimizer with `learning_rate` and `weight_decay` [S1, unofficial][S2].
   - Set initial regularization weights: `Ortho_reg_weight`, `L1_reg_weight`, `TV_weight_density`, `TV_weight_app` [S4, unofficial].
   - Set `global_step = 0` [G].
2. **Training Loop (for each iteration):**
   1. **Ray Sampling:**
      - Shuffle training ray indices [S1, unofficial][S3, unofficial].
      - Sample `batch_size` rays to form `rays_train` and fetch corresponding `rgb_train` targets [S4, unofficial].
      - If depth priors exist, stack them with rays [S3, unofficial].
   2. **Rendering:**
      - Render rays using the neural field model:
        $$ \text{rgb\_map, alphas\_map, depth\_map, weights, uncertainty} = \text{renderer}(\text{rays\_train}, \text{model}, \text{chunk}=\text{batch\_size}, N\_samples=\text{nSamples}, \text{white\_bg}=\text{white\_bg}, \text{ndc\_ray}=\text{ndc\_ray}) $$
        [S4, unofficial].
   3. **Loss Computation:**
      - Compute reconstruction loss (MSE):
        $$ L_{color} = \frac{1}{N} \sum_{i=1}^{N} (\text{rgb}_i - \text{target}_i)^2 $$
        [S3, unofficial][S4, unofficial].
      - Initialize `total_loss = L_color` [S4, unofficial].
      - **Phase 1 (Steps $0$ to $10,000$):**
        - Apply only $L_{color}$ and optional depth supervision loss $L_{sd}$ (if available) [S2].
      - **Phase 2 (Steps $> 10,000$):**
        - Add additional regularization losses:
          - Orthogonality: If `Ortho_reg_weight > 0`, compute $L_{ortho} = \text{tensorf.vector\_comp\_diffs()}$ and add `Ortho_reg_weight * L_ortho` [S4, unofficial].
          - L1 Sparsity: If `L1_reg_weight > 0`, compute $L_{L1} = \text{tensorf.density\_L1()}$ and add `L1_reg_weight * L_L1` [S4, unofficial]. Note: `L1_reg_weight` switches from initial to rest value after the first alpha mask update iteration [S4, unofficial].
          - Total Variation (Density): If `TV_weight_density > 0`, compute $L_{TV\_dens} = \text{tensorf.TV\_loss\_density(tvreg)}$ and add `TV_weight_density * L_TV_dens` [S4, unofficial].
          - Total Variation (Appearance): If `TV_weight_app > 0`, compute $L_{TV\_app} = \text{tensorf.TV\_loss\_app(tvreg)}$ and add `TV_weight_app * L_TV_app` [S4, unofficial].
      - **Adaptive Scaling:**
        - Adjust loss weights such that their magnitudes after scaling are of a similar order [S2].
        - Decay TV weights multiplicatively: `TV_weight_density *= lr_factor`, `TV_weight_app *= lr_factor` [S4, unofficial].
   4. **Optimization Step:**
      - Zero gradients: `optimizer.zero_grad()` [S4, unofficial].
      - Backpropagate: `total_loss.backward()` [S3, unofficial][S4, unofficial].
      - Step optimizer: `optimizer.step()` [S3, unofficial][S4, unofficial].
   5. **Learning Rate Update:**
      - Compute new LR using exponential decay:
        $$ lr_{new} = lr_{initial} \times (\text{decay\_rate})^{\frac{\text{global\_step}}{\text{decay\_steps}}} $$
        [S3, unofficial].
      - Update all parameter groups: `param_group['lr'] = param_group['lr'] * lr_factor` [S4, unofficial].
   6. **Logging & Checkpointing:**
      - Compute PSNR: $\text{PSNR} = -10 \log_{10}(L_{color})$ [S1, unofficial][S3, unofficial].
      - Log metrics and save checkpoints periodically [S3, unofficial].
      - Increment `global_step` [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch

def train_nerf_adaptive_reg(
    dataset, model, optimizer,
    learning_rate=5e-4, decay_rate=0.1, decay_steps=100000,
    batch_size=1024, nSamples=48,
    Ortho_reg_weight=0.0, L1_reg_weight=0.0,
    TV_weight_density=0.0, TV_weight_app=0.0,
    lr_factor=0.1,
    white_bg=False, ndc_ray=False,
    max_steps=100000
):
    global_step = 0
    phase_switch_step = 10000
    
    # Initial setup for L1 weight switch logic
    L1_weight_rest = L1_reg_weight 
    
    while global_step < max_steps:
        # 1. Ray Sampling
        ray_indices = np.random.choice(dataset.num_rays, batch_size, replace=False)
        rays_train, rgb_train = dataset.get_rays(ray_indices)
        
        # 2. Rendering
        rgb_map, extras = model.render(rays_train, nSamples=nSamples, 
                                       white_bg=white_bg, ndc_ray=ndc_ray)
        
        # 3. Loss Computation
        # Core MSE Loss
        loss_color = torch.mean((rgb_map - rgb_train) ** 2)
        total_loss = loss_color
        
        # Phase-dependent losses
        if global_step < phase_switch_step:
            # Phase 1: Only color and optional depth supervision (L_sd)
            if hasattr(dataset, 'depth_priors'):
                depth_pred = extras['depth']
                depth_target = dataset.get_depth(ray_indices)
                loss_sd = torch.mean((depth_pred - depth_target) ** 2)
                total_loss += loss_sd
        else:
            # Phase 2: Add regularization
            # Orthogonality
            if Ortho_reg_weight > 0:
                loss_ortho = model.vector_comp_diffs()
                total_loss += Ortho_reg_weight * loss_ortho
            
            # L1 Sparsity
            if L1_reg_weight > 0:
                # Switch L1 weight after first alpha mask update (logic abstracted)
                current_L1_weight = L1_weight_rest if global_step > 0 else L1_reg_weight
                loss_l1 = model.density_L1()
                total_loss += current_L1_weight * loss_l1
                
            # Total Variation Density
            if TV_weight_density > 0:
                loss_tv_dens = model.TV_loss_density()
                total_loss += TV_weight_density * loss_tv_dens
                # Decay TV weight
                TV_weight_density *= lr_factor
                
            # Total Variation Appearance
            if TV_weight_app > 0:
                loss_tv_app = model.TV_loss_app()
                total_loss += TV_weight_app * loss_tv_app
                # Decay TV weight
                TV_weight_app *= lr_factor

        # 4. Optimization Step
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # 5. Learning Rate Update
        for param_group in optimizer.param_groups:
            param_group['lr'] = param_group['lr'] * lr_factor
            
        # 6. Logging
        psnr = -10.0 * np.log10(loss_color.item())
        print(f"Step {global_step}: Loss={total_loss.item():.4f}, PSNR={psnr:.2f}")
        
        global_step += 1
```

**Edge Cases and Pitfalls:**
- **TV Weight Vanishing:** If `lr_factor < 1`, regularization strength vanishes rapidly over training [S4, unofficial].
- **L1 Weight Inconsistency:** `L1_reg_weight` switches values only after the first alpha mask update iteration. If this update is delayed or fails, early training may use inconsistent regularization strengths [S4, unofficial].
- **Validation Sampling:** Validation set size is capped at $1024 \times 100$ rays. If the dataset is larger, indices are sampled linearly, which may not represent the full scene distribution [S1, unofficial].
- **Precision:** PSNR calculation uses natural log in some implementations (`np.log`) vs log10. Ensure consistency: $\text{PSNR} = -10 \log_{10}(\text{MSE})$ [S1, unofficial][S3, unofficial].

## Operating characteristics
- **Measured Performance:** Trains on a single NVIDIA RTX A4000 16GB GPU in approximately 22 hours per scene for 100,000 iterations [S2].
- **Strengths:** Effective at reducing floaters and radiance ambiguity in sparse input scenarios [S2].
- **Limitations:** Requires careful tuning of regularization weights and decay factors [S2][S4, unofficial].
- **When to Use:** Sparse input NeRF training where depth priors or structural regularization are beneficial [S2].
- **When Not to Use:** Dense input scenarios where simpler schedules may suffice, or when computational resources are extremely limited due to the overhead of multiple regularization terms [S2].

## Background
Builds upon the foundational NeRF training loop [S3, unofficial] and incorporates techniques from DS-NeRF [S2]. The approach contrasts with FreeNeRF by using simpler NeRF models as augmentations for depth supervision rather than annealing positional encoding degrees [S2].

## Sources
[S1] Fourier Feature Networks and Neural Volume Rendering, https://github.com/matajoh/fourier_feature_nets, fetched 2026-10-26 (unofficial)
[S2] SimpleNeRF: Regularizing Sparse Input Neural Radiance Fields with Simpler Solutions, https://doi.org/10.1145/3610548.3618188, fetched 2026-10-26
[S3] weiyithu/NerfingMVS, https://github.com/weiyithu/NerfingMVS, fetched 2026-10-27 (unofficial)
[S4] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
