# Training Loop

Also called: NeRF Training Pipeline, RtStereoHumanModel Training Loop, Training Loop & Data Fetching

## Overview
The training loop is the main iterative procedure for optimizing a neural radiance field, involving data loading, ray sampling, model forward pass, loss calculation, and optimization steps [S1, unofficial]. It orchestrates data fetching, ray batching, and gradient updates for differentiable volume rendering, building on [Training Loop Setup](1522-training-loop-setup.md) [G].

## How it works
**Inputs and Outputs:**
- **Inputs:** Training dataset (images, poses, intrinsics), model parameters $\theta$, optimizer state, learning rate scheduler, configuration `cfg` (batch size, learning rate, epochs, checkpoint interval) [S1, unofficial][S2, unofficial].
- **Outputs:** Updated model parameters, optimizer state, logged metrics (loss, PSNR, SSIM) [S2, unofficial].

**Data Structures:**
- **Batch:** Dictionary containing 'lmain' and 'rmain' views (for stereo) or single view. Keys include `image` (RGB), `camera` (pose/intrinsics), `mask` (optional) [S2, unofficial].
- **Ray Bundle:** Flat array of rays with corresponding RGB values, prepared by stacking rays from training images, concatenating with RGB values, transposing, and reshaping if batching is enabled [S4, unofficial].
- **Optimizer:** AdamW optimizer [S2, unofficial].
- **Scheduler:** OneCycleLR scheduler [S2, unofficial].

**Numbered Steps:**

1. **Initialization:**
   - Create model, optimizer, and learning rate scheduler via `create_model(cfg)` or equivalent [S1, unofficial][S2, unofficial].
   - Load training and validation datasets using `get_nerf_datasets` [S1, unofficial].
   - Initialize iterators: `train_iterator = iter(train_loader)` [S2, unofficial].
   - Set global step counter `total_steps = 0` [S2, unofficial].

2. **Epoch Loop:**
   - Iterate over epochs from `start_epoch` to `cfg.training.num_epochs` [S1, unofficial].

3. **Batch Loop:**
   - **Data Fetching:**
     - Fetch next batch from `train_iterator` [S2, unofficial].
     - If `StopIteration` occurs, reset iterator to `iter(train_loader)` and fetch again [S2, unofficial].
     - Move all items in 'lmain' and 'rmain' views to CUDA device [S2, unofficial].
     - Extract image, camera, and `camera_idx` from batch [S1, unofficial].
   - **Ray Sampling:**
     - Sample random pixels and generate ray bundle [S1, unofficial].
     - If batching is enabled (`use_batching = not args.no_batching`), prepare ray batches by stacking rays from training images, concatenating with RGB values, transposing, and reshaping into a flat array of rays with their corresponding colors [S4, unofficial].
     - Set `N_rand` (number of random rays per batch) from `args.N_rand` [S4, unofficial].
   - **Forward Pass:**
     - Pass data through model with `is_train=True` [S2, unofficial].
     - Get data, _, metrics. Render novel view using `pts2render` with `bg_color` from config [S2, unofficial].
     - Move ground truth image, camera, and optional mask to CUDA device [S2, unofficial].
     - Set near and far clipping planes based on dataset type:
       - LLFF: `near = min(bounds)*0.9`, `far = max(bounds)*1.0` (or 0 and 1 if `no_ndc`) [S4, unofficial].
       - Blender: `near = 2.0`, `far = 6.0` [S4, unofficial].
       - DeepVoxels: `near = hemi_R - 1.0`, `far = hemi_R + 1.0` [S4, unofficial].
   - **Loss Calculation:**
     - Compute loss [S1, unofficial].
     - Common losses include L1 and SSIM [S2, unofficial].
     - Total Loss formula: $\text{Total Loss} = 0.8 \times L1 + 0.2 \times (1 - SSIM) + 0.5 \times \text{Chamfer Loss}$ [S2, unofficial].
     - Chamfer Loss: If `if_chamfer` and `iteration > iter_from`, extract valid points from `l_xyz` and `r_xyz` using `pts_valid` masks. Sample 10,000 points randomly from each side. Compute `chamfer_distance` between sampled points. Accumulate loss and divide by batch size [S2, unofficial].
   - **Backpropagation:**
     - Scale loss using `GradScaler` [S2, unofficial].
     - Backward pass: `loss.backward()` [S2, unofficial].
     - Unscale optimizer [S2, unofficial].
     - Clip gradients to norm 1.0 [S2, unofficial].
     - Step optimizer: `optimizer.step()` [S2, unofficial].
     - Step scheduler [S1, unofficial].
     - Update scaler [S2, unofficial].
     - Zero gradients: `optimizer.zero_grad()` [S2, unofficial].
   - **Logging:**
     - Accumulate L1, SSIM, Chamfer, and Scale losses [S2, unofficial].
     - Print averages every 100 steps [S2, unofficial].
     - Log metrics to logger [S2, unofficial].
     - Increment `total_steps` [S2, unofficial].

4. **End of Epoch:**
   - Step the learning rate scheduler at the end of each epoch [S1, unofficial].
   - **Checkpointing:**
     - Checkpoint model and optimizer state if `epoch % checkpoint_interval == 0` and `checkpoint_path` is set [S1, unofficial].
   - **Rendering Test Images:**
     - Render test images if `epoch % render_interval == 0` and `epoch > 0`, using surround cameras [S1, unofficial].
   - **Validation:**
     - If `total_steps % eval_freq == 0`:
       - Set model to eval mode [S2, unofficial].
       - Run `run_eval()` [S2, unofficial].
       - Set model to train mode [S2, unofficial].
       - Freeze BatchNorm in `raft_stereo` [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader

def train_loop(cfg, model, train_loader, val_loader, checkpoint_path=None):
    # 1. Initialization
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wdecay, eps=1e-8)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        cfg.lr, 
        cfg.num_steps + 100,
        pct_start=0.01, 
        cycle_momentum=False, 
        anneal_strategy='linear'
    )
    scaler = GradScaler(enabled=cfg.mixed_precision)
    train_iterator = iter(train_loader)
    total_steps = 0
    
    # 2. Epoch Loop
    for epoch in range(cfg.start_epoch, cfg.num_epochs):
        
        # 3. Batch Loop
        for batch in train_loader:
            try:
                # Data Fetching
                data = next(train_iterator)
            except StopIteration:
                train_iterator = iter(train_loader)
                data = next(train_iterator)
            
            # Move to CUDA
            for view in ['lmain', 'rmain']:
                if view in data:
                    for item in data[view].keys():
                        data[view][item] = data[view][item].cuda()
            
            # Ray Sampling
            ray_bundle = generate_ray_bundle(data, cfg.N_rand)
            
            # Forward Pass
            with torch.cuda.amp.autocast(enabled=cfg.mixed_precision):
                output = model(ray_bundle, is_train=True)
                rendered_image = output['image']
                ground_truth_image = data['lmain']['image']
                
                # Loss Calculation
                l1_loss = torch.mean(torch.abs(rendered_image - ground_truth_image))
                ssim_loss = 1.0 - ssim(rendered_image, ground_truth_image)
                total_loss = 0.8 * l1_loss + 0.2 * ssim_loss
                
                # Chamfer Loss (if applicable)
                if cfg.if_chamfer and total_steps > cfg.iter_from:
                    chamfer_loss = compute_chamfer_loss(output['xyz'], data['lmain']['xyz'], cfg.batch_size)
                    total_loss += 0.5 * chamfer_loss
            
            # Backpropagation
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            
            # Logging
            if total_steps % 100 == 0:
                print(f"Step {total_steps}, Loss: {total_loss.item():.4f}")
            
            total_steps += 1
        
        # End of Epoch
        if checkpoint_path and epoch % cfg.checkpoint_interval == 0:
            save_checkpoint(model, optimizer, scheduler, total_steps, checkpoint_path)
        
        if epoch % cfg.render_interval == 0 and epoch > 0:
            render_test_images(model, val_loader, epoch)
        
        if total_steps % cfg.eval_freq == 0:
            validate(model, val_loader)

def generate_ray_bundle(data, N_rand):
    # Sample random pixels and generate ray bundle from data [G].
    return torch.zeros(N_rand, 4)

def compute_chamfer_loss(xyz_l, xyz_r, batch_size):
    # Extract valid points from l_xyz and r_xyz using pts_valid masks
    # Sample 10000 points randomly from each side
    # Compute chamfer_distance between sampled points
    # Accumulate loss and divide by batch size [G].
    return torch.tensor(0.0)

def ssim(rendered, ground_truth):
    # Compute Structural Similarity Index [G].
    return torch.tensor(0.9)

def save_checkpoint(model, optimizer, scheduler, total_steps, checkpoint_path):
    # Save model, optimizer, scheduler, and total_steps to checkpoint_path [G].
    pass

def render_test_images(model, val_loader, epoch):
    # Render test images using val_loader and model [G].
    pass

def validate(model, val_loader):
    # Set model to eval mode, run evaluation, set to train mode [G].
    pass
```

**Parameters:**
- `batch_size`: Number of random pixels sampled per training step [S1, unofficial].
- `lr`: Learning rate for AdamW optimizer [S2, unofficial].
- `wdecay`: Weight decay for AdamW optimizer [S2, unofficial].
- `N_rand`: The number of random rays to sample per batch, taken from `args.N_rand` [S4, unofficial].
- `use_batching`: Boolean flag set to `not args.no_batching` [S4, unofficial].
- `lr_scheduler_gamma`: Gamma factor for the LambdaLR scheduler [S1, unofficial].
- `lr_scheduler_step_size`: Step size for the LambdaLR scheduler exponent [S1, unofficial].
- `checkpoint_interval`: Frequency of saving checkpoints in epochs [S1, unofficial].
- `render_interval`: Frequency of rendering test images in epochs [S1, unofficial].
- `pct_start`: Percentage of total steps for linear warmup in OneCycleLR scheduler, default 0.01 [S2, unofficial].

**Edge Cases and Pitfalls:**
- **StopIteration:** Handle iterator reset when epoch ends [S2, unofficial].
- **Precision:** Use `GradScaler` for mixed precision training to avoid overflow/underflow [S2, unofficial].
- **Boundaries:** Set near/far clipping planes correctly based on dataset type to avoid rendering artifacts [S4, unofficial].
- **Chamfer Loss:** Only compute if `if_chamfer` is true and `iteration > iter_from` to avoid early instability [S2, unofficial].

## Subtopics

### [MVDream Multi-View Diffusion Guidance](6345-mvdream-multi-view-diffusion-guidance.md)
MVDream is a guidance method that fine-tunes Stable Diffusion with 3D-aware components trained on Objaverse to improve multi-view consistency and alleviate the Janus problem in text-to-3D generation. It provides gradient guidance for 3D optimization by encoding RGB images and camera poses into a multi-view diffusion model, predicting noise, and stepping the DDIM scheduler. Unlike standard Stable Diffusion guidance which treats views independently, MVDream explicitly conditions on camera poses to enforce geometric coherence across multiple viewpoints.

### [Diffusion-Based Guidance for Radiance Field Optimization](8117-diffusion-based-guidance-for-radiance-field-optimization.md)
Diffusion-Based Guidance for Radiance Field Optimization uses the score function of a pre-trained 2D diffusion model to provide gradient signals that guide the optimization of a differentiable radiance field parametrization $z = g(\theta)$ towards the mode of a conditional probability distribution $p(z_t | y)$. It solves the problem of generating or refining 3D scenes from limited 2D inputs (such as text prompts or single images) by leveraging the rich semantic prior of diffusion models without fine-tuning the diffusion network itself. It sets itself apart from direct sampling methods like Diffusion Posterior Sampling (DPS) by optimizing the 3D representation parameters directly via backpropagation through the rendering function, rather than solving an inverse problem in the latent space of the diffusion model.

### [Specific Architecture Training Procedures](18781-specific-architecture-training-procedures.md)
Specific Architecture Training Procedures define the optimization loops and configuration strategies required to train distinct radiance field architectures, addressing their unique convergence challenges and data requirements [G]. Unlike generic training loops, these methods often decouple network stages or employ specialized loss functions (e.g., latent code regression) to resolve instabilities inherent in joint optimization or conditional generation [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Measured Performance:** Not given in the sources [G].
- **Scaling:** Not given in the sources [G].
- **Strengths:** Not given in the sources [G].
- **Limitations:** Not given in the sources [G].
- **When to Use:** Not given in the sources [G].
- **When Not to Use:** Not given in the sources [G].

## Background
Not given in the sources [G].

## Sources
[S1] Shreyas120/l3d_assignment3, https://github.com/Shreyas120/l3d_assignment3, fetched 2026-10-26 (unofficial)
[S2] YaourtB/GPS_plus, https://github.com/YaourtB/GPS_plus, fetched 2026-10-27 (unofficial)
[S3] Fhz2346/3D-Gaussian-Splatting, https://github.com/Fhz2346/3D-Gaussian-Splatting, fetched 2026-10-27 (unofficial)
[S4] NeRF: A Volume Rendering Perspective | Yue Yu - GitHub Pages, https://yconquesty.github.io/blog/ml/nerf/nerf_rendering.html, fetched 2026-10-29 (unofficial)
[S5] Neural Light Field Estimation for Street Scenes with Differentiable Virtual Object Insertion, https://doi.org/10.1007/978-3-031-20086-1_22, fetched 2026-10-30
[S6] nortonBryan/Clear-plenoxels, https://github.com/nortonBryan/Clear-plenoxels, fetched 2026-10-27 (unofficial)
[S7] NeRF in detail: Learning to sample for view synthesis, https://doi.org/10.48550/arxiv.2106.05264, fetched 2026-10-27 (unofficial)
[S8] Few-shot NeRF by Adaptive Rendering Loss Regularization, https://core.ac.uk/download/708671746.pdf, fetched 2026-10-30
[S9] Yang-SyZng/AVM-GS, https://github.com/Yang-SyZng/AVM-GS, fetched 2026-10-27 (unofficial)
[S10] Single-Stage Diffusion NeRF: A Unified Approach to 3D Generation and Reconstruction, https://doi.org/10.1109/iccv51070.2023.00229, fetched 2026-10-29
[S11] City-on-Web: Real-Time Neural Rendering of Large-Scale Scenes on the Web, https://doi.org/10.1007/978-3-031-72970-6_22, fetched 2026-10-26
[S12] IReNe: Instant Recoloring of Neural Radiance Fields, https://openaccess.thecvf.com/content/CVPR2024/papers/Mazzucchelli_IReNe_Instant_Recoloring_of_Neural_Radiance_Fields_CVPR_2024_paper.pdf, fetched 2026-10-29
[S13] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S14] RS-NeRF: Neural Radiance Fields from Rolling Shutter Images, https://arxiv.org/abs/2407.10267v1, fetched 2026-10-26
[S15] Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems, https://arxiv.org/abs/2409.05310v1, fetched 2026-10-26
[S16] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
