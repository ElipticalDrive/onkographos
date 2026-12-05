# Gaussian Splatting Training with SDS Loss

Also called: SDS-based Gaussian Splatting Training, Score Distillation Sampling for 3D Gaussian Splatting

## Overview
This method optimizes 3D Gaussian primitives from unpaired 2D images by leveraging a pre-trained text-to-image diffusion model (Stable Diffusion) as a perceptual prior. It differs from supervised methods like [3D Gaussian Splatting Training Loop](15139-3d-gaussian-splatting-training-loop.md) by not requiring ground-truth RGB images; instead, it minimizes the Score Distillation Sampling (SDS) loss between the rendered Gaussian image and the diffusion model's predicted noise. This enables single-image or sparse-view 3D reconstruction where traditional photometric losses are unavailable.

## How it works
**Inputs:**
- A set of 2D images (either ground truth for hybrid training or random crops for pure SDS).
- A text prompt describing the scene.
- A pre-trained Stable Diffusion 2.1 model (VAE, Text Encoder, UNet, DDIM Scheduler).
- Initial 3D Gaussian point cloud.

**Outputs:**
- Optimized 3D Gaussian parameters: means, colors, opacities, and scales.

**Data Structures:**
The scene is represented by a `Scene` object containing `Gaussians`. Each Gaussian $i$ has:
- `means_3D`: $(N, 3)$ tensor of 3D coordinates.
- `quats`: $(N, 4)$ tensor of unit quaternions for rotation.
- `scales`: $(N, 3)$ tensor of log-scales (stored as `pre_act_scales`).
- `opacities`: $(N, 1)$ tensor of log-opacities (stored as `pre_act_opacities`).
- `colours`: $(N, 3)$ tensor of spherical harmonic coefficients (or RGB).

**Rendering Pipeline (Gaussian Splatting):**
1. **Projection:** Compute 2D means and covariances.
   - Project 3D means to screen space: $\mathbf{m}_{2D} = \text{transform\_points\_screen}(\mathbf{m}_{3D})$.
   - Compute 3D covariance $\mathbf{C}_{3D}$ from quaternions and scales.
   - Compute 2D covariance: $\mathbf{C}_{2D} = \mathbf{J} \mathbf{W} \mathbf{C}_{3D} \mathbf{W}^T \mathbf{J}^T$, where $\mathbf{J}$ is the Jacobian of the projection and $\mathbf{W}$ is the view rotation.
   - Add blur: $\mathbf{C}_{2D}[0,0] += 0.3$, $\mathbf{C}_{2D}[1,1] += 0.3$.
2. **Evaluation:** For each pixel $p$ in image size $(H, W)$:
   - Compute Mahalanobis distance: $E = -0.5 (\mathbf{p} - \mathbf{m}_{2D})^T \mathbf{C}_{2D}^{-1} (\mathbf{p} - \mathbf{m}_{2D})$.
   - Compute alpha: $\alpha_i = \min(0.99, \max(0, \sigma(\text{pre\_act\_opacity}_i) \cdot \exp(E)))$.
3. **Compositing:** Sort Gaussians by depth. Compute transmittance $T_i = \prod_{j<i} (1-\alpha_j)$. Render color $C = \sum_i T_i \alpha_i c_i$.

**SDS Loss Computation:**
1. **Encode:** Normalize rendered image $I \in [0,1]$ to $[-1,1]$. Encode via VAE: $z = \text{VAE\_encode}(I)$. Scale: $z_{scaled} = z \cdot \text{scaling\_factor}$.
2. **Text Embedding:** Tokenize prompt, encode via Text Encoder to get $t$.
3. **Noise Prediction:** Sample timestep $t_{step} \sim U[\text{min\_step}, \text{max\_step}]$. Add noise $\epsilon \sim \mathcal{N}(0,1)$ to $z_{scaled}$. Predict noise $\hat{\epsilon}_\theta(z_{scaled}, t_{step}, t)$ using UNet.
4. **Loss:** Compute SDS loss:
   $$ L_{SDS} = \mathbb{E}_{t_{step}, \epsilon} [ w(t_{step}) (\hat{\epsilon}_\theta - \epsilon) \cdot \epsilon ] $$
   where $w(t_{step})$ is the weighting function (typically derived from the noise schedule).

**Optimization Loop:**
1. Initialize Gaussians from point cloud with `isotropic=True`.
2. Enable gradients for `means`, `colours`, `pre_act_opacities`, `pre_act_scales`.
3. Render image $I_{pred}$ using Gaussian splatting.
4. Compute $L_{SDS}$ using the diffusion model.
5. Backpropagate through the rendering pipeline to update Gaussian parameters.
6. Step optimizer and zero gradients.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline

def train_gaussian_splatting_sds(gaussians, scene, diffusion_model, prompt, num_iterations=1000):
    # Initialize optimizer
    optimizer = torch.optim.Adam([
        {'params': gaussians.pre_act_opacities, 'lr': 0.01},
        {'params': gaussians.pre_act_scales, 'lr': 0.01},
        {'params': gaussians.colours, 'lr': 0.01},
        {'params': gaussians.means, 'lr': 0.001}
    ], eps=1e-15)

    # Load diffusion components
    vae = diffusion_model.vae
    text_encoder = diffusion_model.text_encoder
    unet = diffusion_model.unet
    scheduler = diffusion_model.scheduler
    
    # Text embedding
    inputs = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt")
    text_embeddings = text_encoder(inputs.input_ids)[0]

    for i in range(num_iterations):
        optimizer.zero_grad()
        
        # 1. Render Scene
        # Assume camera is fixed or randomly sampled from dataset
        camera = get_random_camera()
        rendered_image = scene.splat(camera, gaussians.means, gaussians.z_vals, 
                                     gaussians.quats, gaussians.scales, 
                                     gaussians.colours, gaussians.opacities, 
                                     img_size=(512, 512))
        
        # 2. Encode for Diffusion
        # Normalize to [-1, 1]
        img_normalized = 2.0 * rendered_image - 1.0
        # Encode
        with torch.no_grad():
            latent_dist = vae.encode(img_normalized)
            latents = latent_dist.mode() * vae.config.scaling_factor
        
        # 3. Sample Timestep and Noise
        t_step = torch.randint(0, scheduler.config.num_train_timesteps, (1,)).item()
        noise = torch.randn_like(latents)
        latents_noisy = scheduler.add_noise(latents, noise, t_step)
        
        # 4. Predict Noise
        with torch.no_grad():
            noise_pred = unet(latents_noisy, t_step, text_embeddings).sample
        
        # 5. Compute SDS Loss
        # Weighting function w(t) depends on the noise schedule
        # Standard SDS: w(t) = (1 - alpha_t) / sigma_t^2
        # Simplified implementation often uses constant weight or schedule-specific weight
        w_t = compute_sds_weight(t_step, scheduler)
        loss = torch.mean(w_t * (noise_pred - noise) ** 2)
        
        # 6. Backpropagate
        loss.backward()
        optimizer.step()
        
        if i % 20 == 0:
            visualize(gaussians, i)

def compute_sds_weight(t_step, scheduler):
    # Example weighting based on standard SDS formulation
    # w(t) = (1 - alpha_t) / sigma_t^2
    alpha_t = scheduler.alphas_cumprod[t_step]
    sigma_t = torch.sqrt((1 - alpha_t) / alpha_t)
    return (1 - alpha_t) / (sigma_t ** 2)
```

**Parameters:**
- Learning rates: `pre_act_opacities`=0.01, `pre_act_scales`=0.01, `colours`=0.01, `means`=0.001.
- Optimizer: Adam ($\epsilon=10^{-15}$).
- Training iterations: 1000.
- SDS Guidance scale: 100.
- SDS Inference steps: 50.
- SDS Timestep range: $[0.02 \cdot T, 0.98 \cdot T]$.
- Precision: `torch.float32`.

**Edge Cases:**
- **Degenerate Gaussians:** If scales become too small, numerical instability may occur in covariance inversion. Clamping alphas to $[0, 0.99]$ and transmittance to $>10^{-4}$ helps.
- **Gradient Flow:** The rendering pipeline must be differentiable. The VAE and UNet are frozen; gradients flow only through the Gaussian parameters.
- **Memory:** Rendering all Gaussians at once may exceed VRAM. Use `per_splat` batching if necessary.

## Operating characteristics
- **Time Complexity:** Dominated by the diffusion model inference (UNet forward pass) per iteration. Rendering is $O(N \cdot H \cdot W)$ but optimized via spatial hashing.
- **Memory Complexity:** $O(N)$ for Gaussian storage. Diffusion model requires significant VRAM (~10-20GB for SD 2.1).
- **Strengths:** Enables 3D reconstruction from single images or text prompts without 3D data. High fidelity due to strong prior.
- **Limitations:** Slow convergence compared to supervised methods. Requires careful tuning of SDS weights and timestep ranges. Prone to "over-saturation" or artifacts if guidance scale is too high.
- **When to use:** Single-view reconstruction, text-to-3D, or when ground-truth 3D data is unavailable.
- **When not to use:** Multi-view supervised reconstruction where photometric loss is sufficient and faster.

## Background
Originated from the application of Score Distillation Sampling (SDS) to 3D Gaussian Splatting, adapting the technique from [DreamFusion](https://dreamfusion3d.github.io/) and [Text-to-3D](https://text-to-3d.github.io/) to the Gaussian primitive representation. The specific implementation details are derived from [ShashwatChawla/Diffusion-guided-3D-Representations](https://github.com/ShashwatChawla/Diffusion-guided-3D-Representations) [S1, unofficial].

## Sources
[S1] ShashwatChawla/Diffusion-guided-3D-Representations, https://github.com/ShashwatChawla/Diffusion-guided-3D-Representations, fetched 2026-10-27 (unofficial)
