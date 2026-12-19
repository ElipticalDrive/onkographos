# Gaussian Splatting Training with SDS Loss

Also called: SDS-based Gaussian Splatting Training, Score Distillation Sampling for 3D Gaussian Splatting

## Overview
This method optimizes 3D Gaussian primitives using a pre-trained Stable Diffusion 2.1 model as a perceptual prior via Score Distillation Sampling (SDS) [S1, unofficial]. It differs from supervised training loops by minimizing the SDS loss between rendered Gaussian images and the diffusion model's predicted noise, enabling reconstruction from text prompts or sparse views where ground-truth RGB is unavailable [G].

## How it works
**Inputs:**
- Initial 3D Gaussian point cloud [S1, unofficial].
- Text prompt describing the scene [S1, unofficial].
- Stable Diffusion 2.1 components: VAE, tokenizer, text encoder, UNet, DDIM scheduler [S1, unofficial].
- Camera parameters for rendering [S1, unofficial].

**Outputs:**
- Optimized Gaussian parameters: `means`, `colours`, `pre_act_opacities`, `pre_act_scales` [S1, unofficial].

**Data Structures:**
The scene is represented by a `Scene` object containing `Gaussians` [S1, unofficial]. Each Gaussian $i$ stores:
- `means_3D`: $(N, 3)$ tensor of 3D coordinates [S1, unofficial].
- `quats`: $(N, 4)$ tensor of unit quaternions for rotation [S1, unofficial].
- `pre_act_scales`: $(N, 3)$ tensor of log-scales [S1, unofficial].
- `pre_act_opacities`: $(N, 1)$ tensor of log-opacities [S1, unofficial].
- `colours`: $(N, 3)$ tensor of RGB values or SH coefficients [S1, unofficial].

**Rendering Pipeline (Gaussian Splatting):**
1. **Projection:** Project 3D means to screen space: $\mathbf{m}_{2D} = \text{transform\_points\_screen}(\mathbf{m}_{3D})[..., :-1]$ [S1, unofficial]. Compute 3D covariance $\mathbf{C}_{3D}$ from quaternions and scales [S1, unofficial]. Compute 2D covariance: $\mathbf{C}_{2D} = \mathbf{J} \mathbf{W} \mathbf{C}_{3D} \mathbf{W}^T \mathbf{J}^T$, where $\mathbf{J}$ is the projection Jacobian and $\mathbf{W}$ is the view rotation [S1, unofficial]. Add blur: $\mathbf{C}_{2D}[0,0] \leftarrow \mathbf{C}_{2D}[0,0] + 0.3$, $\mathbf{C}_{2D}[1,1] \leftarrow \mathbf{C}_{2D}[1,1] + 0.3$ [S1, unofficial].
2. **Evaluation:** For each pixel $\mathbf{p}$, compute Mahalanobis distance: $E = -0.5 (\mathbf{p} - \mathbf{m}_{2D})^T \mathbf{C}_{2D}^{-1} (\mathbf{p} - \mathbf{m}_{2D})$ [S1, unofficial]. Compute alpha: $\alpha_i = \min(0.99, \max(0, \sigma(\text{pre\_act\_opacity}_i) \cdot \exp(\min(0, E))))$ [S1, unofficial]. (The code clamps negative exponents to zero for numerical stability) [S1, unofficial].
3. **Compositing:** Sort Gaussians by depth. Compute transmittance $T_i = \prod_{j<i} (1-\alpha_j)$ using cumulative product, clamping values $<10^{-4}$ to $0.0$ [S1, unofficial]. Render color $C = \sum_i T_i \alpha_i c_i$ with background $(0.0, 0.0, 0.0)$ [S1, unofficial].

**SDS Loss Computation:**
1. **Encode:** Normalize rendered image $I \in [0,1]$ to $[-1,1]$ [S1, unofficial]. Encode via VAE, sample latent, scale by `vae.config.scaling_factor` [S1, unofficial].
2. **Text Embedding:** Tokenize prompt with `padding="max_length"`, pass through text encoder [S1, unofficial].
3. **Noise Prediction:** Sample timestep $t_{step} \sim U[\text{min\_step}, \text{max\_step}]$ where $\text{min\_step} = 0.02 \cdot T$ and $\text{max\_step} = 0.98 \cdot T$ ($T$ is total timesteps) [S1, unofficial]. Add noise $\epsilon \sim \mathcal{N}(0,1)$ to scaled latents. Predict noise $\hat{\epsilon}_\theta$ using UNet [S1, unofficial].
4. **Loss:** Compute SDS loss $L_{SDS} = \mathbb{E}_{t_{step}, \epsilon} [ w(t_{step}) (\hat{\epsilon}_\theta - \epsilon) \cdot \epsilon ]$ [G].

**Optimization Loop:**
1. Initialize Gaussians from point cloud with `isotropic=True` [S1, unofficial].
2. Enable gradient tracking for `means`, `colours`, `pre_act_opacities`, `pre_act_scales` [S1, unofficial].
3. Render scene with background $(0.0, 0.0, 0.0)$, image size from dataset, and `per_splat` count [S1, unofficial].
4. Compute $L_{SDS}$ using the diffusion model [S1, unofficial].
5. Backpropagate, optimizer step, and zero gradients [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

def tokenize_prompt(prompt, tokenizer):
    inputs = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt")
    return inputs.input_ids

def get_random_camera():
    # Returns a camera object implementing transform_points_screen(means_3D)
    # Standard implementation projects world coordinates to screen space
    pass

def visualize(gaussians, iteration):
    # Standard implementation renders or saves the current Gaussian state
    pass

def train_gaussian_splatting_sds(gaussians, scene, diffusion_model, prompt, num_iterations=1000):
    optimizer = torch.optim.Adam([
        {'params': gaussians.pre_act_opacities, 'lr': 0.01},
        {'params': gaussians.pre_act_scales, 'lr': 0.01},
        {'params': gaussians.colours, 'lr': 0.01},
        {'params': gaussians.means, 'lr': 0.001}
    ], eps=1e-15)

    vae = diffusion_model.vae
    text_encoder = diffusion_model.text_encoder
    unet = diffusion_model.unet
    scheduler = diffusion_model.scheduler
    tokenizer = AutoTokenizer.from_pretrained("stabilityai/stable-diffusion-2-1-base")

    input_ids = tokenize_prompt(prompt, tokenizer)
    text_embeddings = text_encoder(input_ids)[0]

    min_step = 0.02 * scheduler.config.num_train_timesteps
    max_step = 0.98 * scheduler.config.num_train_timesteps

    for i in range(num_iterations):
        optimizer.zero_grad()
        camera = get_random_camera()
        rendered_image = scene.splat(camera, gaussians.means, gaussians.z_vals,
                                     gaussians.quats, gaussians.scales,
                                     gaussians.colours, gaussians.opacities,
                                     img_size=(512, 512))

        img_normalized = 2.0 * rendered_image - 1.0
        with torch.no_grad():
            latent_dist = vae.encode(img_normalized)
            latents = latent_dist.mode() * vae.config.scaling_factor

        t_step = torch.randint(int(min_step), int(max_step), (1,)).item()
        noise = torch.randn_like(latents)
        latents_noisy = scheduler.add_noise(latents, noise, t_step)

        with torch.no_grad():
            noise_pred = unet(latents_noisy, t_step, text_embeddings).sample

        alpha_t = scheduler.alphas_cumprod[t_step]
        sigma_t = torch.sqrt((1 - alpha_t) / alpha_t)
        w_t = (1 - alpha_t) / (sigma_t ** 2)
        loss = torch.mean(w_t * (noise_pred - noise) ** 2)

        loss.backward()
        optimizer.step()

        if i % 20 == 0:
            visualize(gaussians, i)
```

**Parameters:**
- Learning rates: `pre_act_opacities`=0.01, `pre_act_scales`=0.01, `colours`=0.01, `means`=0.001 [S1, unofficial].
- Optimizer: Adam ($\epsilon=10^{-15}$) [S1, unofficial].
- Training iterations: 1000 [S1, unofficial].
- SDS Guidance scale: 100 [S1, unofficial].
- SDS Inference steps: 50 [S1, unofficial].
- SDS Timestep range: $[0.02 \cdot T, 0.98 \cdot T]$ [S1, unofficial].
- Precision: `torch.float32` [S1, unofficial].

**Edge Cases:**
- **Degenerate Gaussians:** If scales become too small, numerical instability may occur in covariance inversion [G]. Clamping alphas to $[0, 0.99]$ and transmittance to $>10^{-4}$ helps [S1, unofficial].
- **Gradient Flow:** The rendering pipeline must be differentiable [G]. The VAE and UNet are frozen; gradients flow only through the Gaussian parameters [G].
- **Memory:** Rendering all Gaussians at once may exceed VRAM [G]. Use `per_splat` batching if necessary [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Dominated by the diffusion model inference (UNet forward pass) per iteration [G]. Rendering is $O(N \cdot H \cdot W)$ but optimized via spatial hashing [G].
- **Memory Complexity:** $O(N)$ for Gaussian storage [G]. Diffusion model requires significant VRAM (~10-20GB for SD 2.1) [G].
- **Strengths:** Enables 3D reconstruction from single images or text prompts without 3D data [G]. High fidelity due to strong prior [G].
- **Limitations:** Slow convergence compared to supervised methods [G]. Requires careful tuning of SDS weights and timestep ranges [G]. Prone to "over-saturation" or artifacts if guidance scale is too high [G].
- **When to use:** Single-view reconstruction, text-to-3D, or when ground-truth 3D data is unavailable [G].
- **When not to use:** Multi-view supervised reconstruction where photometric loss is sufficient and faster [G].

## Background
Originated from the application of Score Distillation Sampling (SDS) to 3D Gaussian Splatting, adapting the technique from DreamFusion and Text-to-3D to the Gaussian primitive representation [G]. The specific implementation details are derived from ShashwatChawla/Diffusion-guided-3D-Representations [S1, unofficial].

## Sources
[S1] ShashwatChawla/Diffusion-guided-3D-Representations, https://github.com/ShashwatChawla/Diffusion-guided-3D-Representations, fetched 2026-10-27 (unofficial)
