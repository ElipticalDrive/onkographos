# DDIM Sampling with Classifier-Free Guidance

Also called: Denoising Diffusion Implicit Models, DDIM Sampling, DDIM Sampling Step (with CFG & v-parameterization)

## Overview
DDIM Sampling with Classifier-Free Guidance (CFG) is a deterministic (or stochastic) reverse diffusion process that generates or refines latent representations (e.g., voxel grids, triplanes, or scene codes) by iteratively denoising from $t=T$ to $t=0$ [S1, S2, unofficial]. It differs from DDPM by skipping intermediate noise steps to allow fewer sampling iterations while maintaining sample quality, and it employs CFG to steer generation toward conditional inputs by amplifying the difference between conditional and unconditional noise predictions [S2, unofficial]. This method is used in diffusion-based guidance for radiance field optimization to refine NeRF renderings or generate 3D structures from sparse views [S1, unofficial][S3].

## How it works
**Inputs:**
- $x_T$: Initial latent noise tensor of shape $(B, C, H, W)$ or $(B, C, D, H, W)$, sampled from $\mathcal{N}(0, I)$ or provided [S1, S2, unofficial].
- $c$: Conditional input (e.g., text embeddings, image features) [S1, S2, unofficial].
- $c_{\text{uncond}}$: Unconditional input (e.g., empty text embedding, null features) [S1, S2, unofficial].
- `unconditional_guidance_scale` ($s$): Scalar multiplier for CFG (default 1.0 disables guidance) [S2, unofficial].
- `timesteps`: Array of discrete timesteps to traverse, typically derived from the full DDPM schedule [S2, unofficial].
- `eta` ($\eta$): Stochasticity parameter (default 0.0 for deterministic DDIM) [S2, unofficial].
- `mask` (optional): Inpainting mask tensor [S2, unofficial].
- $x_0$ (optional): Original clean sample for inpainting [S2, unofficial].
- `temperature` ($\tau$): Noise scaling factor (default 1.0) [S2, unofficial].
- `noise_dropout` ($p$): Probability of zeroing noise (default 0.0) [S2, unofficial].
- `quantize_denoised`: Boolean flag to quantize $\hat{x}_0$ (default False) [S2, unofficial].
- `use_original_steps`: Boolean to choose between DDPM or DDIM timestep arrays (default False) [S2, unofficial].

**Data Structures:**
- **Scheduler Buffers**: Precomputed tensors registered on the device (e.g., CUDA) matching the timestep dimension:
  - `betas`: Variance schedule coefficients $\beta_t$ [S2, unofficial].
  - `alphas_cumprod`: Cumulative product $\bar{\alpha}_t = \prod_{i=1}^t (1 - \beta_i)$ [S2, unofficial].
  - `sqrt_alphas_cumprod`: $\sqrt{\bar{\alpha}_t}$ [S2, unofficial].
  - `sqrt_one_minus_alphas_cumprod`: $\sqrt{1 - \bar{\alpha}_t}$ [S2, unofficial].
  - `ddim_alphas`: $\bar{\alpha}_t$ for DDIM steps [S2, unofficial].
  - `ddim_alphas_prev`: $\bar{\alpha}_{t-1}$ for DDIM steps [S2, unofficial].
  - `ddim_sigmas`: $\sigma_t$ for DDIM steps, computed via `make_ddim_sampling_parameters` [S2, unofficial].
  - `ddim_sqrt_one_minus_alphas`: $\sqrt{1 - \bar{\alpha}_t}$ for DDIM steps [S2, unofficial].
  All are `torch.float32` tensors [S2, unofficial].

**Parameters:**
- `num_inference_steps`: Number of sampling steps (default 50) [S1, unofficial].
- `guidance_scale`: CFG scale (default 7.5 for sampling, 100 for refinement/training) [S1, unofficial].
- `ddim_eta`: Controls stochasticity (default 0.0) [S2, unofficial].

**Steps:**
1. **Initialize Schedule**:
   - Compute `ddim_timesteps` from the full DDPM timesteps using `make_ddim_timesteps` (method: 'uniform' or 'old') [S2, unofficial].
   - Compute `alphas`, `alphas_prev`, and `sigmas` using `make_ddim_sampling_parameters` with `alphacums` (cumulative alphas), `ddim_timesteps`, and `eta` [S2, unofficial].
   - Register derived buffers (`sqrt_alphas_cumprod`, etc.) on the device [S2, unofficial].

2. **Initialize Latent**:
   - If $x_T$ is not provided, sample $x_T \sim \mathcal{N}(0, I)$ with shape $(B, C, H, W)$ [S1, S2, unofficial].

3. **Iterate Backwards**:
   - Set `time_range` to the reversed `ddim_timesteps` [S2, unofficial].
   - Let `total_steps` be the length of `time_range` [S2, unofficial].
   - For $i$ from 0 to `total_steps` - 1:
     - Let $t$ be `time_range[i]` [S2, unofficial].
     - Let `index` = `total_steps` - $i$ - 1 [S2, unofficial].
     - Create timestep tensor $t_s = \text{full}((B,), t, \text{dtype}=\text{long})$ [S2, unofficial].
     - **Inpainting Mask (if provided)**:
       - Assert $x_0$ is provided [S2, unofficial].
       - Compute $x_{\text{orig}} = q_{\text{sample}}(x_0, \sqrt{\bar{\alpha}_{t_s}}, \sqrt{1-\bar{\alpha}_{t_s}}, t_s)$ [S2, unofficial].
       - Update $x_t = x_{\text{orig}} \cdot \text{mask} + (1 - \text{mask}) \cdot x_t$ [S2, unofficial].
     - **Dynamic Guidance (if provided)**:
       - If `ucg_schedule` is provided, set `unconditional_guidance_scale` = `ucg_schedule[i]` [S2, unofficial].
     - **Predict Noise with CFG**:
       - If `unconditional_guidance_scale` $\neq 1.0$:
         - Concatenate inputs: $x_{\text{in}} = [x_t; x_t]$, $t_{\text{in}} = [t_s; t_s]$, $c_{\text{in}} = [c_{\text{uncond}}; c]$ [S2, unofficial].
         - Compute model output: $m = \text{model}(x_{\text{in}}, t_{\text{in}}, c_{\text{in}})$ [S2, unofficial].
         - Split: $e_{\text{uncond}}, \epsilon_{\text{cond}} = \text{chunk}(m, 2)$ [S2, unofficial].
         - Apply CFG: $\epsilon_t = e_{\text{uncond}} + s \cdot (\epsilon_{\text{cond}} - e_{\text{uncond}})$ [S2, unofficial].
       - Else:
         - $\epsilon_t = \text{model}(x_t, t_s, c)$ [S2, unofficial].
     - **Parameterization Adjustment**:
       - If v-parameterization is used, convert model output to noise: $e_t = \text{predict\_eps\_from\_z\_and\_v}(x_t, t_s, \text{model\_output})$ [S2, unofficial].
       - Else, $e_t = \text{model\_output}$ [S2, unofficial].
     - **Score Corrector (if provided)**:
       - If `score_corrector` is not None, modify $e_t$: $e_t = \text{score\_corrector.modify\_score}(\dots)$ [S2, unofficial].
       - Note: `score_corrector` requires eps parameterization [S2, unofficial].
     - **Predict Clean Sample**:
       - Let $a_t = \sqrt{\bar{\alpha}_t}$, $\sqrt{1-a_t^2} = \sqrt{1-\bar{\alpha}_t}$ [S2, unofficial].
       - If not v-parameterization: $\hat{x}_0 = \frac{x_t - \sqrt{1-a_t^2} \cdot e_t}{a_t}$ [S2, unofficial].
       - Else: $\hat{x}_0 = \text{predict\_start\_from\_z\_and\_v}(x_t, t_s, \text{model\_output})$ [S2, unofficial].
     - **Quantize (if enabled)**:
       - If `quantize_denoised`, $\hat{x}_0 = \text{quantize}(\hat{x}_0)$ [S2, unofficial].
     - **Compute Next Latent**:
       - Let $a_{\text{prev}} = \sqrt{\bar{\alpha}_{t-1}}$ (from `ddim_alphas_prev[index]`) [S2, unofficial].
       - Let $\sigma_t = \text{ddim\_sigmas[index]}$ (or 0.0 if `use_original_steps`) [S2, unofficial].
       - Compute direction: $d_{xt} = \sqrt{\max(1 - a_{\text{prev}}^2 - \sigma_t^2, 0)} \cdot e_t$ [S2, unofficial].
       - Sample noise: $\epsilon \sim \mathcal{N}(0, I)$ [S2, unofficial].
       - Scale noise: $\epsilon_{\text{scaled}} = \sigma_t \cdot \epsilon \cdot \tau$ [S2, unofficial].
       - Apply dropout: If `noise_dropout` > 0, $\epsilon_{\text{scaled}} = \epsilon_{\text{scaled}} \cdot \text{bernoulli}(1 - \text{noise\_dropout})$ [S2, unofficial].
       - Update: $x_{t-1} = a_{\text{prev}} \cdot \hat{x}_0 + d_{xt} + \epsilon_{\text{scaled}}$ [S2, unofficial].
       - Set $x_t = x_{t-1}$ [S2, unofficial].
     - **Record Intermediates**:
       - If `index` % `log_every_t` == 0 or `index` == `total_steps` - 1, store $x_t$ and $\hat{x}_0$ [S2, unofficial].

4. **Output**:
   - Return $x_0$ (final latent) and $\hat{x}_0$ (predicted clean sample at $t=0$) [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def make_ddim_timesteps(ddim_discr_method, num_ddim_timesteps, num_ddpm_timesteps):
    """Generate DDIM timesteps from DDPM schedule."""
    if ddim_discr_method == 'uniform':
        c = num_ddpm_timesteps // num_ddim_timesteps
        return np.asarray(list(range(0, num_ddpm_timesteps, c)))
    elif ddim_discr_method == 'old':
        return np.asarray(list(range(num_ddpm_timesteps, 0, -1)))
    else:
        raise ValueError(f"Unsupported ddim_discr_method: {ddim_discr_method}")

def make_ddim_sampling_parameters(alphacums, ddim_timesteps, eta):
    """Compute alphas_prev and sigmas for DDIM sampling."""
    alphas = alphacums[ddim_timesteps]
    alphas_prev = np.asarray([alphacums[0]] + alphacums[ddim_timesteps[:-1]].tolist())
    sigmas = eta * np.sqrt((1 - alphas_prev) / (1 - alphas) * (1 - alphas / alphas_prev))
    return alphas, alphas_prev, sigmas

def q_sample(x_start, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, timestep):
    """Forward diffusion step for inpainting."""
    alpha_t = sqrt_alphas_cumprod[timestep].view(-1, 1, 1, 1)
    sqrt_one_minus_alpha_t = sqrt_one_minus_alphas_cumprod[timestep].view(-1, 1, 1, 1)
    return alpha_t * x_start + sqrt_one_minus_alpha_t * torch.randn_like(x_start)

def ddim_sample_with_cfg(model, scheduler, x_T, c, c_uncond, unconditional_guidance_scale, 
                         timesteps, eta=0.0, mask=None, x0=None, temperature=1.0, 
                         noise_dropout=0.0, quantize_denoised=False, use_original_steps=False):
    """
    DDIM Sampling with Classifier-Free Guidance.
    
    Args:
        model: Neural network with apply_model(x, t, c) method.
        scheduler: Object containing ddim_alphas, ddim_alphas_prev, ddim_sigmas, etc.
        x_T: Initial latent noise.
        c: Conditional embedding.
        c_uncond: Unconditional embedding.
        unconditional_guidance_scale: CFG scale s.
        timesteps: Array of timesteps to traverse.
        eta: Stochasticity parameter.
        mask: Inpainting mask.
        x0: Original clean sample for inpainting.
        temperature: Noise scaling factor.
        noise_dropout: Probability of zeroing noise.
        quantize_denoised: Whether to quantize pred_x0.
        use_original_steps: Whether to use DDPM schedule buffers.
        
    Returns:
        x_0: Final denoised latent.
        pred_x0: Predicted clean sample at t=0.
    """
    device = x_T.device
    batch_size = x_T.shape[0]
    
    # Select schedule buffers based on use_original_steps flag
    if not use_original_steps:
        sqrt_alphas_cumprod = torch.sqrt(scheduler.ddim_alphas)
        sqrt_one_minus_alphas_cumprod = scheduler.ddim_sqrt_one_minus_alphas
        ddim_alphas = scheduler.ddim_alphas
        ddim_alphas_prev = scheduler.ddim_alphas_prev
        ddim_sigmas = scheduler.ddim_sigmas
    else:
        sqrt_alphas_cumprod = scheduler.sqrt_alphas_cumprod
        sqrt_one_minus_alphas_cumprod = scheduler.sqrt_one_minus_alphas_cumprod
        ddim_alphas = scheduler.alphas_cumprod
        ddim_alphas_prev = scheduler.alphas_cumprod_prev
        ddim_sigmas = torch.zeros_like(scheduler.ddim_sigmas) # Original steps use sigma=0 for deterministic DDIM-like behavior if not specified otherwise, but here we follow the logic of using sigmas if available. 
        # Note: In the reference code, if use_original_steps is True, sigma_t is set to 0.0 explicitly in the loop.
    
    time_range = np.flip(timesteps)
    total_steps = len(time_range)
    x_t = x_T.clone()
    
    for i, t in enumerate(time_range):
        ts = torch.full((batch_size,), t, device=device, dtype=torch.long)
        index = total_steps - i - 1
        
        # Inpainting Mask Handling
        if mask is not None:
            assert x0 is not None, "x0 must be provided for inpainting"
            img_orig = q_sample(x0, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, ts)
            x_t = img_orig * mask + (1.0 - mask) * x_t
            
        # Classifier-Free Guidance
        if unconditional_guidance_scale != 1.0:
            x_in = torch.cat([x_t] * 2)
            t_in = torch.cat([ts] * 2)
            c_in = torch.cat([c_uncond, c])
            model_output = model.apply_model(x_in, t_in, c_in)
            e_t_uncond, noise_pred_cond = torch.chunk(model_output, 2)
            noise_pred = e_t_uncond + unconditional_guidance_scale * (noise_pred_cond - e_t_uncond)
        else:
            noise_pred = model.apply_model(x_t, ts, c)
            
        e_t = noise_pred
        
        # Predict x0
        a_t = sqrt_alphas_cumprod[t]
        sqrt_one_minus_at = sqrt_one_minus_alphas_cumprod[t]
        pred_x0 = (x_t - sqrt_one_minus_at * e_t) / a_t
        
        # Quantize if requested
        if quantize_denoised:
            pred_x0 = model.first_stage_model.quantize(pred_x0)
            
        # Compute x_prev
        a_prev = torch.sqrt(ddim_alphas_prev[index])
        if use_original_steps:
            sigma_t = 0.0
        else:
            sigma_t = ddim_sigmas[index]
            
        dir_xt = torch.sqrt(torch.clamp(1.0 - a_prev**2 - sigma_t**2, min=0.0)) * e_t
        noise = sigma_t * torch.randn_like(x_t) * temperature
        
        # Noise Dropout
        if noise_dropout > 0:
            mask_noise = torch.bernoulli(torch.full_like(noise, 1.0 - noise_dropout))
            noise = noise * mask_noise
            
        x_prev = a_prev * pred_x0 + dir_xt + noise
        x_t = x_prev
        
    return x_t, pred_x0
```

## Subtopics

### NeRF Interpolation via DDIM and SLERP
A procedure to generate smooth transitions between 3D samples by interpolating in the diffusion latent space before deterministic decoding [S3]. It samples two initial diffusion latent values $x^{(T)} \sim \mathcal{N}(0, I)$, interpolates them using spherical linear interpolation (SLERP), and passes the interpolated latents through a deterministic solver [S3]. Standard Gaussian diffusion models typically produce non-smooth interpolation results, but models trained with early stopping for sparse-view reconstruction preserve a smoother prior, yielding better generalization and smoother transitions than long unconditional training schedules [S3]. Used in SSDNeRF to interpolate between generated 3D samples [S3].

### DDIM Stochastic Encode
Adds noise to an initial image $x_0$ according to the diffusion process at timestep $t$, using either DDPM or DDIM schedule parameters [S2, unofficial]. It selects schedule parameters based on `use_original_steps` (DDPM vs DDIM alphas), generates noise $\epsilon \sim \mathcal{N}(0, I)$, and computes the noisy latent $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon$ [S2, unofficial].

### DDIM Decode
Decodes a latent representation $x_{\text{latent}}$ into a sample by running the DDIM sampling process from a starting timestep $t_{\text{start}}$ down to 0 [S2, unofficial]. It selects timesteps (DDPM or DDIM array), reverses them, and iteratively calls `p_sample_ddim` to update the latent [S2, unofficial].

### DDIM Sampling for Interpolation
Uses DDIM to sample shapes for interpolation [S4]. Pitfall: DDIM setting produces visually worse-quality meshes compared to DDPM setting [S4]. Typical parameters: 25 steps for cars, 250 for chairs, 25 for planes [S4].

## Operating characteristics
- **Time Complexity**: $O(N \cdot T)$, where $N$ is the number of model evaluations per step (2 if CFG is used, 1 otherwise) and $T$ is the number of sampling steps [S1, S2, unofficial]. DDIM allows significantly fewer steps ($T$) than DDPM while maintaining quality, reducing computational cost [S2, unofficial].
- **Memory Complexity**: $O(C \cdot H \cdot W \cdot B)$ for the latent tensor, plus $O(T)$ for scheduler buffers [S2, unofficial].
- **Measured Performance**: Default `num_inference_steps` is 50, with `guidance_scale` 7.5 for sampling and 100 for refinement/training [S1, unofficial].
- **Strengths**: Deterministic nature (with $\eta=0$) allows exact reconstruction from noise in the limit of infinite steps; CFG improves conditional fidelity; fewer steps than DDPM [S1, S2, unofficial].
- **Limitations**: Standard Gaussian diffusion models can produce non-smooth interpolation results [S3]; DDIM setting may yield worse mesh quality than DDPM for some tasks [S4]; `dynamic_threshold` is not implemented [S2, unofficial]; `score_corrector` requires eps parameterization [S2, unofficial].
- **When to Use**: When fewer sampling steps are desired than DDPM, or when conditional guidance is needed for refinement/generation [S1, S2, unofficial].
- **When Not to Use**: When stochastic diversity is critical and $\eta=0$ is insufficient; when `dynamic_threshold` is required [S2, unofficial].

## Background
DDIM (Denoising Diffusion Implicit Models) was introduced as a deterministic reverse diffusion sampling algorithm that generates samples in fewer steps than standard DDPM by skipping intermediate timesteps [S2, unofficial]. It is widely used in diffusion-based guidance for radiance field optimization, such as in GaussianObject for refining 3D Gaussian splatting representations [S2, unofficial] and in SSDNeRF for 3D generation and reconstruction [S3]. The method builds on the shared principles of diffusion models, including the forward noise addition process and the prediction of noise components [S1, unofficial].

## Sources
[S1] dreamgaussian/dreamgaussian, https://github.com/dreamgaussian/dreamgaussian, fetched 2026-10-27 (unofficial)
[S2] chensjtu/GaussianObject, https://github.com/chensjtu/GaussianObject, fetched 2026-10-27 (unofficial)
[S3] Single-Stage Diffusion NeRF: A Unified Approach to 3D Generation and Reconstruction, https://doi.org/10.1109/iccv51070.2023.00229, fetched 2026-10-29
[S4] 3D Neural Field Generation Using Triplane Diffusion, https://doi.org/10.1109/cvpr52729.2023.02000, fetched 2026-10-26
