# Diffusion Sampling and Denoising Mechanisms
## Overview
This family defines the algorithms and network architectures used to invert the forward diffusion process, recovering clean latent representations of radiance fields from noisy inputs [S1]. It solves the problem of generating or reconstructing 3D scenes by iteratively denoising a latent volume or code [S1]. It differs from two-stage methods by jointly optimizing scene codes, diffusion prior parameters, and decoder parameters in a single training stage [S1].

## Shared principles
The method operates on a latent space $x$ (e.g., scene codes or triplanes) and a noise schedule defined by timesteps $t \in \{1, \dots, T\}$ [S1]. The forward process adds Gaussian noise to a clean sample $x_0$ to produce $x_t$:
$$ x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon, \quad \epsilon \sim \mathcal{N}(0, I) $$
where $\bar{\alpha}_t$ and $\sigma_t$ follow standard diffusion schedules [G].

The core mechanism uses unconditional score prediction combined with rendering loss gradients to correct the denoising output $\hat{x}$ [S1]. Sampling proceeds from $t=T$ down to $t=0$ [S1]. The transition $x_t \to x_{t-1}$ generally follows the form:
$$ x_{t-1} = \mu_\theta(x_t, t) + \sigma_t \epsilon $$
where $\mu_\theta$ is the mean prediction and $\sigma_t$ controls stochasticity [G].

Classifier-Free Guidance (CFG) is a shared steering mechanism that amplifies the difference between conditional and unconditional noise predictions to steer generation toward target conditions [8118-ddim-sampling-with-classifier-free-guidance.md].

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
    
    sqrt_alphas_cumprod = torch.sqrt(scheduler.ddim_alphas) if not use_original_steps else scheduler.sqrt_alphas_cumprod
    sqrt_one_minus_alphas_cumprod = scheduler.ddim_sqrt_one_minus_alphas if not use_original_steps else scheduler.sqrt_one_minus_alphas_cumprod
    ddim_alphas = scheduler.ddim_alphas if not use_original_steps else scheduler.alphas_cumprod
    ddim_alphas_prev = scheduler.ddim_alphas_prev if not use_original_steps else scheduler.alphas_cumprod_prev
    
    time_range = np.flip(timesteps)
    total_steps = len(time_range)
    x_t = x_T.clone()
    
    for i, t in enumerate(time_range):
        ts = torch.full((batch_size,), t, device=device, dtype=torch.long)
        index = total_steps - i - 1
        
        if mask is not None:
            assert x0 is not None, "x0 must be provided for inpainting"
            img_orig = q_sample(x0, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, ts)
            x_t = img_orig * mask + (1.0 - mask) * x_t
            
        if unconditional_guidance_scale != 1.0:
            x_in = torch.cat([x_t] * 2)
            t_in = torch.cat([ts] * 2)
            c_in = torch.cat([c_uncond, c])
            model_output = model.apply_model(x_in, t_in, c_in)
            e_t_uncond, noise_pred = torch.chunk(model_output, 2)
            noise_pred = e_t_uncond + unconditional_guidance_scale * (noise_pred - e_t_uncond)
        else:
            noise_pred = model.apply_model(x_t, ts, c)
            
        e_t = noise_pred
        a_t = sqrt_alphas_cumprod[t]
        sqrt_one_minus_at = sqrt_one_minus_alphas_cumprod[t]
        pred_x0 = (x_t - sqrt_one_minus_at * e_t) / a_t
        
        if quantize_denoised:
            pred_x0 = model.first_stage_model.quantize(pred_x0)
            
        a_prev = torch.sqrt(ddim_alphas_prev[index])
        sigma_t = scheduler.ddim_sigmas[index] if not use_original_steps else 0.0
        dir_xt = torch.sqrt(torch.clamp(1.0 - a_prev**2 - sigma_t**2, min=0.0)) * e_t
        noise = sigma_t * torch.randn_like(x_t) * temperature
        if noise_dropout > 0:
            mask_noise = torch.bernoulli(torch.full_like(noise, 1.0 - noise_dropout))
            noise = noise * mask_noise
        x_prev = a_prev * pred_x0 + dir_xt + noise
        x_t = x_prev
        
    return x_t, pred_x0
```

## Subtopics

### [DDIM Sampling with Classifier-Free Guidance](8118-ddim-sampling-with-classifier-free-guidance.md)
DDIM Sampling with Classifier-Free Guidance is a deterministic (or stochastic) reverse diffusion process that generates or refines latent representations by iteratively denoising from $t=T$ to $t=0$ [8118-ddim-sampling-with-classifier-free-guidance.md]. It differs from DDPM by skipping intermediate noise steps to allow fewer sampling iterations while maintaining sample quality, and it employs CFG to steer generation toward conditional inputs by amplifying the difference between conditional and unconditional noise predictions [8118-ddim-sampling-with-classifier-free-guidance.md]. This method is used in diffusion-based guidance for radiance field optimization to refine NeRF renderings or generate 3D structures from sparse views [8118-ddim-sampling-with-classifier-free-guidance.md].

### [DDPM Denoise Function Network](11102-ddpm-denoise-function-network.md)
The DDPM Denoise Function Network is a neural network architecture that predicts the noise component $\epsilon_\theta(x_t, t)$ or velocity for a 3D radiance field latent code $x_t$ at timestep $t$, enabling diffusion-based generation and optimization of volumetric scenes [11102-ddpm-denoise-function-network.md]. It differs from sibling methods by specifically employing a symmetric 8-layer 3D convolutional encoder-decoder structure designed for voxel-grid latents, and supports rendering-guided steering where gradients from volumetric rendering are backpropagated to update the denoised field estimate during sampling [11102-ddpm-denoise-function-network.md].

### Image-Guided Sampling
#### definition
- [S1] A sampling method that guides the denoising process of a diffusion model using gradients of the rendering loss against known observations to reconstruct 3D scenes from images.
#### step
- [S1] Combine guidance gradients $g$ with unconditional score prediction as a correction to the denoising output $\hat{x}$: $\hat{x} \leftarrow \hat{x} - \lambda_{gd}(t) g$.
- [S1] Use a predictor-corrector sampler to solve for $x(0)$ by alternating between a DDIM step and multiple Langevin correction steps.
#### parameter
- [S1] $\omega$: Hyperparameter for SNR-based weighting, chosen as 0.5 or 0.25.
- [S1] $\lambda_{gd}$: Guidance scale used to combine guidance gradients with unconditional score prediction.

## Background
In the context of 3D radiance fields, diffusion models were adapted to learn priors over scene representations (such as triplanes or voxel codes) to enable single-stage generation and reconstruction [S1]. The integration of diffusion sampling with differentiable rendering allows for test-time reconstruction from images by guiding the latent denoising process with rendering gradients [S1]. This approach contrasts with two-stage methods that train autoencoders separately from the diffusion prior [S1].

## Sources
[S1] Single-Stage Diffusion NeRF: A Unified Approach to 3D Generation and Reconstruction, https://doi.org/10.1109/iccv51070.2023.00229, fetched 2026-10-29
