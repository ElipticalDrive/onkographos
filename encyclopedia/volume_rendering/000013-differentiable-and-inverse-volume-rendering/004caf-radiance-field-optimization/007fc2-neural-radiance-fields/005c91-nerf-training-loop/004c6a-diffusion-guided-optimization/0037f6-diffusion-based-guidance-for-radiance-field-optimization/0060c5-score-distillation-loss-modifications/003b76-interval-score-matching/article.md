# Interval Score Matching
Also called: LucidDreamer (ISM)

## Overview
Interval Score Matching (ISM) is a modification to Score Distillation Sampling (SDS) that replaces the standard Denoising Diffusion Probabilistic Model (DDPM) forward process with Denoising Diffusion Implicit Model (DDIM) inversion [S1][S2, unofficial]. It introduces supervision from multiple interval steps of the diffusion process to mitigate the high error associated with one-step reconstruction [S1][S2, unofficial]. It is distinguished from siblings like Renoised Score Distillation (RSD) by its specific use of DDIM inversion to define the noise perturbation target rather than re-noising or standard DDPM sampling [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A radiance field $\Theta$ (e.g., NeRF, 3DGS), a frozen diffusion model $\epsilon_\theta$, a text prompt, and a set of interval steps $\mathcal{T} = \{t_1, t_2, \dots, t_k\}$ within the diffusion timeline [G].
- Output: Gradient $\nabla_\Theta L_{ISM}$ for updating $\Theta$ [G].

**Data Structures:**
- $\mathcal{T}$: A list of integer timesteps $t \in [1, T]$ where $T$ is the total number of diffusion steps [S1][S2, unofficial]. The specific values of $\mathcal{T}$ are not given in the sources [S1][S2, unofficial].

**Method Steps:**
1. **Render:** Render an image or latent $z_0$ from the radiance field $\Theta$ using a camera pose [G].
2. **DDIM Inversion:** Apply DDIM inversion to $z_0$ to obtain noisy latents $z_t$ at each interval step $t \in \mathcal{T}$ [S1][S2, unofficial].
3. **Noise Prediction:** Pass each $z_t$, its timestep $t$, and the text prompt into the frozen diffusion model $\epsilon_\theta$ to predict the noise $\hat{\epsilon}_t$ [G].
4. **Loss Computation:** Compute the loss by comparing the predicted noise $\hat{\epsilon}_t$ with the actual noise added during the DDIM inversion process across all interval steps [S1][S2, unofficial]. The exact mathematical formulation of the loss function combining these interval steps is not given in the sources [S1][S2, unofficial].
5. **Backpropagation:** Backpropagate the loss through the diffusion model and the differentiable renderer to compute $\nabla_\Theta L_{ISM}$ [G].
6. **Update:** Update $\Theta$ using the computed gradient [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interval_score_matching_loss(theta, renderer, diffusion_model, prompt, interval_steps, camera_pose, alpha_bar):
    # Render image/latent from radiance field [G]
    z_0 = renderer.render(theta, camera_pose)
    total_loss = 0.0
    for t in interval_steps:
        # DDIM inversion to obtain noisy latent z_t from z_0 [G]
        z_t = ddim_invert(z_0, t, diffusion_model, prompt, alpha_bar)
        # Predict noise at timestep t [G]
        predicted_noise = diffusion_model.predict_noise(z_t, t, prompt)
        # Compute loss by comparing predicted noise with actual noise across interval steps [S1][S2, unofficial]
        # Extract actual noise from the forward diffusion process [G]
        sqrt_alpha_t = math.sqrt(alpha_bar[t])
        sqrt_one_minus_alpha_t = math.sqrt(1.0 - alpha_bar[t])
        actual_noise = (z_t - sqrt_alpha_t * z_0) / sqrt_one_minus_alpha_t
        loss_t = mean_squared_error(predicted_noise, actual_noise)
        total_loss += loss_t
    return total_loss

def ddim_invert(z_0, t, diffusion_model, prompt, alpha_bar):
    # Standard DDIM inversion process [G]
    # Iteratively applies the reverse diffusion step from t=0 to t=T to get z_t
    z_t = z_0
    for i in range(t):
        # Predict noise at current step [G]
        eps_pred = diffusion_model.predict_noise(z_t, i, prompt)
        # Compute coefficients for DDIM inversion [G]
        alpha_i = alpha_bar[i]
        alpha_next = alpha_bar[i + 1] if i + 1 < len(alpha_bar) else 0.0
        sigma_t = math.sqrt((1.0 - alpha_next) / (1.0 - alpha_i) * (1.0 - alpha_i / alpha_next))
        # Update latent [G]
        z_t = math.sqrt(alpha_next) * (z_t - math.sqrt(1.0 - alpha_i) * eps_pred) / math.sqrt(1.0 - alpha_i) + sigma_t * eps_pred
    return z_t
```

**Edge Cases and Pitfalls:**
- The choice of interval steps $\mathcal{T}$ is critical but not specified in the sources [S1][S2, unofficial].
- DDIM inversion requires the diffusion model to be consistent with the inversion algorithm [G].

## Subtopics

### LucidDreamer
The primary method that introduced ISM. It uses ISM to replace DDPM in SDS with DDIM inversion to improve 3D asset generation quality [S1][S2, unofficial]. See [LucidDreamer](link).

### DDIM Inversion
The mathematical process used to invert the diffusion forward process, allowing for deterministic sampling from noise to data [G]. See [DDIM Inversion](link).

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1][S2, unofficial].
- **Memory Complexity:** Not given in the sources [S1][S2, unofficial].
- **Strengths:** Avoids high error in one-step reconstruction by leveraging multiple interval steps [S1][S2, unofficial].
- **Limitations:** Not given in the sources [S1][S2, unofficial].
- **When to use:** Not given in the sources [S1][S2, unofficial].

## Background
Interval Score Matching was proposed by LucidDreamer [S1][S2, unofficial]. It addresses the limitations of standard SDS which relies on DDPM forward process, aiming to reduce reconstruction errors by using DDIM inversion and interval supervision [S1][S2, unofficial]. It is used in 3D generation pipelines involving NeRF, 3DGS, and DMTet [S1][S2, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
