# DDPM Sampling at Inference

Also called: DDPM Inference, DDPM Sampling

## Overview
DDPM Sampling at Inference generates voxelized 3D shapes by reversing a learned Markov chain on latent representations, as used in [Voxel Generation with Diffusion Models](10976-voxel-generation-with-diffusion-models.md) [S1]. It differs from [Sharf](18611-sharf.md) by iteratively denoising triplane features to produce occupancy fields, which are subsequently decoded into meshes [S1].

## How it works
**Inputs:** A noise tensor $z_T \sim \mathcal{N}(0, I)$ matching the target latent shape; the number of inference steps $T$; the precomputed noise schedule $\bar{\alpha}_t$ [G].

**Outputs:** A denoised latent representation $z_0$ representing triplane features, which encode an occupancy field [S1].

**Data Structures:**
*   **Noise Schedule:** A tensor of size $T+1$ containing $\bar{\alpha}_t = \prod_{i=1}^t \alpha_i$ [G].
*   **Latent Tensor:** Shape $(B, C, H, W)$ for triplanes, where $B$ is batch size, $C$ is channels, and $H, W$ are spatial dimensions [G].

**Steps:**
1.  **Initialization:** Sample $z_T$ from a standard normal distribution [G].
2.  **Iterative Denoising:** For $t = T, T-1, \dots, 1$, predict noise using the trained model and compute the reverse diffusion step [G].
3.  **Normalization:** Zero-mean normalize feature channels, clip each channel to $\pm 16$ standard deviations, and scale to $[-1, 1]$ [S1].
4.  **Decoding:** Evaluate the resulting occupancy field using an MLP and extract a mesh at $128^3$ resolution via marching cubes [S1].

**Parameters:**
*   $T$: Number of iterations. Default is 1000 [S1]. Can be reduced to 250 for faster generation with minor visual fidelity loss [S1].
*   Resolution: $128^3$ for mesh extraction [S1].

**Edge Cases:**
*   **Interpolation:** Using DDIM for interpolation yields visually worse-quality meshes compared to DDPM sampling [S1].
*   **Iteration Reduction:** Decreasing $T$ to 250 causes a small visual fidelity reduction [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def ddpm_sample(model, T=1000, device="cuda"):
    # Initialize latent tensor from standard normal noise [G]
    z = torch.randn(1, 3, 64, 64, device=device)

    # Precompute noise schedule [G]
    betas = torch.linspace(0.0001, 0.02, T, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cat([torch.tensor([1.0], device=device), torch.cumprod(alphas, dim=0)])

    for t in range(T, 0, -1):
        # Predict noise using the trained model [G]
        epsilon_pred = model(z, t)

        # Compute reverse diffusion mean [G]
        alpha_t_bar = alphas_cumprod[t]
        alpha_t = alphas[t-1]
        mu = (1.0 / torch.sqrt(alpha_t)) * (z - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_t_bar)) * epsilon_pred)

        # Add noise for intermediate steps [G]
        if t > 1:
            alpha_prev = alphas_cumprod[t-1]
            sigma_sq = betas[t-1] * (1.0 - alpha_prev) / (1.0 - alpha_t_bar)
            z = mu + torch.sqrt(sigma_sq) * torch.randn_like(z)
        else:
            z = mu

    # Normalize features: zero-mean, clip to ±16 std devs, scale to [-1, 1] [S1]
    z = (z - z.mean()) / z.std()
    z = torch.clamp(z, min=-16.0, max=16.0)
    z = z / 16.0

    # Decode occupancy field and extract mesh at 128^3 resolution [S1]
    # (MLP evaluation and marching cubes implementation omitted as standard practice [G])
    return z
```

## Subtopics

### 1-Step DDPM Scheduler
A variant that configures the DDPM scheduler for single-step inference by setting timesteps to 1 and moving `alphas_cumprod` to CUDA [S2, unofficial]. It loads the scheduler from `stabilityai/sd-turbo`, sets timesteps to 1 via `set_timesteps(1, device="cuda")`, and moves `alphas_cumprod` to CUDA [S2, unofficial]. Parameters: `timesteps: int = 1` (number of inference steps), `alphas_cumprod: tensor` (precomputed noise schedule, moved to CUDA) [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** Generating triplane features for a single example takes roughly 20 seconds on a single NVIDIA A6000 GPU with 1000 iterations [S1]. Decoding the occupancy field and extracting a mesh at $128^3$ resolution takes about 5 seconds per mesh, including MLP evaluation and marching cubes [S1].
*   **Strengths:** Produces high-fidelity 3D shapes; supports interpolation (though DDIM is used for interpolation, DDPM is preferred for generation) [S1].
*   **Limitations:** Slow generation time due to iterative nature; reducing iterations to 250 causes a small visual fidelity reduction [S1].

## Background
The method originates from "3D Neural Field Generation Using Triplane Diffusion" [S1], which introduced DDPM for generating triplane features for 3D shape synthesis. The approach leverages DDPM sampling over DDIM for final shape generation due to better visual quality, despite DDIM's faster convergence [S1].

## Sources
[S1] 3D Neural Field Generation Using Triplane Diffusion, https://doi.org/10.1109/cvpr52729.2023.02000, fetched 2026-10-26
[S2] nv-tlabs/Difix3D, https://github.com/nv-tlabs/Difix3D, fetched 2026-10-26 (unofficial)
