# Depth-Centric Sampling
## Overview
Depth-Centric Sampling generates sample positions along a ray by perturbing a specified depth estimate with Gaussian noise, then clamping the results to the ray's near and far bounds [S1, unofficial].
## How it works
**Inputs:**
- `depth`: A tensor of shape $(B,)$ containing the predicted depth value for each ray in the batch [S1, unofficial].
- `rays_near`: A tensor of shape $(B,)$ containing the near plane distance for each ray [S1, unofficial].
- `rays_far`: A tensor of shape $(B,)$ containing the far plane distance for each ray [S1, unofficial].
- `Kfd`: Integer, the number of samples to generate per ray [S1, unofficial].
- `depth_std`: Float, the standard deviation of the Gaussian noise [S1, unofficial].

**Outputs:**
- `samples`: A tensor of shape $(B, Kfd)$ containing the sampled distances along the ray [S1, unofficial].

**Data Structures:**
- `depth`: Float32, shape $(B,)$ [G].
- `rays_near`: Float32, shape $(B,)$ [G].
- `rays_far`: Float32, shape $(B,)$ [G].
- `samples`: Float32, shape $(B, Kfd)$ [G].

**Steps:**
1. Repeat the `depth` tensor along dimension 1 to shape $(B, Kfd)$ [S1, unofficial].
2. Add Gaussian noise with standard deviation `depth_std` [S1, unofficial].
3. Clamp values between near and far bounds from rays [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def depth_centric_sampling(depth, rays_near, rays_far, Kfd, depth_std):
    """
    Args:
        depth: Tensor of shape (B,) with predicted depth values.
        rays_near: Tensor of shape (B,) with near plane distances.
        rays_far: Tensor of shape (B,) with far plane distances.
        Kfd: Integer, number of samples per ray.
        depth_std: Float, standard deviation of Gaussian noise.
    Returns:
        samples: Tensor of shape (B, Kfd) with clamped sample positions.
    """
    # Step 1: Repeat depth to shape (B, Kfd)
    depth_rep = depth.unsqueeze(1).expand(-1, Kfd)
    
    # Step 2: Generate Gaussian noise
    noise = torch.randn_like(depth_rep) * depth_std
    
    # Step 3: Add noise
    raw_samples = depth_rep + noise
    
    # Step 4: Clamp to ray bounds
    samples = torch.clamp(raw_samples, min=rays_near.unsqueeze(1), max=rays_far.unsqueeze(1))
    
    return samples
```

**Parameters:**
- `depth_std`: Float, standard deviation of the Gaussian noise [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### Gaussian-Uniform Mixture Sampling
A variant that combines Gaussian sampling guided by predicted depth with uniform sampling to improve geometry optimization and training stability [S2]. It partitions $[t_n, t_f]$ into $K$ bins for uniform sampling: $t_k \sim \mathcal{U} \left[ t_n + \frac{k-1}{K} (t_f - t_n), t_n + \frac{k}{K} (t_f - t_n) \right]$ [S2]. For a pixel $\mathbf{p}=(x,y)$ with predicted depth $z_{\mathbf{p}} = D(x,y)$, it samples candidates from a Gaussian distribution $t_k \sim \mathcal{N}(z_{\mathbf{p}}, s_{\mathbf{p}}^2)$ [S2]. The standard deviation is calculated as $s_{\mathbf{p}} = \frac{\min(|z_{\mathbf{p}} - t_f|, |z_{\mathbf{p}} - t_n|)}{3}$ to ensure samples stay within near-far bounds [S2]. During training, half of the samples are drawn from the Gaussian distribution and the other half uniformly between near and far planes to ensure stability [S2].

## Operating characteristics
Time and memory complexity: Not given in the sources.
Measured performance: Not given in the sources.
Scaling: Not given in the sources.
Strengths: Not given in the sources.
Limitations: Not given in the sources.
When to use: Not given in the sources.
When not: Not given in the sources.

## Background
Origin: Introduced in pixelNeRF by Yu et al. (2021) [S1, unofficial].
History: Used in neural radiance field rendering from few images [S1, unofficial].
Where it is used: In pixel-based NeRF implementations for efficient sampling around predicted depth [S1, unofficial].

## Sources
[S1] sxyu/pixel-nerf, https://github.com/sxyu/pixel-nerf, fetched 2026-10-26 (unofficial)
[S2] RC-MVSNet: Unsupervised Multi-View Stereo with Neural Rendering, https://doi.org/10.1007/978-3-031-19821-2_38, fetched 2026-10-30
