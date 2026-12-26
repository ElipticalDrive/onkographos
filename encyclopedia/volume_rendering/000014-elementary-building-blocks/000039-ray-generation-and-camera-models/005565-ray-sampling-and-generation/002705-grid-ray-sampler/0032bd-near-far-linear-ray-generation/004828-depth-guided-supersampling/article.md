# Depth-Guided Supersampling
## Overview
Depth-Guided Supersampling generates sample positions along a ray by perturbing a specified depth estimate with Gaussian noise, encouraging sampling around the estimated depth [S1, unofficial].

## How it works
**Inputs:**
- `near`: Tensor of ray near bounds.
- `far`: Tensor of ray far bounds.
- `depth`: Tensor of shape `[batch_size]` containing the estimated depth for each ray.
- `n_samples`: Integer, number of samples to generate per ray.
- `start_sigma`: Float, the initial standard deviation for the noise (default 0.1) [S1, unofficial].

**Outputs:**
- `zvals`: Tensor of shape `[batch_size, n_samples]` containing the sampled depths.

**Data Structures:**
- `mean`: Tensor of shape `[batch_size]`, initialized from `depth`.
- `sigma`: Tensor of shape `[1, n_samples]`, initialized to `start_sigma`.
- `noise`: Tensor of shape `[batch_size, n_samples]`, standard normal.

**Steps:**
1. Extract `near`, `far`, and `depth` from the ray data [S1, unofficial].
2. Set `mean` to `depth`, cloned and detached [S1, unofficial].
3. Set `sigma` to a tensor of ones multiplied by `start_sigma`, with shape `[1, n_samples]` [S1, unofficial].
4. Generate normal noise $\epsilon \sim \mathcal{N}(0, 1)$ with shape `[batch_size, n_samples]` [S1, unofficial].
5. Compute $z_{\text{vals}} = \epsilon \cdot \sigma + \text{mean}$ [S1, unofficial].
6. For rays where `depth == 0`, replace the corresponding rows in $z_{\text{vals}}$ with points uniformly distributed between `near` and `far` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def depth_guided_supersampling(near, far, depth, n_samples, start_sigma=0.1):
    # 1. Extract near, far, and depth from rays (assumed already extracted)
    # 2. Set mean to depth (cloned and detached)
    mean = depth.clone().detach()
    
    # 3. Set sigma to a tensor of ones multiplied by start_sigma, shape [1, n_samples]
    sigma = torch.ones([1, n_samples], device=mean.device) * start_sigma
    
    # 4. Generate normal noise from N(0, 1) with shape [batch_size, n_samples]
    noise = torch.randn([mean.shape[0], n_samples], device=mean.device)
    
    # 5. Compute zvals as normal * sigma + mean
    zvals = noise * sigma + mean
    
    # 6. For rays with depth == 0, replace zvals with random points uniformly distributed between near and far
    zero_depth_mask = (depth == 0)
    if zero_depth_mask.any():
        # Generate uniform samples for invalid rays
        num_zero = zero_depth_mask.sum().item()
        uniform_samples = torch.rand([num_zero, n_samples], device=mean.device)
        # Scale and shift to [near, far]
        uniform_samples = uniform_samples * (far[zero_depth_mask] - near[zero_depth_mask]).unsqueeze(1) + near[zero_depth_mask].unsqueeze(1)
        # Replace rows in zvals
        zvals[zero_depth_mask] = uniform_samples
        
    return zvals
```

**Parameters:**
- `start_sigma`: Float. The initial standard deviation for the noise added to the depth estimate. Default value is 0.1 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Depth:** If the estimated depth is 0, the Gaussian sampling is replaced with uniform random samples between `near` and `far` [S1, unofficial].
- **Bounds:** The source does not explicitly clamp the resulting samples to `[near, far]`; implementers should verify if downstream steps require explicit clamping [G].

## Subtopics

### [Depth-Centric Sampling](12877-depth-centric-sampling.md)
Depth-Centric Sampling generates sample positions along a ray by perturbing a specified depth estimate with Gaussian noise, then clamping the results to the ray's near and far bounds. It sets itself apart from Depth-Guided Supersampling by enforcing explicit bounds on the perturbed samples, making it preferable when strict adherence to near/far limits is required.

## Operating characteristics

## Background

## Sources
[S1] AlexSheldrick/density_bounded_ray_weights, https://github.com/AlexSheldrick/density_bounded_ray_weights, fetched 2026-10-27 (unofficial)
