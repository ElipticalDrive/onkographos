# Piecewise Linear Opacity Approximation

Also called: PL-NeRF opacity, Piecewise Linear Opacity Reformulation

## Overview
This method approximates the transmittance integral in volume rendering by assuming optical depth varies linearly within each sampling interval, rather than being constant [S1]. It handles arbitrarily small opacity values (e.g., $10^{-6}$) that are difficult for piecewise constant approximations [S1]. The linear reformulation converges to a higher training PSNR than vanilla NeRF under varying sample counts [S1].

## How it works
**Inputs:**
- `raw`: Tensor of shape $(N_{\text{rays}}, N_{\text{samples}} + 2)$ containing raw network outputs [S1]. The last channel (index 3) is the volume density $\sigma$ [S1].
- `z_vals`: Tensor of shape $(N_{\text{rays}}, N_{\text{samples}} + 2)$ containing sample positions along the ray [S1].
- `rays_d`: Tensor of shape $(N_{\text{rays}}, 3)$ containing ray directions [S1].
- `noise`: Scalar, default $0$. Added to density to stabilize computation [S1].
- `epsilon`: Scalar, default $10^{-6}$. Added to optical depth to ensure positivity [S1].

**Outputs:**
- `weights`: Tensor of shape $(N_{\text{rays}}, N_{\text{intervals}})$ representing the contribution weight of each sample interval [S1].

**Data Structures:**
- `tau`: Tensor of shape $(N_{\text{rays}}, N_{\text{intervals}} + 1)$ representing optical depth at sample points and boundaries [S1].
- `dists`: Tensor of shape $(N_{\text{rays}}, N_{\text{intervals}})$ representing physical distance between adjacent samples [S1].
- `expr`: Tensor of shape $(N_{\text{rays}}, N_{\text{intervals}})$ representing the transmittance factor $e^{-\bar{\tau}_i \Delta s_i}$ for each interval [S1].

**Steps:**
1. **Compute Distances:** Calculate the distance between consecutive sample positions and add the ray direction norm to account for non-arc-length parameterization [S1].
   $$ \Delta s_i = (z_{i+1} - z_i) + \|\mathbf{d}\| $$
2. **Construct Optical Depth ($\tau$):** Concatenate boundary values and processed density values, then apply ReLU and add epsilon [S1].
   $$ \tau = [\tau_{\text{near}}, \text{ReLU}(\sigma + \text{noise}) + \epsilon, \tau_{\text{far}}] $$
   where $\tau_{\text{near}} = 10^{-10}$ and $\tau_{\text{far}} = 10^{10}$ [S1].
3. **Calculate Average Optical Depth:** Compute the average optical depth for each interval using the trapezoidal rule [S1].
   $$ \bar{\tau}_i = \frac{\tau_{i+1} + \tau_i}{2} $$
4. **Compute Transmittance Factor:** Calculate the transmittance factor for each interval using the average optical depth and interval distance [S1].
   $$ \text{expr}_i = \exp(-\bar{\tau}_i \Delta s_i) $$
5. **Compute Cumulative Transmittance:** Calculate cumulative transmittance $T$ from the near end, prepending $1.0$ [S1].
   $$ T_0 = 1.0, \quad T_{i+1} = T_i \cdot \text{expr}_i $$
6. **Compute Weights:** Multiply transmittance into the interval by absorption within the interval [S1].
   $$ w_i = T_i (1 - \text{expr}_i) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def compute_weights_piecewise_linear(raw, z_vals, rays_d, noise=0.0, epsilon=1e-6):
    # 1. Compute distances between adjacent samples
    dists = z_vals[..., 1:] - z_vals[..., :-1]
    # Add ray direction norm for non-arc-length parameterization
    dists = dists + torch.norm(rays_d, dim=-1, keepdim=True)
    
    # 2. Construct optical depth tau
    sigma = raw[..., 3]
    near_tau = torch.ones_like(sigma[..., :1]) * 1e-10
    far_tau = torch.ones_like(sigma[..., :1]) * 1e10
    tau = torch.cat([near_tau, F.relu(sigma + noise) + epsilon, far_tau], dim=-1)
    
    # 3. Calculate average optical depth per interval
    interval_ave_tau = 0.5 * (tau[..., 1:] + tau[..., :-1])
    
    # 4. Compute transmittance factor per interval
    expr = torch.exp(-interval_ave_tau * dists)
    
    # 5. Compute cumulative transmittance T
    ones = torch.ones_like(expr[..., :1])
    T = torch.cumprod(torch.cat([ones, expr], dim=-1), dim=-1)
    
    # 6. Compute weights
    weights = T[:, :-1] * (1 - expr)
    
    return weights
```

**Edge Cases and Pitfalls:**
- **Zero Opacity:** The method cannot handle coordinates with exactly zero opacity because the linear approximation requires non-zero optical depth for the exponential factor [S1]. This is not an issue in practice as physical atoms absorb light, except in a vacuum [S1].
- **Color Integration:** The method assumes piecewise constant color within bins and does not handle color integration, which may cause artifacts in scenarios like double-walled colored glass or atmospheric effects [S1].
- **Hardware and Pose Requirements:** The method inherits general NeRF limitations, requiring known camera poses [S1].

## Operating characteristics
- **Time Complexity:** Slightly slower than piecewise constant approximation due to requiring more FLOPS for importance sampling computation [S1].
- **Memory Complexity:** Requires storing the `tau` and `expr` arrays, increasing memory usage by a constant factor compared to piecewise constant methods [G].
- **Strengths:** Handles arbitrarily small opacity values ($10^{-6}$) without numerical instability; converges to higher training PSNR than vanilla NeRF [S1].
- **Limitations:** Cannot handle exactly zero opacity; assumes piecewise constant color; inherits general NeRF limitations such as requiring known camera poses [S1].
- **When to Use:** When volumes contain very low opacity regions, as the method converges to a higher training PSNR than vanilla NeRF [S1].
- **When Not to Use:** When color integration within intervals is required, as the method assumes piecewise constant color and does not handle color integration [S1].

## Background
The method was introduced in "NeRF Revisited: Fixing Quadrature Instability in Volume Rendering" [S1]. It addresses the handling of arbitrarily small opacity values in NeRFs by reformulating the transmittance calculation to use linear opacity approximation, improving convergence and stability [S1].

## Sources
[S1] NeRF Revisited: Fixing Quadrature Instability in Volume Rendering, https://doi.org/10.52202/075280-1139, fetched 2026-10-26
