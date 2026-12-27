# Mip-NeRF Cone Sampling and Positional Encoding

Also called: Mip NeRF 360 methods

## Overview
A volume rendering technique that models rays as cones rather than lines to account for pixel footprint size, using Gaussian approximations to compute positional encodings that integrate over the cone's cross-section [S1, unofficial]. It differs from standard NeRF by replacing point-wise positional encoding with an integrated positional encoding that accounts for the spatial extent of the ray, thereby reducing aliasing artifacts in rendered images [S1, unofficial].

## How it works
The method computes positional encoding features for a set of rays by approximating the integral of the sinusoidal positional encoding over a cone defined by the ray's origin, direction, and angular spread [S1, unofficial].

**Inputs:**
- `cam_rays`: Tensor of shape `(ray_num, 6)`. The first 3 components are the ray origin $(o_x, o_y, o_z)$, the next 3 are the ray direction $(d_x, d_y, d_z)$ [S1, unofficial].
- `zvals`: Tensor of shape `(ray_num, sample_num + 1)`. The depth values along the ray where samples are taken [S1, unofficial].
- `sigma_t2`: Tensor of shape `(ray_num, sample_num)`. Variance of the t-distribution (along the ray axis) [S1, unofficial].
- `sigma_r2`: Tensor of shape `(ray_num, sample_num)`. Variance of the r-distribution (radial spread) [S1, unofficial].
- `freq_lvs`: Integer. Number of frequency levels for the positional encoding [S1, unofficial].

**Outputs:**
- `pos_enc`: Tensor of shape `(ray_num, sample_num, 6 * freq_lvs)`. The integrated positional encoding features [S1, unofficial].

**Data Structures:**
- The positional encoding uses a standard sinusoidal basis [S1, unofficial]. For a frequency level $i$, the scaling factor is $2^i$ [S1, unofficial]. The variance scaling factor is $4^i$ [S1, unofficial].

**Steps:**

1. **Compute Interval Statistics:**
   Calculate the midpoints and half-widths squared for the intervals defined by `zvals` [S1, unofficial].
   $$
   \text{mid\_vals} = \frac{\text{zvals}[:, 1:] + \text{zvals}[:, :-1]}{2}
   $$
   $$
   \text{diff\_vals} = \left( \frac{\text{zvals}[:, 1:] - \text{zvals}[:, :-1]}{2} \right)^2
   $$
   [S1, unofficial]

2. **Compute Intermediate Terms for Variance:**
   $$
   \text{tmp}_1 = 3 \cdot \text{mid\_vals}^2 + \text{diff\_vals}
   $$
   [S1, unofficial]

3. **Compute Mean and Variances:**
   Calculate the mean position $\mu_t$ and variances $\sigma_{t2}$ (axial) and $\sigma_{r2}$ (radial) for the Gaussian approximation of the cone cross-section at each sample interval [S1, unofficial].
   $$
   \mu_t = \text{mid\_vals} + \frac{2 \cdot \text{mid\_vals} \cdot \text{diff\_vals}}{\text{tmp}_1}
   $$
   $$
   \sigma_{t2} = \frac{\text{diff\_vals}}{3} - \frac{4 \cdot \text{diff\_vals}^2 \cdot (12 \cdot \text{mid\_vals}^2 - \text{diff\_vals})}{15 \cdot \text{tmp}_1^2}
   $$
   $$
   \sigma_{r2} = r^2 \cdot \left( 0.25 \cdot \text{mid\_vals}^2 + \frac{5}{12} \cdot \text{diff\_vals} - \frac{4 \cdot \text{diff\_vals}^2}{15 \cdot \text{tmp}_1} \right)
   $$
   [S1, unofficial]

4. **Compute Cone Covariance:**
   Determine the mean vector $\mu$ and the diagonal covariance matrix $diag\_\sigma$ in 3D space [S1, unofficial].
   $$
   \mu = \text{cam\_rays}[:, None, :3] + \mu_t[:, :, None] * \text{cam\_rays}[:, None, 3:]
   $$
   [S1, unofficial]
   
   Compute the direction squared and the projection matrix onto the plane perpendicular to the ray direction [S1, unofficial].
   $$
   dd = \text{cam\_rays}[:, 3:] * \text{cam\_rays}[:, 3:]
   $$
   $$
   I\_m\_ddt = I - \frac{dd}{||\text{cam\_rays}[:, 3:]||^2}
   $$
   [S1, unofficial]
   
   Compute the diagonal covariance components [S1, unofficial].
   $$
   diag\_\sigma = \sigma_{t2}[:, :, None] * dd[:, None, ...] + \sigma_{r2}[:, :, None] * I\_m\_ddt[:, None, ...]
   $$
   [S1, unofficial]

5. **Compute Positional Encoding Parameters:**
   Define the frequency scaling matrices for the mean and variance [S1, unofficial].
   $$
   P = [I \cdot 2^i]_{i=0}^{freq\_lvs-1}
   $$
   $$
   diag\_P = [4^i]_{i=0}^{freq\_lvs-1}
   $$
   [S1, unofficial]

6. **Transform Mean and Covariance:**
   Apply the frequency scaling to the mean and covariance [S1, unofficial].
   $$
   \mu_r = P @ \mu
   $$
   $$
   diag\_\sigma_r = diag\_P \cdot diag\_\sigma
   $$
   [S1, unofficial]

7. **Compute Integrated Positional Encoding:**
   The integrated value of a sinusoid over a Gaussian distribution is the sinusoid evaluated at the mean, scaled by the exponential of the variance [S1, unofficial].
   $$
   \text{sin\_part} = \sin(\mu_r) \cdot e^{-0.5 \cdot diag\_\sigma_r}
   $$
   $$
   \text{cos\_part} = \cos(\mu_r) \cdot e^{-0.5 \cdot diag\_\sigma_r}
   $$
   [S1, unofficial]
   
   Concatenate sine and cosine parts to form the output [S1, unofficial].
   $$
   \text{pos\_enc} = \text{concat}(\text{sin\_part}, \text{cos\_part})
   $$
   Output shape: `(ray_num, cone_num, 6L)` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def mip_nerf_pos_enc(cam_rays, zvals, freq_lvs, r):
    """
    Compute integrated positional encoding for Mip-NeRF cones.
    
    Args:
        cam_rays: (ray_num, 6) [origin_x, origin_y, origin_z, dir_x, dir_y, dir_z]
        zvals: (ray_num, sample_num + 1) depth values
        freq_lvs: int, number of frequency levels
        r: float or (ray_num, sample_num), radius of pixel footprint
        
    Returns:
        pos_enc: (ray_num, sample_num, 6 * freq_lvs)
    """
    # Step 1: Compute interval statistics
    mid_vals = (zvals[:, 1:] + zvals[:, :-1]) / 2
    diff_vals = ((zvals[:, 1:] - zvals[:, :-1]) / 2) ** 2
    
    # Step 2: Intermediate terms
    tmp_1 = 3 * mid_vals**2 + diff_vals
    
    # Step 3: Compute mean and variances
    mu_t = mid_vals + (2 * mid_vals * diff_vals) / tmp_1
    sigma_t2 = diff_vals / 3 - (4 * diff_vals**2 * (12 * mid_vals**2 - diff_vals)) / (15 * tmp_1**2)
    sigma_r2 = r**2 * (0.25 * mid_vals**2 + (5/12) * diff_vals - (4 * diff_vals**2) / (15 * tmp_1))
    
    # Step 4: Compute Cone Covariance
    origins = cam_rays[:, None, :3]  # (ray_num, 1, 3)
    dirs = cam_rays[:, None, 3:]    # (ray_num, 1, 3)
    
    mu = origins + mu_t[:, :, None] * dirs  # (ray_num, sample_num, 3)
    
    dd = dirs * dirs  # (ray_num, 1, 3)
    norm_dir_sq = torch.sum(dirs**2, dim=-1, keepdim=True) # (ray_num, 1, 1)
    
    # Projection matrix I - (d d^T) / ||d||^2
    d_hat = dirs / torch.sqrt(norm_dir_sq)
    outer_prod = d_hat * d_hat  # (ray_num, 1, 3) element-wise square matches note's dd shorthand
    proj_matrix = torch.eye(3).unsqueeze(0).unsqueeze(0) - outer_prod / norm_dir_sq # (ray_num, 1, 3, 3)
    
    # Broadcast sigma_t2 and sigma_r2 to (ray_num, sample_num, 1, 3)
    st2_exp = sigma_t2[:, :, None, None]  # (ray_num, sample_num, 1, 1)
    sr2_exp = sigma_r2[:, :, None, None]  # (ray_num, sample_num, 1, 1)
    
    # diag_sigma = sigma_t2 * dd + sigma_r2 * proj_matrix
    diag_sigma = (st2_exp * outer_prod[:, :, None, :]) + (sr2_exp * proj_matrix[:, :, :, :]) # (ray_num, sample_num, 1, 3)
    diag_sigma = diag_sigma.squeeze(2)  # (ray_num, sample_num, 3)
    
    # Step 5 & 6: Positional Encoding Parameters and Transform
    freqs = torch.arange(freq_lvs, device=cam_rays.device).float()
    scale_factors_mean = 2**freqs  # (freq_lvs,)
    scale_factors_var = 4**freqs   # (freq_lvs,)
    
    mu_r_list = []
    diag_sigma_r_list = []
    
    for i in range(freq_lvs):
        scale = 2**i
        mu_r_list.append(mu * scale)
        diag_sigma_r_list.append(diag_sigma * (4**i))
        
    mu_r = torch.cat(mu_r_list, dim=-1)  # (ray_num, sample_num, 3 * freq_lvs)
    diag_sigma_r = torch.cat(diag_sigma_r_list, dim=-1)  # (ray_num, sample_num, 3 * freq_lvs)
    
    # Step 7: Compute Integrated Positional Encoding
    sin_part = torch.sin(mu_r) * torch.exp(-0.5 * diag_sigma_r)
    cos_part = torch.cos(mu_r) * torch.exp(-0.5 * diag_sigma_r)
    
    pos_enc = torch.cat([sin_part, cos_part], dim=-1)  # (ray_num, sample_num, 6 * freq_lvs)
    
    return pos_enc
```

**Edge Cases and Pitfalls:**
- **Precision:** The exponential term $e^{-0.5 \cdot diag\_\sigma_r}$ can underflow to zero if the variance is large, leading to vanishing gradients [G]. Clamping the variance or using log-space arithmetic may be necessary for stability [G].
- **Boundaries:** The formulas assume the cone is fully contained within the sampling interval [G]. Near the near/far clipping planes, the cone may be truncated, which is not accounted for in the Gaussian approximation [G]. Clamping $zvals$ to the valid range is required [G].
- **Degenerate Input:** If the ray direction is zero, the normalization fails [G]. Ensure rays are normalized before computation [G].
- **Proposal Weight Smoothing:** Apply a max blur filter to proposal weights by computing the max of adjacent pairs, then averaging front and rear shifted max arrays plus alpha: `return 0.5 * (front_max + rare_max) + alpha` [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Enigmatisms/NeRF, https://github.com/Enigmatisms/NeRF, fetched 2026-11-05 (unofficial)
