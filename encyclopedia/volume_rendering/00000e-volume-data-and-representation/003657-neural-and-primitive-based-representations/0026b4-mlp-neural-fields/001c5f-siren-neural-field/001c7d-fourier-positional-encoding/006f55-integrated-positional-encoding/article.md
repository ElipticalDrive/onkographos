# Integrated Positional Encoding

Also called: IPE, Integrated Position Encoding, Mip-NeRF Encoding, Mip-NeRF Positional Encoding, Mip-NeRF 360 Positional Encoding

## Overview
Integrated Positional Encoding (IPE) generalizes standard sinusoidal positional encoding by computing the expected value of the encoding over a 3D Gaussian distribution that approximates a camera pixel's conical frustum, rather than evaluating the encoding at a single point [S1, S2]. This approach anti-aliases high-frequency features by shrinking dimensions where the frequency period is small relative to the interval size, effectively encoding the size and shape of the volume of space [S1][S4, unofficial]. Unlike its parent [Fourier Positional Encoding](1267-fourier-positional-encoding.md), which assumes point-wise evaluation, IPE accounts for ray width and interval length to represent each interval as a Gaussian distribution [S5, unofficial], and solves the jagged and discontinuous artifacts caused by discrete sampling at varying resolutions [S3].

## How it works
**Inputs:**
- `means`: Tensor of shape `(*, N, 3)` representing the 3D coordinates (means) of $N$ sample intervals along rays [S6, unofficial].
- `covs_diag`: Tensor of shape `(*, N, 3)` representing the diagonal elements of the covariance matrices for the Gaussian approximations of the frustums [S4, unofficial].
- `n_freqs`: Integer, number of frequency octaves. Default is 16 [S4, unofficial].
- `L`: Maximum frequency parameter. In practice, this can be set to a very large value and does not require tuning [S1].

**Outputs:**
- `encoded_features`: Tensor of shape `(*, N, 2 * n_freqs * 3)` containing the integrated sine and cosine features [S4, S6, unofficial].

**Data Structures:**
- The standard implementation approximates the frustum covariance as diagonal or isotropic for computational efficiency [G].

**Steps:**
1. **Generate Frequencies:** Create a set of base frequencies $\omega_i = 2^i$ for $i = 0, \dots, n\_freqs - 1$ [S4, unofficial][S5, unofficial].
2. **Compute Variance Term:** For each frequency $\omega_i$ and each sample point, compute the attenuation factor based on the variance of the Gaussian approximation. For an isotropic Gaussian with variance $\sigma^2$, the expected value of $\sin(\omega x)$ is attenuated by $\exp(-\omega^2 \sigma^2 / 2)$ [S4, unofficial].
3. **Apply Attenuation:** Multiply the standard sinusoidal positional encoding values by the attenuation factor. High-frequency components (large $\omega$) are suppressed if the variance $\sigma^2$ is large, resulting in anti-aliased features [S1][S4, unofficial].
4. **Concatenate:** Combine the attenuated sine and cosine components for all frequencies and spatial dimensions [S4, unofficial].

**Formulas:**
The expected feature under an isotropic Gaussian is given by [S4, unofficial]:
$$
E[\sin(\omega x)] = \sin(\omega \mu) \exp\left(-\frac{\omega^2 \sigma^2}{2}\right)
$$
$$
E[\cos(\omega x)] = \cos(\omega \mu) \exp\left(-\frac{\omega^2 \sigma^2}{2}\right)
$$
where $\mu$ is the mean position and $\sigma^2$ is the variance along the dimension [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def integrated_positional_encoding(means, covs_diag, n_freqs=16):
    """
    Compute Integrated Positional Encoding for a batch of Gaussian approximations.
    
    Args:
        means: Tensor of shape (*, N, 3), mean positions.
        covs_diag: Tensor of shape (*, N, 3), diagonal covariance elements.
        n_freqs: Number of frequency octaves.
        
    Returns:
        Tensor of shape (*, N, 2 * n_freqs * 3).
    """
    # Generate frequencies: 2^0, 2^1, ..., 2^(n_freqs-1)
    freqs = 2.0 ** torch.arange(0, n_freqs, device=means.device, dtype=means.dtype)
    
    # Expand dimensions for broadcasting
    # means: (*, N, 3)
    # freqs: (n_freqs,)
    # covs_diag: (*, N, 3)
    
    # Calculate omega * pi * mean
    omega_x = freqs.view(-1, 1, 1, 1) * math.pi * means.unsqueeze(0)
    
    # Calculate omega^2 * sigma^2 / 2
    omega_sigma2 = (freqs.view(-1, 1, 1, 1) * math.pi) ** 2 * covs_diag.unsqueeze(0)
    
    # Attenuation factor: exp(-omega^2 * sigma^2 / 2)
    decay = torch.exp(-0.5 * omega_sigma2)
    
    # Compute sine and cosine components
    sin_vals = torch.sin(omega_x) * decay
    cos_vals = torch.cos(omega_x) * decay
    
    # Concatenate along the last dimension
    features = torch.cat([sin_vals, cos_vals], dim=-1) # Shape: (n_freqs, *, N, 6)
    
    # Permute and reshape to (*, N, n_freqs * 6)
    features = features.permute(1, 2, 0, 3) # (*, N, n_freqs, 6)
    features = features.reshape(*means.shape[:-1], n_freqs * 6)
    
    return features
```

**Edge Cases and Pitfalls:**
- **Precision:** Standard positional encoding produces jagged results; IPE solves this by ensuring continuous encoding [S3].
- **Covariance Approximation:** The method relies on approximating the conical frustum with a multivariate Gaussian [S1, S2].
- **Hyperparameter L:** The maximum frequency $L$ can be set to a very large value without tuning, as IPE naturally suppresses high frequencies that are aliased by the interval size [S1].

## Subtopics

### [Exact Integral Positional Encoding (EIPE)](24424-exact-integral-positional-encoding-eipe.md)
Exact Integral Positional Encoding (EIPE) computes the exact integral of sine and cosine positional encoding functions over a pyramidal frustum using a closed-form determinant-based solution derived via the divergence theorem. It sets itself apart from IPE by providing numerical stability and accuracy for elongated frustums and distant objects where IPE's Gaussian approximation degrades. Choose EIPE when high precision is required for large depth variations or extreme aspect ratios in the frustum geometry. Link: [Exact Integral Positional Encoding (EIPE)](24424-exact-integral-positional-encoding-eipe.md).

### Integrated Positional Encoding (Full Covariance)
This variant computes the integrated encoding using the full covariance matrix rather than just the diagonal elements [S6, unofficial]. It constructs a basis matrix by concatenating $[2^i I_3]$ for $i \in [\text{min\_deg}, \text{max\_deg}]$ along axis 1, resulting in shape $[3, 3L]$ [S6, unofficial]. It computes the encoded mean $y$ by matrix multiplying `means` $[B, N, 3]$ with the basis to get $[B, N, 3L]$ [S6, unofficial]. It computes the encoded variance $y\_var$ by matrix multiplying the covariance `x_cov` $[B, N, 3, 3]$ with the basis to get $[B, N, 3, 3L]$, then element-wise multiplies with the basis $[1, 1, 3, 3L]$ (broadcasted) and sums over the last dimension (dim=-2, corresponding to the 3 dimension of the covariance output) [S6, unofficial]. Link: [Integrated Positional Encoding (Diagonal Covariance)](12189-integrated-positional-encoding-diagonal-covariance.md) (for comparison with the diagonal variant).

## Operating characteristics
**Time and Memory Complexity:**
- The complexity is linear with respect to the number of samples $N$ and the number of frequencies $n\_freqs$ [G].
- The Gaussian approximation allows for closed-form integration, avoiding expensive numerical quadrature [S1, S2].

**Measured Performance:**
- Mip-NeRF using IPE reduces error rates relative to NeRF by 60% on average on a challenging multiresolution benchmark [S1].
- It significantly improves rendering quality in scenarios where the camera moves closer and farther from the scene, reducing aliasing artifacts [S1][S4, unofficial].

**Strengths and Limitations:**
- **Strengths:** Anti-aliasing of high-frequency features; robust to varying camera distances and resolutions; removes the need for tuning the maximum frequency $L$ [S1][S4, unofficial].
- **Limitations:** Not given in the sources.

**When to Use:**
- Use IPE when rendering scenes with significant depth variation or when the camera viewpoint changes distance to the scene, to avoid aliasing artifacts common in standard NeRF [S1][S5, unofficial].

**When Not to Use:**
- If extreme precision is required for very elongated frustums, consider EIPE instead [S1].
- If computational resources are extremely limited and the scene is static with a fixed camera distance, standard PE might suffice, though IPE is generally more robust [S1].

## Background
Integrated Positional Encoding was introduced by Barron et al. in the Mip-NeRF paper (ICCV 2021) [S1]. It was developed to address the aliasing artifacts in NeRF renderings that occur when training and testing images observe scene content at multiple resolutions or distances [S1]. By reasoning about the 3D conical frustum defined by a camera pixel and integrating the positional encoding over this volume, Mip-NeRF achieves a multiscale representation that is anti-aliased by design [S1, S2]. The method has been adopted in various follow-up works, including DreamFusion, where it is used with covariance annealing to improve text-to-3D generation [S5, unofficial].

## Sources
[S1] Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00580, fetched 2026-10-26
[S2] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S3] Neural Radiance Fields-Based 3D Reconstruction of Power Transmission Lines Using Progressive Motion Sequence Images., https://doi.org/10.3390/s23239537, fetched 2026-10-26
[S4] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S5] DreamFusion: Text-to-3D using 2D Diffusion, https://doi.org/10.48550/arxiv.2209.14988, fetched 2026-10-27 (unofficial)
[S6] AlexSheldrick/density_bounded_ray_weights, https://github.com/AlexSheldrick/density_bounded_ray_weights, fetched 2026-10-27 (unofficial)
