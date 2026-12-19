# Standard and Baseline Fourier Encoding


## Overview
Standard and Baseline Fourier Encoding is a family of positional encoding methods that map low-dimensional input coordinates to a higher-dimensional feature space using fixed sinusoidal basis functions [G]. It serves as a deterministic baseline for neural fields and 3D Gaussian Splatting appearance modeling [G, S1]. It differs from [Fourier Feature Networks](2765-fourier-feature-networks.md) by using fixed, non-learned frequencies rather than random or learned projections [G].

## Shared principles
All methods in this family project a low-dimensional input vector $\mathbf{x} \in \mathbb{R}^D$ into a feature space $\mathbf{z} \in \mathbb{R}^{2LD}$ using interleaved sine and cosine functions [G]. For each input dimension $d \in \{0, \dots, D-1\}$ and frequency index $l \in \{0, \dots, L-1\}$, the components are computed as:
$$u_{l,d} = \sin(\gamma_l \cdot x_d)$$
$$v_{l,d} = \cos(\gamma_l \cdot x_d)$$
where $\gamma_l$ is the scalar frequency value for the $l$-th basis function [G]. The output vector $\mathbf{z}$ is formed by concatenating all $u_{l,d}$ and $v_{l,d}$ components [G]. The frequencies $\Gamma = \{\gamma_0, \dots, \gamma_{L-1}\}$ are fixed constants determined prior to training, not learned parameters [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def standard_fourier_encoding(x, gammas):
    """
    Compute standard Fourier encoding for input x using fixed frequencies gammas.
    Args:
        x: numpy array of shape (D,) or (N, D), input coordinates.
        gammas: numpy array of shape (L,), fixed frequency values.
    Returns:
        z: numpy array of shape (2*L*D,) or (N, 2*L*D), encoded features.
    """
    if x.ndim == 1:
        x = x.reshape(1, -1)
    N, D = x.shape
    L = len(gammas)
    args = x[:, np.newaxis, :] * gammas[np.newaxis, :, np.newaxis]
    sin_vals = np.sin(args)
    cos_vals = np.cos(args)
    features = np.stack([sin_vals, cos_vals], axis=-1)
    return features.reshape(N, -1)
```

## Subtopics

### [Fourier Feature Networks](2765-fourier-feature-networks.md)
[Fourier Feature Networks](2765-fourier-feature-networks.md) address the spectral bias of neural networks by introducing Fourier features as a preprocessing step [G]. Unlike the standard baseline, it typically employs randomly sampled frequencies to provide a rich basis for the MLP [G]. This allows the network to predict high-frequency details more effectively than standard MLPs [G].

### [Standard Fourier Positional Encoding](18385-standard-fourier-positional-encoding.md)
[Standard Fourier Positional Encoding](18385-standard-fourier-positional-encoding.md) maps low-dimensional input coordinates to a high-dimensional feature space using fixed, deterministic sinusoidal basis functions [G]. It differs from [Fourier Feature Networks](2765-fourier-feature-networks.md) by using fixed, non-learnable frequencies [G]. Typical values for the number of frequencies $L$ are around 10 [G].

### Fixed Sine/Cosine Positional Encoding
A baseline variant using fixed sine/cosine positional encoding for 3D Gaussian centers [S1]. On the Brandenburg Gate scene, this method achieves PSNR 18.66, SSIM 0.763, LPIPS 0.347 [S1]. On the Trevi Fountain scene, this method achieves PSNR 19.91, SSIM 0.741, LPIPS 0.305 [S1].

## Background
The method is used as a baseline in appearance modeling for 3D Gaussian Splatting, where it is compared against learned hash encodings and affine color transformations [S1].

## Sources
[S1] SWAG: Splatting in the Wild images with Appearance-conditioned Gaussians, https://doi.org/10.48550/arXiv.2403.10427, fetched 2026-10-29
