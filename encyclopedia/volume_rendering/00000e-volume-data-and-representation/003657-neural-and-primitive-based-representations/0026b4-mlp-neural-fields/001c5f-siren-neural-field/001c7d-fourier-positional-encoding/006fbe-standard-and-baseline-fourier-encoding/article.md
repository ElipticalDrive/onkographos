# Standard and Baseline Fourier Encoding


## Overview
This family maps low-dimensional coordinates to a higher-dimensional feature space using deterministic sine and cosine basis functions at fixed frequencies [G]. It serves as a static feature initialization layer for subsequent neural processing [18385]. Unlike randomized variants, it uses predetermined frequency schedules rather than learned or random projections [G].

## Shared principles
All methods map an input coordinate vector $\mathbf{x} \in \mathbb{R}^D$ to a feature vector $\mathbf{z} \in \mathbb{R}^{2LD}$ using $L$ scalar frequency values $\{\gamma_0, \gamma_1, \dots, \gamma_{L-1}\}$ [G]. The mapping evaluates sine and cosine functions at scaled versions of the input coordinates [G].

For each dimension $d$ and frequency index $l$, the components are:
$$ u_{l,d} = \sin(\gamma_l \cdot x_d) $$
$$ v_{l,d} = \cos(\gamma_l \cdot x_d) $$

The components are concatenated into $\mathbf{z}$ [G]. The specific ordering and frequency generation rules vary by child method, but the core mechanism remains the deterministic evaluation of trigonometric basis functions [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def standard_fourier_encoding(x, frequencies):
    """
    Maps input coordinates to a higher-dimensional space using fixed frequencies.
    
    Args:
        x: list or array of shape (D,), input coordinates.
        frequencies: list or array of shape (L,), scalar frequency values gamma_l.
        
    Returns:
        z: list of floats, shape (2*L*D,), concatenated sine and cosine features.
    """
    z = []
    for gamma in frequencies:
        for coord in x:
            scaled = gamma * coord
            z.append(math.sin(scaled))
            z.append(math.cos(scaled))
    return z
```

## Subtopics

### [Fourier Feature Networks](2765-fourier-feature-networks.md)
Fourier Feature Networks address spectral bias by replacing the network's internal featurizer with a fixed, high-dimensional Fourier embedding [2765]. Unlike standard MLPs that must learn high-frequency kernels, this method uses a random frequency matrix $\mathbf{B} \in \mathbb{R}^{d \times B}$ to project inputs into a space where high-frequency variations become linear [2765]. The embedding is computed as $\Gamma(\mathbf{x}) = [\cos(2\pi \mathbf{B}\mathbf{x}), \sin(2\pi \mathbf{B}\mathbf{x})]$ [2765]. The matrix $\mathbf{B}$ is typically initialized with elements drawn from a Gaussian distribution $\mathcal{N}(0, \sigma^2)$ or a uniform distribution [2765]. This method allows standard MLPs with ReLU activations to predict complex signals effectively [2765].

### [Standard Fourier Positional Encoding](18385-standard-fourier-positional-encoding.md)
Standard Fourier Positional Encoding maps coordinates using fixed, deterministic frequencies rather than randomized ones [18385]. It uses $L$ frequency bands, typically generated as $\gamma_l = 2^l$ for $l=0,\dots,L-1$ [18385]. The output vector concatenates sine and cosine terms for each dimension and frequency band: $[\sin(\gamma_0 \mathbf{x}), \cos(\gamma_0 \mathbf{x}), \dots, \sin(\gamma_{L-1} \mathbf{x}), \cos(\gamma_{L-1} \mathbf{x})]$ [18385]. In reference implementations, $L=10$ is common [18385]. This serves as a static feature initialization layer for subsequent neural processing [18385].

### Fixed Sine/Cosine Positional Encoding
A baseline variant using fixed sine/cosine positional encoding for 3D Gaussian centers, often used in appearance modeling ablations [S1]. On the Brandenburg Gate scene, this method achieves PSNR 18.66, SSIM 0.763, LPIPS 0.347 [S1]. On the Trevi Fountain scene, it achieves PSNR 19.91, SSIM 0.741, LPIPS 0.305 [S1]. It is compared against affine color transformations and learned hash encodings (SWAG), with SWAG outperforming this baseline in handling in-the-wild appearance variations [S1].

## Background
The fixed sine/cosine variant is used as a baseline for appearance modeling in splatting methods [S1]. Not given in the sources.

## Sources
[S1] SWAG: Splatting in the Wild images with Appearance-conditioned Gaussians, https://doi.org/10.48550/arXiv.2403.10427, fetched 2026-10-29
