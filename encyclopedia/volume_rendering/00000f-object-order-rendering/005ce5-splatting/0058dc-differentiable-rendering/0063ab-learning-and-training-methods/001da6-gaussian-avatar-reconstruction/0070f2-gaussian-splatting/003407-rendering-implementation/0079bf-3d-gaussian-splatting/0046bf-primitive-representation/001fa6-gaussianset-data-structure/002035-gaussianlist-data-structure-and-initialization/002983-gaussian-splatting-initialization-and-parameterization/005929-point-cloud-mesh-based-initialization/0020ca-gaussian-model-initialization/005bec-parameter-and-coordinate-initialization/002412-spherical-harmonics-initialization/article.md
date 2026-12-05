# Spherical Harmonics Initialization

## Overview
Spherical Harmonics Initialization sets the initial view-dependent color coefficients for 3D Gaussian splats by mapping input RGB values to the zeroth-order (DC) spherical harmonic basis function [S1, unofficial]. It solves the problem of providing a geometrically consistent starting point for appearance optimization, ensuring that the initial render matches the input data's average color while leaving higher-order view-dependent terms at zero [S1, unofficial]. It builds on [Parameter and Coordinate Initialization](17024-parameter-and-coordinate-initialization.md) and is used alongside [Spherical Harmonics Evaluation](3848-spherical-harmonics-evaluation.md) and [Splat Initialization from Normalized Coordinates](3595-splat-initialization-from-normalized-coordinates.md).

## How it works
**Inputs:**
- `rgb`: A tensor of shape $(N, 3)$ containing the initial RGB color values for $N$ Gaussians [S1, unofficial].

**Outputs:**
- `sh_coeffs`: A tensor of shape $(N, 27)$ containing the initialized spherical harmonic coefficients [S1, unofficial].

**Data Structures:**
- The SH coefficients are stored in a tensor allocated as $(N, 3, 9)$ before being flattened to $(N, 27)$ [S1, unofficial].

**Steps:**
1. Allocate a zero tensor of shape $(N, 3, 9)$ [S1, unofficial].
2. Assign the scaled RGB values to the DC coefficient index (0) for all channels [S1, unofficial].
3. Flatten the last two dimensions to produce a tensor of shape $(N, 27)$ [S1, unofficial].

**Formula:**
$$ c_{0} = \frac{\text{RGB}}{0.28209479177387814} $$
where $c_0$ is the DC SH coefficient and RGB is the input color [S1, unofficial].

**Parameters:**
- `alpha = 0.28209479177387814`: Normalization constant for the zeroth-order spherical harmonic basis function [S1, unofficial].

**Edge Cases and Pitfalls:**
- Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def initialize_sh(rgb: torch.Tensor) -> torch.Tensor:
    N = rgb.shape[0]
    sh_coeffs = torch.zeros((N, 3, 9), device=rgb.device, dtype=rgb.dtype)
    alpha = 0.28209479177387814
    sh_coeffs[:, :, 0] = rgb / alpha
    sh_coeffs = sh_coeffs.view(N, 27)
    return sh_coeffs
```

## Subtopics

### [Splat Initialization from Normalized Coordinates](3595-splat-initialization-from-normalized-coordinates.md)
[Splat Initialization from Normalized Coordinates](3595-splat-initialization-from-normalized-coordinates.md): Initializes a single splat with SH degree 3 from normalized coordinates, deriving DC color from position rather than external RGB values. Choose when input lacks explicit color data.

### [Spherical Harmonics Evaluation](3848-spherical-harmonics-evaluation.md)
[Spherical Harmonics Evaluation](3848-spherical-harmonics-evaluation.md): Computes view-dependent RGB color by projecting SH coefficients onto a viewing direction. Choose during the rendering pass rather than initialization.

### [Appearance Feature Initialization and Training Schedule](13489-appearance-feature-initialization-and-training-schedule.md)
[Appearance Feature Initialization and Training Schedule](13489-appearance-feature-initialization-and-training-schedule.md): Defines a staged training protocol that decouples appearance optimization from geometry. Choose when using a delayed appearance introduction schedule.

## Operating characteristics

## Background
Spherical Harmonics Initialization is a method within the 3D Gaussian Splatting framework that initializes spherical harmonic coefficients by setting only the zeroth-order (DC) term from RGB colors [S1, unofficial]. The method relies on the mathematical property that the zeroth-order spherical harmonic is a constant function, allowing direct mapping of RGB values to the DC coefficient via normalization [S1, unofficial].

## Sources
[S1] https://github.com/WangFeng18/3d-gaussian-splatting, https://github.com/WangFeng18/3d-gaussian-splatting, fetched 2026-10-30 (unofficial)
