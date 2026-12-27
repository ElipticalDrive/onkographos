# TorchRadon
Also called: Differentiable Radon Transform, Implementation Details (TorchRadon), TorchRadon library
## Overview
TorchRadon is a PyTorch-integrated library that computes differentiable Radon forward and backward projections, enabling gradient-based optimization for tomographic reconstruction [S1, unofficial]. It builds on [Fourier-space Projection Operations](6356-fourier-space-projection-operations.md) and differs from [Radon Transform (Direct)](17030-radon-transform-direct.md) by supporting automatic differentiation through the projection and back-projection operators, allowing direct integration into deep learning pipelines [S1, unofficial].
## How it works
**Inputs and outputs:** The method takes a 2D or 3D spatial volume (PyTorch tensor) and a set of projection angles as inputs. The forward projection outputs a sinogram (line integrals), and the backward projection outputs a reconstructed volume [S1, unofficial].
**Data structures:** Volumes and sinograms are stored as contiguous PyTorch tensors. Geometry parameters (detector spacing, angle range, interpolation type) are stored in configuration objects passed to the projection kernels [G].
**Steps:** 
1. Initialize the projection geometry and interpolation settings (linear or cubic) [G].
2. Compute the forward projection by sampling line integrals along the specified angles, mathematically equivalent to matrix-vector multiplication with $A$ [S1, unofficial].
3. Compute the backward projection by distributing sinogram values back along the ray paths, mathematically equivalent to multiplication with $A^T$ [S1, unofficial].
4. Attach the operations to PyTorch's computational graph to enable automatic gradient computation during backpropagation [S1, unofficial].
**Formulas:** Forward projection: $p = A x$. Backward projection: $v = A^T p$, where $x$ is the volume, $p$ is the sinogram, and $v$ is the back-projected volume [S1, unofficial].
**Parameters:** Interpolation type (linear for speed, cubic for accuracy), detector spacing, and angle range. Typical values: 180 angles for 2D tomography, linear interpolation for real-time training, cubic for high-fidelity reconstruction [G].
**Edge cases and pitfalls:** Boundary artifacts arise from interpolation near volume edges; precision loss can occur with non-unit cell sizes or extreme grazing angles; memory usage scales linearly with volume size and angle count [G].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def forward_projection(volume: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    # Computes line integrals along specified angles (product with A)
    # TorchRadon handles ray tracing and interpolation [G]
    sinogram = torch.radon(volume, angles)  # [G]
    return sinogram

def backward_projection(sinogram: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    # Distributes sinogram values back to voxel space (product with A^T)
    # TorchRadon handles back-projection and interpolation [G]
    reconstruction = torch.iradon(sinogram, angles)  # [G]
    return reconstruction

# Example training step
volume = torch.randn(1, 1, 256, 256, requires_grad=True)
angles = torch.linspace(0, 180, 180)
sinogram = forward_projection(volume, angles)
loss = sinogram.sum()
loss.backward()
```
## Subtopics

### [Fan-Beam Radon Transform](11269-fan-beam-radon-transform.md)
Computes projections for a geometry where X-rays originate from a single fixed point source and are captured by a linear detector array. This configuration eliminates the linear source-detector translation required in parallel geometries, enabling faster angular-only scanning. Unlike the [Radon Transform](11306-radon-transform.md) which assumes parallel rays, this method models the divergent ray paths inherent to fan-beam acquisition. It allows for direct reconstruction or rebinning to parallel geometry.

### [Radon Transform](11306-radon-transform.md)
The Radon transform is a linear, translation-invariant mathematical operation that projects a 2D spatial function $f(x,y)$ onto line integrals along a direction $\theta$, forming the theoretical foundation for tomographic data acquisition. It models the forward acquisition process by transforming a continuous 2D function into a 1D projection $R_\theta(\rho)$ for a specific angle $\theta$ and radial distance $\rho$. Unlike iterative solvers that model noise statistics or complex system geometry, the Radon transform provides a deterministic, closed-form mapping to a sinogram, which serves as the input for analytic reconstruction methods like Filtered Back-Projection (FBP).

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Strengths:** Integrates seamlessly with PyTorch, enabling gradient calculation for all inputs [S1, unofficial].
*   **Limitations:** Specific performance metrics or hardware scaling details are not provided in the sources [S1, unofficial].
*   **When to use:** When differentiable forward and backward projections are required within a PyTorch-based deep learning model for tomography [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].
## Background
The TorchRadon library was introduced in the context of "Generative Tomography Reconstruction" [S1, unofficial]. It was used to compute and differentiate Radon forward and backward projections (products with $A$ and $A^T$) to enable backpropagation of gradients in a deep learning model [S1, unofficial]. The library is integrated with PyTorch [S1, unofficial].
## Sources
[S1] Generative Tomography Reconstruction, https://core.ac.uk/works/91148923, fetched 2026-10-31 (unofficial)
