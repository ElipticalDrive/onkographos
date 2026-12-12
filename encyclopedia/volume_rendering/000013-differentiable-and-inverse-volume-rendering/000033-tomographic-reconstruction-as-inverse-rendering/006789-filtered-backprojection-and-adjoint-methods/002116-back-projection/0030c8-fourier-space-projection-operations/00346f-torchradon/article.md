# TorchRadon

Also called: Differentiable Radon Transform, Implementation Details (TorchRadon), TorchRadon library

## Overview
TorchRadon is a PyTorch-integrated library providing differentiable forward and backward Radon projection operators [S1, unofficial]. It enables the computation and differentiation of Radon projections within deep learning pipelines, allowing gradients to be backpropagated through these linear operations [S1, unofficial]. It is distinguished from non-differentiable alternatives by its native support for gradient computation through the projection operations, facilitating integration into larger neural network architectures [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 2D or 3D tensor representing the object space (e.g., a binarized image or volume) [S1, unofficial].
- Output: A tensor representing the sinogram (forward projection) or the back-projected image (backward projection) [S1, unofficial].

**Data Structures:**
- The library operates on PyTorch tensors [S1, unofficial].

**Steps:**
1. Initialize the TorchRadon module within a PyTorch computational graph [S1, unofficial].
2. For forward projection, compute the product with the system matrix $A$ to generate the sinogram [S1, unofficial].
3. For backward projection, compute the product with the transpose matrix $A^T$ to back-project the sinogram [S1, unofficial].
4. Utilize PyTorch's autograd engine to compute gradients with respect to the input tensor during the backward pass [S1, unofficial].

**Formulas:**
- Forward Projection: $y = Ax$
- Backward Projection: $x' = A^T y$
Where $x$ is the input image, $y$ is the sinogram, and $A$ is the projection operator matrix [S1, unofficial].

**Parameters:**
- Not given in the sources.

**Edge Cases and Pitfalls:**
- The sources do not specify precision limits or boundary handling details [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
from torchradon import Radon

# Initialize the Radon transform
# Note: Specific constructor arguments (e.g., angles, detector resolution) are not provided in the source [S1, unofficial]
radon = Radon()

# Define input image tensor
x = torch.randn(1, 1, 256, 256, requires_grad=True)

# Forward projection (product with A)
y = radon(x)

# Backward projection (product with A^T)
x_back = radon(y, back=True)

# Compute loss and backpropagate
loss = x_back.sum()
loss.backward()
```

## Subtopics

### [Fan-Beam Radon Transform](11269-fan-beam-radon-transform.md)
The Fan-Beam Radon Transform computes projections for a geometry where X-rays originate from a single fixed point source and are captured by a linear detector array. This configuration eliminates the linear source-detector translation required in parallel geometries, enabling faster angular-only scanning. Unlike the [Radon Transform](11306-radon-transform.md) which assumes parallel rays, this method models the divergent ray paths inherent to fan-beam acquisition. It allows for direct reconstruction or rebinning to parallel geometry.

### [Radon Transform](11306-radon-transform.md)
The Radon transform maps a 2D spatial function to its line integrals along parallel rays at various angles, producing a sinogram. It models the continuous tomographic forward acquisition process by integrating object contrast along straight projection paths. It is distinguished from other projection methods by its strict parallel-beam geometry and direct line-integral formulation.

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Strengths and Limitations:** The primary strength is differentiability within PyTorch, facilitating gradient-based optimization for tomographic reconstruction [S1, unofficial]. Limitations are not specified in the sources [S1, unofficial].
- **When to use:** Use when integrating Radon projections into a differentiable deep learning pipeline [S1, unofficial].
- **When not to use:** Not specified in the sources [S1, unofficial].

## Background
TorchRadon was introduced as a library to facilitate the computation and differentiation of Radon forward and backward projections within PyTorch [S1, unofficial]. It is used in generative tomography reconstruction tasks, where the model requires the ability to backpropagate gradients through the projection operations [S1, unofficial]. The library allows for the integration of these linear, differentiable operations into larger neural network architectures [S1, unofficial].

## Sources
[S1] Generative Tomography Reconstruction, https://core.ac.uk/works/91148923, fetched 2026-10-31 (unofficial)
