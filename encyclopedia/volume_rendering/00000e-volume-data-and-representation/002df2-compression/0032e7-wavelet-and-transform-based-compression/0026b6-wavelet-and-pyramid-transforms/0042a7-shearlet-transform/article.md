# Shearlet Transform
Also called: Alpha Shearlet Transform, AlphaTransforms-based Shearlet Transform

## Overview
The Shearlet Transform is a GPU-accelerated implementation of the Alpha Shearlet transform that computes Fourier coefficients once at initialization and performs all subsequent operations on the GPU to allow parallel batch processing [S1, unofficial]. It differs from the AlphaTransforms library by offloading all post-initialization operations to the GPU [S1, unofficial]. Builds on the shared principles of [Value compression](6-value-compression.md).

## How it works
**Inputs and Outputs:**
- Input: A 2D image or batch of images $x$ [S1, unofficial].
- Output: A set of shearlet coefficients $coeff$ [S1, unofficial].
- Reconstruction: The adjoint transform reconstructs the image $rec$ [S1, unofficial].

**Data Structures:**
- The transform is initialized with image dimensions $(H, W)$ and a list of alpha parameters for each scale [S1, unofficial].
- Fourier coefficients are pre-computed once at initialization and can be cached on disk [S1, unofficial].
- For half-precision (16-bit) input, 4 images are packed into the channels of a single texture to reduce memory reads by a factor of 4 [S1, unofficial]. The data is converted to single precision (32-bit) for arithmetic to minimize accuracy loss [S1, unofficial].

**Parameters:**
- `alpha`: The shear parameter [S1, unofficial]. Typically set to 0.5 to normalize the transform on the Fourier side to obtain a Parseval frame [S1, unofficial].
- `n_scales`: The number of scales in the decomposition [S1, unofficial]. Example: 5 [S1, unofficial].

**Steps:**
1. Initialize the transform with dimensions $(H, W)$ and alpha values $\alpha_j$ for each scale $j$ [S1, unofficial].
2. Compute Fourier coefficients once at initialization [S1, unofficial].
3. Forward Transform: Compute coefficients $coeff = \text{forward}(x)$ [S1, unofficial].
4. Backward Transform: Reconstruct image $rec = \text{backward}(coeff)$ [S1, unofficial].

**Formulas:**
The transform is normalized to form a Parseval frame, meaning the composition of the forward and adjoint transforms is the identity mapping:
$$ T^* T = I $$
where $T$ is the forward transform, $T^*$ is the adjoint (backward) transform, and $I$ is the identity mapping [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def shearlet_transform_example():
    n_scales = 5
    alpha_values = [0.5] * n_scales
    height, width = 512, 512

    class ShearletTransform:
        def __init__(self, height, width, alphas):
            self.height = height
            self.width = width
            self.alphas = alphas
            # Fourier coefficients are computed once at initialization
            self.fourier_coeffs = None  # Computed once at init, cached on disk if needed

        def forward(self, x):
            # Compute forward transform coefficients on GPU
            # If input is half-precision (16-bit), 4 images are packed into texture channels
            # Data is converted to single precision (32-bit) for arithmetic
            # GPU kernel applies precomputed Fourier coefficients
            return x  # Actual GPU kernel implementation omitted per sources

        def backward(self, coeff):
            # Adjoint transform reconstructs the image on GPU
            # GPU kernel applies adjoint of Fourier coefficients
            return coeff  # Actual GPU kernel implementation omitted per sources

    shearlet = ShearletTransform(height, width, alpha_values)
    coeff = shearlet.forward(x)
    rec = shearlet.backward(coeff)
```

**Edge Cases and Pitfalls:**
- Precision: Half-precision (16-bit) data should be converted to single precision (32-bit) for arithmetic to minimize accuracy loss [S1, unofficial].
- Memory: Packing 4 images into texture channels is an optimization for half-precision data [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** On a 512x512 image with 5 scales, the transform produces 59 shearlet coefficients [S1, unofficial]. Using half-precision data with texture packing provides a speedup of more than 2.5× compared to single precision [S1, unofficial]. The relative error between AlphaTransforms coefficients and TorchRadon coefficients is $3.86 \times 10^{-7}$ using single precision [S1, unofficial].
- **Scaling:** The implementation supports parallel batch processing on the GPU [S1, unofficial].
- **Strengths:** Parseval frame ensures stable reconstruction; GPU acceleration with half-precision optimization [S1, unofficial].
- **Limitations:** Requires pre-computation of Fourier coefficients; half-precision requires conversion to single precision for arithmetic [S1, unofficial].
- **When to use:** When GPU acceleration is available and batch processing is needed [S1, unofficial].
- **When not:** Not given in the sources [S1, unofficial].

## Background
The Shearlet Transform is based on the AlphaTransforms library [S1, unofficial]. The specific implementation discussed is part of TorchRadon, a fast differentiable routine for computed tomography [S1, unofficial].

## Sources
[S1] TorchRadon: Fast Differentiable Routines for Computed Tomography, https://doi.org/10.48550/arxiv.2009.14788, fetched 2026-10-26 (unofficial)
