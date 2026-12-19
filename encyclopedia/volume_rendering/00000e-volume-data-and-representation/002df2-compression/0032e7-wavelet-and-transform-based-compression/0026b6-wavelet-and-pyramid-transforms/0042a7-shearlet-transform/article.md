# Shearlet Transform
Also called: Alpha Shearlet Transform, AlphaTransforms-based Shearlet Transform

## Overview
The Shearlet Transform is a GPU-accelerated implementation of the Alpha Shearlet transform that computes Fourier coefficients once at initialization and performs all subsequent operations on the GPU to allow parallel batch processing [S1, unofficial]. It differs from the AlphaTransforms library by offloading all post-initialization operations to the GPU [S1, unofficial]. Builds on the shared principles of [Wavelet and Pyramid Transforms](3856-wavelet-and-pyramid-transforms.md).

## How it works
**Inputs and Outputs:**
- Input: A 2D image or batch of images $x$ [S1, unofficial].
- Output: A set of shearlet coefficients $C$ [S1, unofficial].
- Reconstruction: The adjoint transform reconstructs the image $x_{rec}$ [S1, unofficial].

**Data Structures:**
- The transform is initialized with image dimensions $(H, W)$ and a list of alpha parameters $\alpha_j$ for each scale $j$ [S1, unofficial].
- Fourier coefficients are pre-computed once at initialization and can be cached on disk [S1, unofficial].
- For half-precision (16-bit) input, four images are packed into the channels of a single texture to reduce memory reads by a factor of four [S1, unofficial]. The data is converted to single precision (32-bit) for arithmetic to minimize accuracy loss [S1, unofficial].

**Numbered Steps:**
1. Initialize the transform with dimensions $(H, W)$ and alpha values $\alpha_j$ for each scale $j$ [S1, unofficial].
2. Compute Fourier coefficients once at initialization [S1, unofficial].
3. Forward Transform: Compute coefficients $C = \text{forward}(x)$ [S1, unofficial].
4. Backward Transform: Reconstruct image $x_{rec} = \text{backward}(C)$ [S1, unofficial].

**Formulas:**
The transform is normalized to form a Parseval frame, meaning the composition of the forward transform $T$ and its adjoint $T^*$ is the identity mapping:
$$T^* T = I$$
where $T$ is the forward transform, $T^*$ is the adjoint (backward) transform, and $I$ is the identity mapping [S1, unofficial].

**Parameters:**
- `alpha` ($\alpha$): The shear parameter [S1, unofficial]. Typically set to $0.5$ to normalize the transform on the Fourier side to obtain a Parseval frame [S1, unofficial].
- `n_scales`: The number of scales in the decomposition [S1, unofficial]. Example value is $5$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: Half-precision (16-bit) data must be converted to single precision (32-bit) for arithmetic operations to minimize accuracy loss [S1, unofficial].
- Memory Optimization: Packing four images into the channels of a single texture reduces memory reads by a factor of four for half-precision data [S1, unofficial].
- Accuracy: The relative error between AlphaTransforms coefficients and TorchRadon coefficients is $3.86 \times 10^{-7}$ using single precision [S1, unofficial].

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
            # Applies precomputed Fourier coefficients via GPU kernel [S1, unofficial]
            # If input is half-precision (16-bit), 4 images are packed into texture channels
            # Data is converted to single precision (32-bit) for arithmetic
            pass  # Returns transformed coefficients

        def backward(self, coeff):
            # Applies adjoint of Fourier coefficients via GPU kernel [S1, unofficial]
            pass  # Returns reconstructed image

    shearlet = ShearletTransform(height, width, alpha_values)
    coeff = shearlet.forward(x)
    rec = shearlet.backward(coeff)
```

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Memory reads are reduced by a factor of four for half-precision data by packing four images into the channels of a single texture [S1, unofficial].
- **Measured Performance:** On a 512x512 image with 5 scales, the transform produces 59 shearlet coefficients [S1, unofficial]. Using half-precision data with texture packing provides a speedup of more than 2.5× compared to single precision [S1, unofficial]. The relative error between AlphaTransforms coefficients and TorchRadon coefficients is $3.86 \times 10^{-7}$ using single precision [S1, unofficial].
- **Scaling:** The implementation supports parallel batch processing on the GPU [S1, unofficial].
- **Strengths:** Parseval frame ensures stable reconstruction; GPU acceleration with half-precision optimization [S1, unofficial].
- **Limitations:** Requires pre-computation of Fourier coefficients; half-precision requires conversion to single precision for arithmetic [S1, unofficial].
- **When to use:** When GPU acceleration is available and batch processing is needed [S1, unofficial].
- **When not:** Not explicitly defined, but the method is specifically optimized for GPU batch processing and half-precision workflows [S1, unofficial].

## Background
The Shearlet Transform is based on the AlphaTransforms library [S1, unofficial]. The specific implementation discussed is part of TorchRadon, a fast differentiable routine for computed tomography [S1, unofficial].

## Sources
[S1] TorchRadon: Fast Differentiable Routines for Computed Tomography, https://doi.org/10.48550/arxiv.2009.14788, fetched 2026-10-26 (unofficial)
