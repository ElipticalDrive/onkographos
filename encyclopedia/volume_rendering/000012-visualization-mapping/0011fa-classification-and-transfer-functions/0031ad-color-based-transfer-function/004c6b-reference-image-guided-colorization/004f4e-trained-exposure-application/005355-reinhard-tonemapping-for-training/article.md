# Reinhard Tonemapping for Training

Also called: HDR to sRGB conversion, Image Format Conversion for Neural Networks

## Overview
This method converts high-dynamic-range (HDR) linear radiance outputs from differentiable renderers into display-referred sRGB images suitable for neural network training [S1, unofficial]. It prevents numerical instabilities and out-of-distribution inputs by compressing unbounded radiance values into a bounded, perceptually plausible range [S1, unofficial]. Unlike [ExpModel](14212-expmodel.md), which applies a learned per-image color transform, this method uses a fixed mathematical pipeline to ensure consistent color representation and prevent saturation during learning [S1, unofficial].

## How it works
**Inputs:** Rendered RGB image with unbounded linear radiance values (e.g., from Mitsuba 3) [S1, unofficial].

**Outputs:** sRGB image with normalized, perceptually uniform intensities [S1, unofficial].

**Data Structures:** Input is a 3-channel floating-point tensor representing linear radiance [S1, unofficial]. Output is a 3-channel tensor representing sRGB values in the range $[0, 1]$ [S1, unofficial].

**Steps:**
1. **Basis Transformation:** Transform the renderer’s internal RGB basis to linear sRGB [S1, unofficial].
2. **Reinhard Tonemapping:** Apply Reinhard tonemapping to compress the unbounded HDR radiance into a bounded interval [S1, unofficial]. This step applies a simple luminance normalization that preserves detail while preventing saturation [S1, unofficial].
3. **Gamma Encoding:** Apply the sRGB transfer function (gamma encoding) to yield images with normalized, perceptually uniform intensities [S1, unofficial].

**Formulas:**
The standard Reinhard tonemapping formula for a single channel value $c$ is:
$$ c_{\text{tonemapped}} = \frac{c}{1 + c} $$
where $c$ is the linear radiance value for that channel [G]. This maps $[0, \infty)$ to $[0, 1)$ [G].

The sRGB gamma curve is defined as:
$$ c_{\text{srgb}} = \begin{cases} 12.92 \, c_{\text{tonemapped}} & \text{if } c_{\text{tonemapped}} \le 0.0031308 \\ 1.055 \, c_{\text{tonemapped}}^{1/2.4} - 0.055 & \text{if } c_{\text{tonemapped}} > 0.0031308 \end{cases} $$
[G].

**Parameters:**
Reinhard compression factor is implicitly $1$ in the standard formula $\frac{c}{1+c}$ [G]. The sRGB gamma exponent is $2.4$ for the power function part [G]. The threshold for the linear segment is $0.0031308$ [G].

**Edge Cases and Pitfalls:**
Raw Mitsuba outputs contain unbounded scenereferred radiance values that are out-of-distribution for networks such as ResNet [S1, unofficial]. Without tonemapping, these values can cause numerical instability [S1, unofficial]. The tonemapping step prevents saturation by compressing the dynamic range [S1, unofficial]. The transformation preserves perceptual detail while bounding the values [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def reinhard_tonemapping_for_training(hdr_image: torch.Tensor) -> torch.Tensor:
    # Step 1: Transform renderer's internal RGB basis to linear sRGB
    # The source specifies this step but does not provide the conversion matrix [S1, unofficial].
    # Assuming the input is already in a linear color space with sRGB primaries:
    linear_srgb = hdr_image

    # Step 2: Apply Reinhard tonemapping
    # Formula: c / (1 + c)
    tonemapped = linear_srgb / (1.0 + linear_srgb)

    # Step 3: Apply sRGB transfer function (gamma encoding)
    threshold = 0.0031308
    linear_part = 12.92 * tonemapped
    gamma_part = 1.055 * (tonemapped ** (1.0 / 2.4)) - 0.055
    srgb_image = torch.where(tonemapped <= threshold, linear_part, gamma_part)

    return srgb_image
```

## Subtopics

### Gamma Tone Mapping
Uses a fixed gamma function $g(c_0) = c_0^{1/2.2}$ instead of a learnable MLP for tone mapping [S2]. This is chosen because there is no significant difference in performance when either is employed, due to the consistent exposure of the dataset [S2]. Here, $c_0$ denotes the predicted radiance from the NeRF [S2].

### PQ Color Space Training
A technique for modeling HDR images by directly training in the PQ color space instead of linear RGB space [S3]. This addresses challenges in regressing and interpolating accurate color values with large radiance ranges, avoiding ambiguity in density/weight prediction caused by exponential activation baselines [S3]. The method replaces the exponential color activation function with a sigmoid function to avoid exploding values and improve color prediction [S3]. Directly modeling colors in linear RGB space poses challenges when a large range of radiance is present, whereas PQ color space mitigates this [S3].

## Operating characteristics
Time complexity is $O(N)$ where $N$ is the number of pixels, as the operations are element-wise [G]. Memory complexity is $O(N)$ for storing the output image [G]. Strengths include preventing numerical instabilities and out-of-distribution inputs for neural networks [S1, unofficial]. It ensures consistent color representation [S1, unofficial]. It compresses unbounded HDR radiance into a bounded, perceptually plausible range [S1, unofficial]. When to use is when rendering with differentiable renderers that output unbounded HDR linear radiance (e.g., Mitsuba 3) and the goal is to train neural networks that expect bounded, display-referred inputs [S1, unofficial]. When not to use is when the training pipeline requires learned exposure adjustments or when the dataset has inconsistent exposure that might benefit from adaptive tone mapping [S2].

## Background
This method was introduced in the context of using physically based differentiable rendering to probe vision models for 3D scene understanding [S1, unofficial]. It addresses the need to convert Mitsuba 3's unbounded HDR linear radiance output into display-referred sRGB images suitable for neural network training [S1, unofficial]. The approach is based on standard computer graphics practices for HDR to LDR conversion, specifically using Reinhard tonemapping and sRGB gamma encoding [S1, unofficial].

## Sources
[S1] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
[S2] DP-NeRF: Deblurred Neural Radiance Field with Physical Scene Priors, https://arxiv.org/abs/2211.12046v4, fetched 2026-10-26
[S3] VR-NeRF: High-Fidelity Virtualized Walkable Spaces, https://doi.org/10.1145/3610548.3618139, fetched 2026-10-28
