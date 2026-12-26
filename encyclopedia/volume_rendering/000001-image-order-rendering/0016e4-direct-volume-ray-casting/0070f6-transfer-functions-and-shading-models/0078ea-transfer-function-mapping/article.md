# Transfer Function Mapping

## Overview
This family encompasses methods for mapping scalar volume data $V(\mathbf{p})$ to optical properties (color $\mathbf{c}$ and opacity $\alpha$) for direct volume ray casting [G]. It solves the problem of visualizing internal structures by converting raw density values into transmittance and color attributes used in the front-to-back compositing equation [19-direct-volume-ray-casting.md] [G]. It sets itself apart from [Programmable Transfer Function DVR](8220-programmable-transfer-function-dvr.md) by focusing on standard parametric mapping (often via textures or piecewise functions) rather than arbitrary shader code, and from [Transfer Functions and Color Encoding](17709-transfer-functions-and-color-encoding.md) by explicitly handling the opacity component which governs transmittance [G].

## Shared principles
All methods in this family operate on the scalar field $V(\mathbf{p})$ sampled at positions $\mathbf{p}$ along the ray [G]. The core mechanism involves a transfer function $T$ that maps the scalar value to a color vector $\mathbf{c} \in [0,1]^3$ and an opacity scalar $\alpha \in [0,1]$:
$$ T: V \rightarrow (\mathbf{c}, \alpha) $$
These values are subsequently used in the front-to-back compositing equation defined in [Direct volume ray casting](19-direct-volume-ray-casting.md) [G]. Transfer functions are typically parameterized by control points $(V_k, \mathbf{c}_k, \alpha_k)$ with interpolation between points [G]. Classification and shading details are covered in the parent [Transfer Functions and Shading Models](18779-transfer-functions-and-shading-models.md) [G].

## Subtopics

### [Transfer Function and Opacity Mapping](2789-transfer-function-and-opacity-mapping.md)
This method defines the mechanism for mapping scalar volume data $V(\mathbf{p})$ to color $\mathbf{c}$ and opacity $\alpha$ for direct volume ray casting [G]. It sets itself apart from [Programmable Transfer Function DVR](8220-programmable-transfer-function-dvr.md) by focusing on standard parametric mapping (often via textures or piecewise functions) rather than arbitrary shader code, and from [Transfer Functions and Color Encoding](17709-transfer-functions-and-color-encoding.md) by explicitly handling the opacity component which governs transmittance [G]. Choose this method when standard opacity-driven transmittance control is required without complex shader programming [G]. [Transfer Function and Opacity Mapping](2789-transfer-function-and-opacity-mapping.md)

### [Programmable Transfer Function DVR](8220-programmable-transfer-function-dvr.md)
This technique replaces traditional texture-based transfer function lookups with a shader function call at every sample location. It sets itself apart from sibling methods by computing optical properties algorithmically rather than via texture indexing, enabling real-time parameter modification and reducing CPU-GPU data transfer bottlenecks. Choose this method when interactive parameter modification and reduced memory fetch overhead are prioritized over texture-based lookup simplicity. [Programmable Transfer Function DVR](8220-programmable-transfer-function-dvr.md)

### [Transfer Functions and Color Encoding](17709-transfer-functions-and-color-encoding.md)
This family maps scalar or multi-component volume data to visual attributes (color and opacity) for direct volume ray casting [G]. It sets itself apart from [Transfer Function Mapping](24085-transfer-function-mapping.md) by focusing specifically on the color/opacity output generation mechanisms rather than the general parameterization interface, and from [Transfer Functions and Shading Models](18779-transfer-functions-and-shading-models.md) by excluding lighting calculations [G]. Choose this method when the primary goal is translating abstract numerical values into perceptible visual features like discrete tissue classification or multi-channel data fusion [G]. [Transfer Functions and Color Encoding](17709-transfer-functions-and-color-encoding.md)

### [Perceptually Linear Transfer Function](20025-perceptually-linear-transfer-function.md)
This method maps volume density values to transfer function inputs such that the resulting rendered intensities are linear in Just Noticeable Difference (JND) space. It sets itself apart from other approaches by accounting for the non-linear sensitivity of the human visual system at different luminance levels, ensuring equal steps in the transfer function correspond to equal perceptual steps in the final image, unlike methods that only address exponential transparency on a logarithmic scale. Choose this method when optimizing High Dynamic Range (HDR) display contrast for human perception and perceptual linearity is critical. [Perceptually Linear Transfer Function](20025-perceptually-linear-transfer-function.md)

## Background
Not given in the sources.

## Sources
