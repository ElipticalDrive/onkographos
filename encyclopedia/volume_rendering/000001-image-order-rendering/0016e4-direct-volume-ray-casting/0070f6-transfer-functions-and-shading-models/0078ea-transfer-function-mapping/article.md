# Transfer Function Mapping
## Overview
Transfer Function Mapping defines the mechanism by which scalar (or multi-scalar) volume data values are mapped to optical properties—specifically color $\mathbf{c} \in [0,1]^3$ and opacity $\alpha \in [0,1]$—for direct volume ray casting [G]. It solves the problem of visualizing internal structures by determining which voxels are visible and how they contribute to the final image [G]. This family is distinct from [Lighting and Shading Techniques](8281-lighting-and-shading-techniques.md) because it operates on material properties rather than surface interaction, and from [Direct Volume Rendering with Phong Illumination](8307-direct-volume-rendering-with-phong-illumination.md) by focusing strictly on the parameterization and application of the mapping function $T: V \rightarrow (\mathbf{c}, \alpha)$ [G].
## Shared principles
All methods in this family operate on the scalar field $V(\mathbf{p})$ sampled at positions $\mathbf{p}$ along the ray [G]. The core mechanism involves a transfer function $T$ that maps the scalar value to a color vector $\mathbf{c} \in [0,1]^3$ and an opacity scalar $\alpha \in [0,1]$:
$$ T: V \rightarrow (\mathbf{c}, \alpha) $$
These values are subsequently used in the front-to-back compositing equation defined in [Direct volume ray casting](19-direct-volume-ray-casting.md) [G]. Transfer functions are typically parameterized by control points $(V_k, \mathbf{c}_k, \alpha_k)$ with interpolation between points [G]. Classification and shading details are covered in the parent [Transfer Functions and Shading Models](18779-transfer-functions-and-shading-models.md).
## Subtopics

### [Transfer Function and Opacity Mapping](2789-transfer-function-and-opacity-mapping.md)
Renders the volume using opacity mapped to a transfer function texture. It solves the problem of translating raw scalar field values into a perceptually meaningful image by defining how data ranges correspond to RGBA outputs. Unlike [Direct Volume Rendering with Phong Illumination](8307-direct-volume-rendering-with-phong-illumination.md), which focuses on lighting models, or [Pre-integrated Volume Rendering](5327-pre-integrated-volume-rendering.md), which focuses on integration accuracy, this family focuses strictly on the parameterization and application of the mapping function $T: V \rightarrow (\mathbf{c}, \alpha)$.

### [Programmable Transfer Function DVR](8220-programmable-transfer-function-dvr.md)
Replaces traditional texture-based transfer function lookups with a function call at every sample location to compute color and opacity. This approach trades memory fetches for computation, enabling real-time parameter modification and swift interaction without CPU-GPU data transfer bottlenecks. It differs from [Pre-integrated Volume Rendering](5327-pre-integrated-volume-rendering.md) by focusing on computational parameterization rather than pre-computed integration, and from [Direct Volume Rendering with Phong Illumination](8307-direct-volume-rendering-with-phong-illumination.md) by explicitly defining the transfer function as a programmable shader routine rather than a fixed lookup, though it often incorporates shading to enhance depth perception.

### [Transfer Functions and Color Encoding](17709-transfer-functions-and-color-encoding.md)
Defines the mapping from scalar (or multi-scalar) volume data to optical properties for direct volume ray casting. It solves the problem of visualizing internal structures by determining which voxels are visible and how they contribute to the final image. This family is distinct from [Lighting and Shading Techniques](8281-lighting-and-shading-techniques.md) because it operates on the material properties (color/opacity) rather than the surface interaction (illumination), and from [Transfer Functions and Opacity Mapping](2789-transfer-function-and-opacity-mapping.md) by explicitly handling multi-dimensional color output and multi-variable data integration.

### [Perceptually Linear Transfer Function](20025-perceptually-linear-transfer-function.md)
Maps volume density values to transfer function inputs such that the resulting rendered intensities are linear in Just Noticeable Difference (JND) space, optimizing the use of High Dynamic Range (HDR) display contrast for human perception. Unlike methods that specify transfer functions on a logarithmic scale to address exponential transparency alone, this method accounts for the non-linear sensitivity of the human visual system at different luminance levels, ensuring that equal steps in the transfer function correspond to equal perceptual steps in the final image.

## Background
Not given in the sources.

## Sources
Not given in the sources.
