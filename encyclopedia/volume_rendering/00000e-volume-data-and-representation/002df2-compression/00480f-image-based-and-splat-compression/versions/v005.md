# Image-Based and Splat Compression


## Overview
Image-Based and Splat Compression transforms unstructured volumetric or Gaussian splat data into structured 2D grids or texture maps to leverage highly optimized image codecs (PNG, JPEG, EXR) for storage and transmission [G]. It differs from sibling methods like [Sparse structures](5-sparse-structures.md) or [Wavelet and Transform-based Compression](6879-wavelet-and-transform-based-compression.md) by explicitly mapping 3D spatial attributes onto 2D planes to exploit spatial locality and standard image compression pipelines, rather than compressing raw 1D arrays or sparse voxel grids directly [G].

## Shared principles
All compression methods in this family share the mechanism described in [Compression](4-compression.md).

## Subtopics

### [Splat parameter encoding and codec selection](5019-splat-parameter-encoding-and-codec-selection.md)
This method encodes rotation (as a quaternion), scale, and optionally a spherical harmonics (SH) index into a compact byte array. It applies a width-aware per-dtype compressor policy (Blosc-zstd level 9 with selective byte shuffling) to minimize storage size while maintaining rendering fidelity. It differs from raw storage by introducing discrete compression levels and from position encoding by handling multi-component vectors and optional metadata indices. It builds on [Image-Based and Splat Compression](12178-image-based-and-splat-compression.md).

### [Self-Organizing Gaussians (SOG)](6140-self-organizing-gaussians-sog.md)
Self-Organizing Gaussians (SOG) solves the compression bottleneck of unstructured 3D Gaussian Splatting by mapping scattered Gaussian attributes onto a structured 2D grid. This spatial organization groups similar attributes together, transforming the data into a format compatible with standard image codecs such as PNG, JPEG, and EXR. Unlike methods that predict feature planes, SOG directly projects attributes into 2D maps to leverage existing image compression pipelines.

### [PngCompression](11785-pngcompression.md)
PngCompression is a lossy compression technique for 3D Gaussian splats that encodes spatial and scale parameters into PNG image files and uses K-means clustering to compress spherical harmonic coefficients. It differs from sibling methods by mapping 1D Gaussian arrays onto 2D square grids to exploit spatial locality for JPEG/PNG compression efficiency, rather than using generic codecs or pure vector quantization.

### CodecGS
Uses tri-plane architecture and video coding techniques for feature plane compression.

### Texture Image Storage
- **Step:** Alpha channel is squeezed into the first feature channel: alpha is one when the first feature channel is non-zero, and zero when the channel is zero [S1]. Large texture images are split into multiple 4096x4096 texture images [S1].
- **Parameter:** Features to be stored are 8-dimensional [S1].
- **Layout:** Two PNG images are used to store features. Each PNG image has 4 channels, so two PNG images have a total of 8 channels to store 8-d features [S1].
- **Pitfall:** Phones have a hardware constraint that texture size must be a power of 2 and at most 4096x4096 [S1].

## Background
Not given in the sources.

## Sources
[S1] MobileNeRF: Exploiting the Polygon Rasterization Pipeline for Efficient Neural Field Rendering on Mobile Architectures, https://doi.org/10.1109/cvpr52729.2023.01590, fetched 2026-10-26
