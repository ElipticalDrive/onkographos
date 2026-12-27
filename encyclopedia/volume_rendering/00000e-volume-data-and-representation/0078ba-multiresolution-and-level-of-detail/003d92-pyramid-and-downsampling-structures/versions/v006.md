# Pyramid and Downsampling Structures
## Overview
Pyramid and Downsampling Structures generate a hierarchy of data representations at decreasing spatial resolutions to accelerate volume rendering, reduce aliasing, and manage memory bandwidth [S2, unofficial]. This family solves the problem of rendering large volumetric datasets that exceed GPU memory capacity or require interactive frame rates by allowing the renderer to sample from coarser levels when the viewing distance is large or when the local feature size is small relative to the pixel footprint [S2, unofficial]. It sets itself apart from [Wavelet-based Volume Rendering](1052-wavelet-based-volume-rendering.md) by typically operating in the spatial domain (averaging or morphological operations) rather than the frequency domain, and from [Mesh Simplification](1032-mesh-simplification.md) by preserving the regular grid structure of the volume data rather than modifying the topology of a mesh [G].

## Shared principles
Builds on [Multiresolution and level of detail](7-multiresolution-and-level-of-detail.md).

## Subtopics

### [VoxelGrid Down Sample](1014-voxelgrid-down-sample.md)
Reduces the resolution of a volumetric grid by an integer factor, aggregating voxel values to produce a coarser representation. It operates directly on the discrete voxel lattice, serving as a foundational reduction step for multiresolution hierarchies and enabling efficient level-of-detail rendering or memory-constrained storage.

### [Morphological Pyramid](1641-morphological-pyramid.md)
A multiresolution representation for Maximum Intensity Projection (MIP) volume rendering that uses morphological erosion and dilation combined with dyadic downsampling and upsampling to create a hierarchy of approximations and detail signals. It exploits the commutativity of the MIP operator with morphological dilation, allowing projection on coarse levels and avoiding expensive 3-D reconstruction.

### [Streaming MIP Implementation (Basic)](1803-streaming-mip-implementation-basic.md)
Projects detail coefficients from a morphological pyramid in decreasing order of their error contribution to approximate the Maximum Intensity Projection (MIP). It solves the problem of rendering large volumetric datasets that exceed GPU memory capacity by streaming coefficients progressively, offering finer granularity in approximation error control through simultaneous resorting of detail coefficients from all pyramid levels.

### [Downscaled Grid Map Generation](2338-downscaled-grid-map-generation.md)
Creates a low-resolution spatial coordinate representation alongside an index map that maps high-resolution coordinates to their corresponding low-resolution grid cells. It generates explicit coordinate and index tensors for spatial mapping rather than multi-scale filtered textures.

### [Mipmap Generation](2602-mipmap-generation.md)
Creates a hierarchy of downscaled volume data representations to enable multi-resolution rendering and faster traversal. It solves the problem of visual artifacts caused by mismatched sampling rates between the source data and the rendering resolution by selecting and interpolating from a hierarchy of pre-computed, downsampled data levels.

### [Progressive Downsampling](9860-progressive-downsampling.md)
Generates a hierarchy of data representations at decreasing spatial resolutions to accelerate volume rendering and optimization. It solves high computational cost by starting with a heavily downsampled input and progressively refining the resolution over time, rather than pre-computing all levels statically.

### [Locally Orderless Image (LOI)](11018-locally-orderless-image-loi.md)
A differentiable rendering optimization technique that replaces standard pixel-wise image comparison with matching of local histograms (distributions of intensity values) to extend gradient support for sparse gradients caused by motion in image space. It solves the problem of poor convergence and local minima in inverse rendering by matching entire intensity distributions within neighborhoods, preserving local variations and enabling reliable recovery from arbitrary initializations.

### Patch Merging Layer
- **Definition:** Downsamples spatial resolution by half while doubling channels by concatenating four overlapping spatial patches [S1, unofficial].
- **Steps:**
    1. Verify input dimensions are even: `assert H % 2 == 0 and W % 2 == 0` [S1, unofficial].
    2. Reshape to spatial: `x = x.view(B, H, W, C)` [S1, unofficial].
    3. Extract four overlapping patches: `x0 = x[:, 0::2, 0::2, :]`, `x1 = x[:, 1::2, 0::2, :]`, `x2 = x[:, 0::2, 1::2, :]`, `x3 = x[:, 1::2, 1::2, :]` [S1, unofficial].
    4. Concatenate along channel dimension: `x = torch.cat([x0, x1, x2, x3], -1)` [S1, unofficial].
    5. Reshape to sequence: `x = x.view(B, -1, 4 * C)` [S1, unofficial].
    6. Apply normalization: `x = self.norm(x)` [S1, unofficial].
    7. Apply linear reduction to halve channels: `x = self.reduction(x)` [S1, unofficial].
- **Parameters:** `input_resolution` (tuple of H, W), `dim` (number of input channels), `norm_layer` (default `nn.LayerNorm`) [S1, unofficial].
- **Layout:** Input tensor `x` shape `(B, H*W, C)`; Output tensor `x` shape `(B, H/2*W/2, 2*dim)` [S1, unofficial].
- **Code:** `x0 = x[:, 0::2, 0::2, :]`; `x = torch.cat([x0, x1, x2, x3], -1)` [S1, unofficial].

### Volumetric Multi-Resolution Hierarchy (3D Mip-Map)
- **Definition:** A hierarchy of alias-free volume buffers at different resolutions, generated using volume-sampled voxelization to support time-critical and space-critical applications [S2, unofficial].
- **Steps:**
    1. Filter out high frequencies exceeding the Nyquist frequency of the corresponding volume buffer by applying an ideal low-pass filter (sinc) with infinite support [S2, unofficial].
    2. In practice, approximate the ideal filter with filters of finite support; as resolution decreases (moving up the hierarchy), apply low-pass filters with wider support [S2, unofficial].
- **Parameters:** Filter types: zero order, cubic, or Gaussian, selected based on required speed and accuracy [S2, unofficial].

### Correlation Block
- **Definition:** A correlation block that uses a custom CUDA kernel (`alt_cuda_corr`) for efficient correlation computation on a feature pyramid [S3, unofficial].
- **Steps:**
    1. **Pyramid Construction (Logic in `__init__`):** Initialize pyramid with `(fmap1, fmap2)`. For each level `i` in `range(num_levels)`: Downsample `fmap1` and `fmap2` using `F.avg_pool2d` with kernel 2 and stride 2. Append downsampled pair to pyramid [S3, unofficial].
    2. **Inference Query (`__call__`):** Permute coords to `(B, H, W, 1)`. For each level `i`: Get `fmap1_i` and `fmap2_i` from pyramid. Reshape `coords_i` by dividing by `2**i`. Call `alt_cuda_corr.forward(fmap1_i, fmap2_i, coords_i, r)`. Squeeze dimension 1 from result. Append to `corr_list` [S3, unofficial].
    3. **Final Output:** Stack `corr_list` along dimension 1, reshape to `(B, -1, H, W)`, and divide by `sqrt(dim)` [S3, unofficial].
- **Pitfall:** The `__init__` method raises `NotImplementedError`, indicating this class is not fully implemented or is a placeholder [S3, unofficial].

### Pyramid Rasterization
- **Definition:** Construction of a pyramid of rasterized raw images to assign points passing the depth test to the neural descriptor [S4].
- **Parameters:**
    - `T`: The number of levels in the rasterization pyramid. Typical value: 4 [S4].
    - Spatial size of level $t$ ($S_t$): $2^t \times W \times 2^t \times H$ (Note: text says $2^t W \times 2^t H_t$, likely meaning $2^t W$ width and $2^t H$ height) [S4].

## Background
The concept of multiresolution volume representation has been a cornerstone of volume visualization since the early days of the field [S2, unofficial]. Arie Kaufman's work on "Volume Visualization: Principles and Advances" highlights the 3D "mip-map" approach as a simple method where every level of the hierarchy is formed by averaging several voxels from the previous level [S2, unofficial]. A more sophisticated approach, based on sampling theory, models the object with a sequence of alias-free volume buffers at different resolutions using volume-sampled voxelization [S2, unofficial]. This approach filters out high frequencies exceeding the Nyquist frequency of the corresponding volume buffer by applying an ideal low-pass filter (sinc) with infinite support, approximated in practice by filters with finite support [S2, unofficial]. Compared to level-of-detail hierarchies in surface graphics, multi-resolution volume buffers are easy to generate, spatially correspond neighboring levels, and are free of object space aliasing [S2, unofficial].

## Sources
[S1] ApaarRaina/DiffTomo, https://github.com/ApaarRaina/DiffTomo, fetched 2026-10-27 (unofficial)
[S2] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S3] YaourtB/GPS_plus, https://github.com/YaourtB/GPS_plus, fetched 2026-10-27 (unofficial)
[S4] READ: Large-Scale Neural Scene Rendering for Autonomous Driving, https://doi.org/10.1609/aaai.v37i2.25238, fetched 2026-10-29
