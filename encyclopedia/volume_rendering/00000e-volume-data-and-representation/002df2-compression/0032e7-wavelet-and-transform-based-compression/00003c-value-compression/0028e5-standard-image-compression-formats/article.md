# Standard Image Compression Formats


## Overview
Standard Image Compression Formats refer to a family of lossy and lossless codecs designed to compress 2D image data (and by extension, volumetric texture atlases) into fixed-size blocks, enabling efficient random access and hardware-accelerated decompression [G]. This family solves the problem of high memory bandwidth and storage requirements for large texture datasets by reducing data size while maintaining acceptable visual fidelity [G]. It sets itself apart from sibling methods like [Predictive and Differential Coding](4393-predictive-and-differential-coding.md) by using fixed-rate block compression rather than variable-rate predictive coding, and from [Wavelet and Transform-based Compression](3856-wavelet-and-pyramid-transforms.md) by operating on spatial blocks with endpoint/weight interpolation rather than global frequency transforms [G].

## Shared principles
This family shares the transform, quantization, and reconstruction mechanisms detailed in [Value compression](6-value-compression.md).

## Subtopics

### [Variable-Block Color Compression](1878-variable-block-color-compression.md)
Variable-Block Color Compression is a lossy compression method for sparse 3D color data that partitions a sequence of voxels into variable-length blocks, encoding each block with two base colors and a single interpolation weight. It solves the problem of high memory overhead in sparse voxel representations by reducing the number of headers required through adaptive block merging, while maintaining a fixed-rate header structure for efficient decoding. It sets itself apart from its sibling [ASTC](5729-astc.md) by using variable-length spatial blocks rather than fixed-size texture blocks, and from its parent [Standard Image Compression Formats](4394-standard-image-compression-formats.md) by targeting sparse 3D data with adaptive block sizes. See [Variable-Block Color Compression](1878-variable-block-color-compression.md) for implementation details.

### [ASTC](5729-astc.md)
ASTC is a flexible, hardware-supported, fixed-rate lossy compression method that compresses arbitrary sequences of values (typically color channels) into fixed-size blocks, enabling random access and bounded decompression cost. It differs from its siblings by allowing the compressor to trade off bits between color endpoints, partitions, and weights on a per-block basis to maximize quality, and by supporting native 3D volumetric blocks in addition to 2D. It builds on [Standard Image Compression Formats](4394-standard-image-compression-formats.md) by generalizing the endpoint/weight model to support fractional bits per value and multiple channel correlations. See [ASTC](5729-astc.md) for implementation details.

### Block-Dictionary Compression
- **Definition**: Optional compression for distribution where the BC7 stream is compressed with a block dictionary [S1, unofficial].
- **Steps**: Cut atlas into $4 \times 4$ texel blocks [S1, unofficial]. K-means clustering builds a codebook of $K = 65,536$ block centroids [S1, unofficial]. Each centroid is encoded as one 16-byte BC7 block [S1, unofficial]. Every atlas block stores a 16-bit codebook index [S1, unofficial]. Load time: Indices are gathered back into a dense BC7 stream, so the renderer is unchanged and keeps a single hardware bilinear fetch per fragment [S1, unofficial].
- **Numbers**: Codebook size: 1 MB. Index size: 2 bytes per block. Reduction: 7.0× of the atlas payload (173 MB to 24.7 MB on average for Mip-NeRF 360). Complete web bundle size: 38.4 MB (dictionary atlas with 8-bit surfels (FP16 positions) and cameras) [S1, unofficial].
- **Comparison**: The dictionary reduces download size, while GPU memory and frame time are those of the raw BC7 atlas [S1, unofficial].

### BC7 Quantization with Empirical Range
- **Definition**: Compression of the baked atlas using BC7 block compression. The residual range is estimated empirically to avoid clipping heavy tails, and the scale is snapped to align zero residual with an integer quantization level [S1, unofficial].
- **Steps**: Estimate residual range as empirical [min, max] with a 2% margin over ~1.3 million samples (64 random UV positions on 20,000 surfels) [S1, unofficial]. Quantize uniformly with a single global (offset, scale) pair [S1, unofficial]. Snap scale so residual zero coincides with an integer quantization level [S1, unofficial]. Pad data to RGBA to match BC7 $4 \times 4$ block layout (16 bytes per block, 1 byte per texel) [S1, unofficial].
- **Pitfalls**: Using range estimates of the form $\mu \pm k\sigma$ clips heavy tails, dimming bright peaks uniformly. Using the full empirical range avoids this [S1, unofficial]. If the scale is not snapped to align zero residual with an integer level, halfstep rounding bias propagates through the outer ReLU of Eq. 2, systematically dimming pixels near the activation threshold [S1, unofficial].
- **Numbers**: BC7 RGBA storage uses 1 byte/texel (~173 MB mean atlas size) with ±0.01 dB PSNR change compared to neural FP16 RGB (6 bytes/texel, ~1039 MB) [S1, unofficial].

### Complex Hologram Compression & Evaluation Pipeline
- **Steps**: Split the complex matrix into two distinct real-valued matrices: Real (Re) and Imaginary (Im) [S2]. Quantize the Re and Im matrices to 16 bits per sample (bps) [S2]. Encode the quantized Re and Im components separately using a standard image/video codec [S2]. Merge the decoded Re and Im components back into a single complex matrix [S2]. Reconstruct the wavefield from both the decoded complex matrix and the original raw complex matrix [S2]. Evaluate quality in the hologram domain by comparing pre- and post-compression Re/Im components using PSNR and SSIM [S2]. Evaluate quality in the reconstructed domain by comparing the reconstructed images from decoded and raw data using PSNR and SSIM [S2].
- **Parameters**: 16 bps: fixed quantization depth for real and imaginary components to match standard codec integer input requirements [S2].
- **Layout**: Input: Complex raw data, a 2D matrix of complex values in algebraic form (real and imaginary parts) [S2].
- **Comparison**: Algebraic form is preferred over polar form for compression because prior state-of-the-art work demonstrates better compression performance [S2].

### Adaptive Image Compression Strategy
- **Definition**: A strategy to select compression quality (A) and format (JPEG/JPG vs PNG) based on iteration stage and network conditions to balance visual feedback and bandwidth [S3].
- **Steps**: After interaction stops, as quality improves, switch to PNG or higher A JPEG [S3].

## Background
Standard image compression formats have evolved from early block-based codecs like JPEG and PNG to specialized hardware-accelerated formats like BC7 (S3TC/DXTn) and ASTC [G]. These formats are widely used in computer graphics for texture mapping, including the compression of volumetric texture atlases in neural rendering and splatting techniques [S1, unofficial]. The use of block compression allows for efficient storage and retrieval of large datasets, which is critical for real-time rendering applications [G]. The specific variants discussed here, such as BC7 with empirical range quantization and block-dictionary compression, represent recent adaptations for neural radiance fields and 3D Gaussian splatting, where memory bandwidth and storage efficiency are paramount [S1, unofficial].

## Sources
[S1] Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting, https://doi.org/10.48550/arXiv.2607.13808, fetched 2026-10-29 (unofficial)
[S2] Recent Advances in the Processing and Rendering Algorithms for Computer-Generated Holography, https://doi.org/10.3390/electronics8050556, fetched 2026-10-26
[S3] Optimized interactive remote realistic volume rendering using renderer server and Web server coupling algorithm, https://doi.org/10.11834/jig.20170313, fetched 2026-10-26
