# Compression and Quantization


## Overview
Compression and Quantization methods reduce the memory footprint and transmission bitrate of 3D Gaussian Splatting (3DGS) models by exploiting redundancies in geometric and appearance attributes [G]. These methods solve the problem of excessive storage requirements caused by storing high-precision floating-point values for millions of primitives [G]. They set themselves apart from sibling methods like [DeSplat](12925-desplat.md) and [360 Gaussian Splatting](12929-360-gaussian-splatting.md) by focusing on post-training or joint optimization data reduction techniques (quantization, transform coding, entropy coding) rather than architectural changes to the rendering pipeline or primitive definition [G].

## Shared principles
The family shares the goal of reducing the storage size of the Gaussian parameter set $\{ \mathbf{p}_i, \mathbf{s}_i, \mathbf{q}_i, \alpha_i, \mathbf{c}_i \}$ for $i=1 \dots N$ [G]. Common mechanisms include:
1. **Attribute Quantization:** Replacing 32-bit floats with lower-precision representations (e.g., 16-bit half-floats, 8-bit integers, or codebook indices) [G].
2. **Redundancy Exploitation:** Identifying attributes with low sensitivity to precision loss (e.g., opacity, scale, SH coefficients) while preserving high-precision for attributes critical to geometry (e.g., position) [G].
3. **Transform Coding:** Applying decorrelation transforms (e.g., RAHT, DCT) to spatially coherent groups of Gaussians to increase sparsity before entropy coding [G].
4. **Entropy Coding:** Using arithmetic or Huffman coding (e.g., deflate) on the quantized or transformed coefficients [G].
5. **Band/Component Culling:** Removing less significant components, such as high-order Spherical Harmonics (SH) bands or low-opacity Gaussians, based on visual impact analysis [G].

## Subtopics

### [ParetoGS Continuous-Budget Decoding](18388-paretogs-continuous-budget-decoding.md)
A runtime procedure for continuous-quality scaling by interpolating between nested anchors using a compressed residual atlas. Choose when variable-bitrate streaming with smooth quality transitions is required.

### [Adaptive Spherical Harmonics Band Adjustment](23286-adaptive-spherical-harmonics-band-adjustment.md)
Post-training culling of SH bands per primitive based on view-dependent variance. Choose when scenes are dominated by diffuse materials and memory is constrained.

### [Codebook Quantization](23296-codebook-quantization.md)
Replaces attributes with 1-byte indices from learned K-means codebooks. Choose for maximum compression ratios where slight quality loss is acceptable.

### [Improved RAHT-based Compression of 3D Gaussian Splats](23642-improved-raht-based-compression-of-3d-gaussian-splats.md)
Uses Region-Adaptive Hierarchical Transform (RAHT) and channel-wise bit allocation on pre-trained models. Choose for high-fidelity compression without training pipeline modifications.

### [CRP-GS Framework](24342-crp-gs-framework.md)
Jointly optimizes rate and distortion using semantic feature correspondence and hierarchical entropy coding. Choose when semantic consistency and joint optimization are prioritized over post-processing simplicity.

### Gaussian Grid Layout
Converts unordered Gaussians into a 2D square grid to enable image-based compression (e.g., JPEG XL) [S1]. Choose when leveraging standard image codecs is preferred over custom bitstream formats [G].
**Definition:** The process of converting a list of millions of 3D Gaussians into a 2D square grid structure to enable image-based compression [S1].
**Step:** 1. Determine the largest square grid size ($N \times N$) that can be completely filled with the current number of Gaussians [S1]. 2. Discard Gaussians with the lowest opacity values that do not fit into the grid [S1].
**Pitfall:** Removing Gaussians with low opacity has minimal impact on visual quality (PSNR), whereas removing Gaussians with small scaling affects quality considerably more [S1].
**Number:** On the Truck dataset, removing up to 30% of Gaussians (ordered by lowest opacity) does not meaningfully alter the scene's PSNR [S1].
**Comparison:** Unlike standard 3DGS which stores Gaussians in an unordered list or .ply file, this method organizes them into a 2D grid to leverage spatial coherence for compression [S1].

## Background
The original 3D Gaussian Splatting paper produces models that are large due to the storage of millions of 59-float vectors [G]. Subsequent research focused on reducing this size [G]. Morgenstern et al. [S1] introduced the Gaussian Grid Layout, demonstrating that reordering Gaussians into a 2D grid allows for significant compression using standard image codecs. Other works like Codebook Quantization and RAHT-based methods explored vector quantization and transform coding respectively [G]. ParetoGS and CRP-GS introduced more sophisticated approaches involving continuous budget decoding and semantic correspondence [G].

## Sources
[S1] Compact 3D Scene Representation via Self-Organizing Gaussian Grids, https://doi.org/10.1007/978-3-031-73013-9_2, fetched 2026-10-26
