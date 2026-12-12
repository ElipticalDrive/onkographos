# Attribute Quantization

Also called: CIELAB color quantization, Perceptual quantization

## Overview
Attribute Quantization is a lossy compression technique that reduces the precision of voxel attributes, specifically colors and normals, to lower memory footprint while maintaining perceptual quality [S1]. It solves the problem of excessive memory usage in attribute arrays by leveraging human perception limits to merge similar values, thereby improving the efficiency of subsequent palette-based or entropy coding stages [S1]. Unlike [Scalar Quantization](5726-scalar-quantization.md) which treats values independently, or [Vector Quantization](907-vector-quantization.md) which maps blocks to codebooks, Attribute Quantization specializes in perceptual spaces (CIELAB) and geometric representations (Octahedron Normal Vectors) to maximize visual fidelity per bit [S1].

## How it works
**Inputs and Outputs:** The method takes continuous attribute values (RGB colors or 3D normal vectors) associated with volume nodes as input, and outputs discrete quantized attribute values alongside a mapping (palette or index) that enables reconstruction [S1].

**Data Structures:** The implementation requires a color palette containing $N$ representative colors in CIELAB space [S1]. It also requires a normal lookup table containing Octahedron Normal Vectors (ONVs) or a mathematical mapping function [S1]. The attribute array stores indices pointing to the palette or ONV table instead of raw values [S1].

**Steps:**
1. Convert all input RGB colors to CIELAB space [S1].
2. Perform data-driven clustering on the CIELAB values to identify representative centroids [S1].
3. Replace each original color with the index of its nearest centroid in the palette [S1].
4. For each normal vector $\mathbf{n} = (n_x, n_y, n_z)$, map it to an Octahedron Normal Vector (ONV) representation [S1].
5. Select the bit depth for normals (e.g., 10-bit, 12-bit, 16-bit) [S1].
6. Store the index of the closest ONV in the lookup table [S1].
7. During reconstruction, retrieve the color from the palette using the stored index [S1].
8. Retrieve the normal from the ONV table using the stored index [S1].

**Formulas:**
Standard RGB to CIELAB conversion is assumed [S1]. To assess quality, the Euclidean distance in CIELAB space is often used, approximated by the CIE94 standard [S1]. The parameters for CIE94 are $k_L = 1$, $K_1 = 0.045$, $K_2 = 0.015$, with D65 illuminant as reference white [S1]. The magnitude of color difference is calculated as:
$$ \Delta E = \sqrt{dR^2 + dG^2 + dB^2} $$
where $dR, dG, dB$ are differences in the perceptual space [S1].

**Parameters:**
The color bit depth is typically 12-bit (4096 colors) [S1]. The normal bit depth is 10-bit for diffuse shading (minor banding) or 16-bit for specular reflections [S1].

**Pitfalls:**
Color quantization requires a preprocessing pass to analyze the color distribution and build the palette [S1]. Using too few bits for normals (e.g., 10-bit) can cause visible banding on smoothly varying surfaces, though this is often masked by diffuse shading [S1].

## Subtopics

### [Quantization with Noise Injection](2090-quantization-with-noise-injection.md)
Simulates lossy quantization during neural volume training to ensure robustness to compression artifacts. It solves the non-differentiable rounding problem by substituting discrete operations with random uniform noise, unlike [Thresholding and Quantization](5722-thresholding-and-quantization.md) or [Colorspace Transformations for Compression](16470-colorspace-transformations-for-compression.md). Choose this method when training differentiable neural volume representations.

### [Thresholding and Quantization](5722-thresholding-and-quantization.md)
Reduces data size by neglecting or approximating coefficients below a user-defined error bound. It sets itself apart by directly controlling memory footprint in hierarchical representations. Choose this method when strict error bounds are required for transform-based volumes.

### [Colorspace Transformations for Compression](16470-colorspace-transformations-for-compression.md)
Transforms RGB to decorrelated spaces to prioritize significant coefficients. It sets itself apart by explicitly leveraging perceptual or statistical channel importance to prioritize wavelet coefficients during compression. Choose this method when color channel correlation needs to be exploited before quantization.

## Operating characteristics
Attribute arrays often exceed the geometry (DAG) size [S1]. Quantization combined with palette compression can reduce the attribute memory footprint to a similar order of magnitude as the geometry [S1]. In tested scenes (e.g., Citadel, City, San Miguel, Arena), attribute compression rates ranged from 4.2% to 69% depending on the scene complexity and attribute variety [S1]. Twelve-bit colors and 12-bit ONVs yield high perceptual quality, while 10-bit normals are acceptable for diffuse shading but may show banding; 16-bit is preferred for specular effects [S1]. Combining multiple attributes (colors, normals, reflectance) does not result in a linear increase in memory due to shared compression structures [S1].

## Background
Attribute Quantization was proposed in the context of geometry and attribute compression for voxel scenes [S1]. It addresses the limitation of lossless palette compression, which conservatively represents even very similar attributes individually [S1]. By specializing quantization for colors (CIELAB) and normals (ONVs), the method leverages the fact that human perception is not as flawless as computer precision, allowing significant reduction in distinct values without noticeable visual loss [S1].

## Sources
[S1] Geometry and Attribute Compression for Voxel Scenes, https://timothykol.com/pub/compression.pdf, fetched 2026-10-27
