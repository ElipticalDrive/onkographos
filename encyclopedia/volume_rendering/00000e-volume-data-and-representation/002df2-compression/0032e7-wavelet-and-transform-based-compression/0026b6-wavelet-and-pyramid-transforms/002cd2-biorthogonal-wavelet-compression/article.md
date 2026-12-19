# Biorthogonal Wavelet Compression

Also called: Biorthogonal spline wavelet, Daubechies wavelet, Discrete Wavelet Transform (DWT), Multilevel Wavelet Decomposition, Wavelet Coefficient Thresholding, Wavelet Thresholding, 小波变换

## Overview
Biorthogonal Wavelet Compression is a lossy and lossless volume data compression method that partitions volumetric data into blocks and applies a multilevel biorthogonal wavelet transform to each block independently [S2][S3, unofficial]. It achieves variable compression ratios by discarding the least significant wavelet coefficients (thresholding) while preserving reconstruction quality [S1].

## How it works
**Inputs:** A 3D volumetric dataset $V$ of dimensions $N_x \times N_y \times N_z$ [G].
**Outputs:** A compressed bitstream containing quantized wavelet coefficients and metadata [G].

**Data Structures:** The volume is partitioned into non-overlapping blocks of size $B_x \times B_y \times B_z$, processed independently [S2][S3, unofficial]. The wavelet transform decomposes each block into subbands [S3, unofficial]. For a single level of decomposition on a 1D signal of length $L$, the output consists of approximation coefficients $A$ (length $\lceil L/2 \rceil$) and detail coefficients $D$ (length $\lfloor L/2 \rfloor$) [G]. In 3D, a single level produces 8 subbands: one approximation ($LLL$) and seven detail bands ($LLH, LHL, LHH, HLL, HLH, HHL, HHH$) [G].

**Formulas:**
- Thresholding condition: $c_{new} = \begin{cases} 0 & \text{if } |c_{old}| < \tau \\ c_{old} & \text{otherwise} \end{cases}$ where $c$ is a wavelet coefficient and $\tau$ is the threshold [S1].
- Quantization: $q = \lfloor c_{thresholded} / \Delta \rceil$, where $\Delta$ is the quantization step size [G].

**Parameters:**
- **Wavelet Basis:** Biorthogonal 9/7 wavelet (standard in JPEG 2000) or biorthogonal spline wavelets [S2][S3, unofficial].
- **Decomposition Levels:** Configurable parameter for the number of recursive transform applications [G].
- **Threshold:** A scalar value $\tau$ used to zero out coefficients with magnitude $|c| < \tau$ [S1].

**Steps:**
1. **Partitioning:** Divide the input volume $V$ into $M$ non-overlapping blocks $B_i$ [S2][S3, unofficial]. If the volume dimensions are not divisible by the block size, pad the volume with zeros or mirror values at the boundaries [G].
2. **Transformation:** For each block $B_i$, apply a separable 1D biorthogonal wavelet transform along the x, y, and z axes [G]. Recursively apply the transform to the approximation subband ($LLL$) of the current level until the desired depth is reached [G]. This yields a set of wavelet coefficients $C_i$ [S1][S2].
3. **Thresholding (Lossy Mode):** Identify coefficients with magnitude less than $\tau$ and set them to zero [S1].
4. **Quantization:** Quantize the remaining non-zero coefficients using a step size $\Delta$ [S1][G].
5. **Entropy Coding:** Apply a lossless entropy coder (e.g., Huffman coding, Arithmetic coding, or Run-Length Encoding) to the quantized coefficients to produce the final bitstream [S1].
6. **Reconstruction:** To decode, apply inverse entropy coding, inverse quantization, and inverse biorthogonal wavelet transform to reconstruct the block [S1][G].

**Edge Cases and Pitfalls:** Block boundaries can introduce discontinuities if not handled with overlapping transforms or specific boundary conditions [G]. Precision loss occurs during quantization and thresholding, which must be managed to avoid visible artifacts at high compression ratios [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def biorthogonal_wavelet_compress(volume, block_size, levels, threshold):
    Nx, Ny, Nz = len(volume), len(volume[0]), len(volume[0][0])
    Bx, By, Bz = block_size
    pad_x = (Bx - (Nx % Bx)) % Bx
    pad_y = (By - (Ny % By)) % By
    pad_z = (Bz - (Nz % Bz)) % Bz
    padded = [[[0.0 for _ in range(Nz + pad_z)] for _ in range(Ny + pad_y)] for _ in range(Nx + pad_x)]
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                padded[i][j][k] = volume[i][j][k]

    compressed_blocks = []
    for i in range((Nx + pad_x) // Bx):
        for j in range((Ny + pad_y) // By):
            for k in range((Nz + pad_z) // Bz):
                x_start, x_end = i * Bx, (i + 1) * Bx
                y_start, y_end = j * By, (j + 1) * By
                z_start, z_end = k * Bz, (k + 1) * Bz

                block = [[[padded[x][y][z] for z in range(z_start, z_end)]
                          for y in range(y_start, y_end)]
                          for x in range(x_start, x_end)]

                coeffs = apply_wavelet_transform(block, levels)
                if threshold > 0:
                    coeffs = threshold_coefficients(coeffs, threshold)
                quantized = quantize(coeffs)
                compressed_blocks.append(quantized)

    return {'blocks': compressed_blocks, 'block_size': block_size, 'levels': levels, 'threshold': threshold}

def apply_wavelet_transform(data, levels):
    if levels == 0:
        return data
    data_x = apply_1d_wavelet(data, axis=0)
    data_y = apply_1d_wavelet(data_x, axis=1)
    data_z = apply_1d_wavelet(data_y, axis=2)

    approx = extract_approx_subband(data_z)
    next_level = apply_wavelet_transform(approx, levels - 1)
    return combine_subbands(data_z, next_level)

def apply_1d_wavelet(data, axis):
    # Standard separable biorthogonal filter bank: convolve with low-pass/high-pass filters, then downsample by 2 along the axis [G]
    # Returns coefficient array
    pass # [G] Standard implementation applies biorthogonal filters and downsampling

def extract_approx_subband(data):
    # Returns the LLL subband (first half of coefficients along each axis) [G]
    return [[[data[i][j][k] for k in range(len(data[0][0]) // 2)]
             for j in range(len(data[0]) // 2)]
             for i in range(len(data) // 2)]

def combine_subbands(current_level, next_level):
    # Reorganizes coefficients for storage/entropy coding [G]
    return {'detail': current_level, 'approx': next_level}

def threshold_coefficients(coeffs, threshold):
    return [[[0.0 if abs(v) < threshold else v for v in row] for row in slice] for slice in coeffs]

def quantize(coeffs):
    return [[[round(v) for v in row] for row in slice] for slice in coeffs]
```

## Subtopics

### [Wavelet Octree Multiresolution](6188-wavelet-octree-multiresolution.md)
A multiresolution volume rendering method that partitions volumetric data into blocks, applies a 3D wavelet transform, and organizes the resulting coefficients into an octree structure for hardware-accelerated decoding and rendering. It differs from its parent [Biorthogonal Wavelet Compression](5381-biorthogonal-wavelet-compression.md) by explicitly structuring the transformed data into a hierarchical octree to enable multi-resolution access, and from its sibling [JPEG 2000 9x7 Wavelet Kernel](7828-jpeg-2000-9x7-wavelet-kernel.md) by utilizing Haar wavelets and Vector Quantization (VQ) optimized for GPU-based real-time reconstruction rather than standard JPEG 2000 entropy coding.

### [JPEG 2000 9x7 Wavelet Kernel](7828-jpeg-2000-9x7-wavelet-kernel.md)
The JPEG 2000 9x7 Wavelet Kernel is a biorthogonal wavelet transform used for lossy compression of volumetric data. It is a variation of the Cohen–Daubechies–Feauveau (CDF) biorthogonal cubic B-spline construction, selected by the JPEG committee for lossy compression in the JPEG 2000 standard. It offers improved energy compaction performance for lossy compression compared to the 5x3 kernel due to its higher factorization order and near-orthogonality.

## Operating characteristics
**Time Complexity:** The forward and inverse wavelet transforms are linear with respect to the number of voxels per block and decomposition levels [G].
**Memory Complexity:** The compressed size depends on the threshold [G]. In the worst case (no thresholding), the memory is proportional to the number of coefficients, which is equal to the number of input voxels plus metadata overhead [G]. With aggressive thresholding, memory usage is significantly reduced [G].
**Measured Performance:** On a dental enamel dataset, this method achieves compression ratios of ~13%, ~2%, ~0.4%, and ~0.1% while maintaining good reconstruction image quality [S1].
**Strengths:** The method follows a multiresolution behavior, which is advantageous for reconstructing the overall statistical distribution of a dataset at coarser resolutions [S1].
**Limitations:** Block boundaries can introduce discontinuities if not handled with overlapping transforms or specific boundary conditions [G].
**When to use:** Suitable for applications requiring multi-resolution access and good visual quality at moderate compression ratios [S1].
**When not to use:** Not specified in the sources [G].

## Background
Biorthogonal wavelet compression was developed as a robust method for volume data compression, leveraging the properties of biorthogonal filters to achieve good energy compaction and visual quality [S1, S2]. The 9/7 biorthogonal wavelet, also known as the Cohen-Daubechies-Feauveau (CDF) 9/7 wavelet, was selected by the JPEG 2000 committee for lossy compression due to its superior performance compared to orthogonal wavelets [S1]. The approach was notably used in systems by Nguyen et al. and Wetekam et al., who applied biorthogonal 9/7-tap Daubechies wavelets and biorthogonal spline wavelets to block-partitioned volume data [S2][S3, unofficial].

## Sources
[S1] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] 体数据压缩技术综述, https://www.jcad.cn/article/id/9d3ce9cd-c97c-4fab-9291-a72fbe7ba37e, fetched 2026-10-30 (unofficial)
