# 3D Discrete Wavelet Transform

Also called: 3D Wavelet Transformation, ICER-3D, ICER-3D Hyperspectral Image Compression Software

## Overview
The 3D Discrete Wavelet Transform (3D DWT) is a multiresolution decomposition technique that serves as a straightforward extension of the 2D algorithm to 3D data [S1, unofficial]. It solves the problem of efficiently compressing and representing volumetric data by exploiting correlations across all three dimensions [S2, unofficial]. Unlike its siblings, such as [Laplacian Pyramid Volume Rendering](2261-laplacian-pyramid-volume-rendering.md) which uses Gaussian smoothing, or [L2 Norm Wavelet Compression](3542-l2-norm-wavelet-compression.md) which focuses on specific norm optimizations, the standard 3D DWT provides a general-purpose, separable basis for multi-resolution analysis [S1, unofficial]. It serves as the foundational transform for advanced coding schemes like [3-D SPIHT](8260-3-d-spiht.md) and [Optimized 3D Wavelet Transform](16208-optimized-3d-wavelet-transform.md) [S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D volumetric dataset $V$ of dimensions $W \times H \times D$ (width, height, depth), typically consisting of integer or floating-point values representing voxel intensities or hyperspectral data [S2, unofficial].
*   **Output:** A set of wavelet coefficients organized in subbands (approximation and detail) and a compressed bitstream [S2, unofficial].

**Data Structures**
The coefficients are stored in a hierarchical structure [G]. For a decomposition of depth $J$, the data is partitioned into subbands [G]. The approximation subband $A_{j}$ at level $j$ contains low-frequency information, while detail subbands contain high-frequency information [G]. The structure is recursive: $A_{j}$ is further decomposed into $A_{j+1}$ and detail subbands at level $j+1$ [G].

**Numbered Steps**
1.  **3D Wavelet Decomposition:** Apply the 3D DWT to the input volume $V$ as a separable three-pass transform [S1, unofficial]. First apply 1D filters along the $x$-axis, then the $y$-axis, and finally the $z$-axis [G]. Repeat recursively on the approximation subband until the dimension becomes small enough, for example $16 \times 16 \times 16$ [S1, unofficial].
2.  **Mean Subtraction:** Subtract the mean value from the spatial planes of the spatially low-pass subbands prior to encoding [S2, unofficial].
3.  **Sign-Magnitude Conversion:** Convert the resulting wavelet coefficients into sign-magnitude form [S2, unofficial].
4.  **Context Modeling and Entropy Coding:** Classify each bit of the coefficient data into one of 19 contexts based on previously encoded bits [S2, unofficial]. Assign DWT coefficients to one of four categories (0-3) to prepare for context assignment [S2, unofficial]. Estimate the probability that the current bit is a zero based *only* on previously encoded information using a one-dimensional spectral-context model that relies on two neighbors in the spectral direction but no neighbors in the same spatial plane [S2, unofficial]. Send the bit and its probability-of-zero estimate to the entropy encoder [S2, unofficial].
5.  **Progressive Ordering:** Order the compressed information progressively so that successive reconstructions have successively higher overall fidelity as more data is received [S2, unofficial].
6.  **Error Containment (Optional):** Partition the spatial-frequency domain into rectangular error-containment regions that extend through all wavelength bands [S2, unofficial]. Compress data in each partition independently to limit the effects of data loss during transmission [S2, unofficial].

**Formulas**
The separable 3D DWT computes coefficients $C(u,v,w)$ via convolution along each axis [G]:
$$ C(u,v,w) = \sum_{x}\sum_{y}\sum_{z} V(x,y,z) \cdot h_x(u-x) \cdot h_y(v-y) \cdot h_z(w-z) $$
where $V(x,y,z)$ is the input volume, $h_x, h_y, h_z$ are the 1D low-pass or high-pass filters applied along each axis, and $u,v,w$ are the transformed coordinates [G]. The final coefficients are stored in subbands based on the filter types (low/low/low for approximation, etc.) [G].

**Parameters**
*   **Decomposition Levels:** Determined by the data size. A common stopping criterion is when the dimension becomes small enough, e.g., $16 \times 16 \times 16$ [S1, unofficial].
*   **Contexts:** 19 distinct contexts are used for probability estimation [S2, unofficial].
*   **Categories:** 4 categories (0-3) for coefficient classification [S2, unofficial].
*   **Filter Types:** Not specified in the primary sources for the generic 3D DWT, but typically biorthogonal or Daubechies filters are used in practice [G].

**Edge Cases and Pitfalls**
*   **Boundary Effects:** The sources do not specify boundary handling (e.g., periodic, symmetric, zero-padding). Implementers must choose a strategy consistent with the chosen filter bank [G].
*   **Precision:** Standard floating-point DWT may suffer from precision loss. For lossless requirements, consider the [3D Integer Wavelet Transform](6956-3d-integer-wavelet-transform.md) [S1, unofficial].
*   **Spectral Ringing:** In hyperspectral data, spectral ringing artifacts can occur [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dwt_3d_compress(volume, levels):
    coeffs = volume
    # 1. 3D Wavelet Decomposition (separable three-pass)
    for level in range(levels):
        # Apply 1D DWT along x, y, and z axes sequentially
        coeffs = apply_1d_dwt_separable(coeffs) # [G]
        # Downsample approximation subband for next recursion level
        coeffs = coeffs[::2, ::2, ::2]
    # 2. Mean Subtraction from spatial planes of spatially low-pass subbands
    coeffs = coeffs - np.mean(coeffs, axis=(0, 1), keepdims=True)
    # 3. Sign-Magnitude Conversion
    sign_vals = np.sign(coeffs)
    magnitude_vals = np.abs(coeffs)
    # 4. Context Modeling and Entropy Coding
    bitstream = []
    categories = 4
    contexts = 19
    for mag in magnitude_vals.flatten():
        cat = assign_coeff_category(mag, categories) # [G]
        ctx = classify_bit_context(sign_vals, contexts) # [G]
        # Estimate probability of zero based only on previously encoded information
        prob_zero = estimate_prob_zero(ctx) # [G]
        bit = encode_bit(mag, prob_zero) # [G]
        bitstream.append(bit)
    # 5. Progressive Ordering
    bitstream = order_progressively(bitstream) # [G]
    # 6. Error Containment (Optional)
    partitions = partition_spatial_frequency(coeffs, bands=volume.shape[2]) # [G]
    compressed_partitions = [compress_partition(p) for p in partitions] # [G]
    return compressed_partitions
```

## Subtopics

### [Depth-plane Reduction](6446-depth-plane-reduction.md)
A data rearrangement technique that shifts voxels forward to fill empty depth planes, reducing the total number of depth planes required for the 3D wavelet transform. It compacts data along the depth axis to concentrate energy in the baseband.

### [3D Integer Wavelet Transform](6956-3d-integer-wavelet-transform.md)
A lossless variant that maps integer input data to integer coefficients, ensuring perfect reconstruction with finite precision arithmetic by embedding rounding operations into the filter decomposition.

### [3-D Medical Image Compression with VOI Coding](7407-3-d-medical-image-compression-with-voi-coding.md)
Compresses 3-D medical images by partitioning wavelet coefficients into independent code-cubes and using a modified EBCOT algorithm. It enables efficient Volume of Interest (VOI) retrieval by allowing the server to transmit only relevant code-cubes.

### [Directional Adaptive Discrete Wavelet Transform](7554-directional-adaptive-discrete-wavelet-transform.md)
Selects the optimal wavelet decomposition direction for each data block by searching predefined direction vectors to maximize energy compaction, adapting to local geometries unlike the fixed-axis standard 3D DWT.

### [3-D SPIHT](8260-3-d-spiht.md)
An embedded entropy coder for 3-D volumetric data that treats wavelet coefficients as 3-D spatio-temporal orientation trees. It exploits inter-dependence between coefficients in all three dimensions, achieving approximately 35% better compression than 2-D techniques.

### [Optimized 3D Wavelet Transform](16208-optimized-3d-wavelet-transform.md)
Reduces computational cost by exploiting transform separability. It applies the 1D transform to only one-fourth of the lines in the third dimension, reducing processed data elements from $3s^3$ to $1.75s^3$ (a 41.7% reduction).

## Operating characteristics
*   **Time Complexity:** The standard 3D DWT applies 1D transforms along all three dimensions [G].
*   **Memory Complexity:** Requires storage for the original data and the wavelet coefficients [G]. The hierarchical structure allows for multi-resolution access, but full decomposition requires $O(N)$ memory where $N$ is the number of voxels [G].
*   **Performance:** ICER-3D achieves better compression ratios than previous means of onboard data compression for hyperspectral images [S2, unofficial]. It outperforms 2-D SPIHT by 7.65 dB at 0.1 b/p and 6.21 dB at 0.5 b/p [S2, unofficial].
*   **Strengths:** Exploits correlations in all three dimensions; supports progressive transmission; allows for error containment; supports both lossless and lossy modes [S2, unofficial].
*   **Limitations:** Potential for spectral ringing artifacts in hyperspectral data [S2, unofficial].

## Background
The 3D Discrete Wavelet Transform is a straightforward extension of the 2D algorithm to 3D data [S1, unofficial]. It has been used in engineering, computer science, and mechanics for multiresolution decomposition [S1, unofficial]. The ICER-3D algorithm, a specific implementation of 3D DWT for hyperspectral image compression, was developed by NASA and is described in technical reports from 2010 [S2, unofficial]. It is derived from the ICER image compression algorithm [S2, unofficial].

## Sources
[S1] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S2] NASA Technical Reports Server (NTRS) 20100005261: ICER-3D Hyperspectral Image Compression Software, https://archive.org/details/NASA_NTRS_Archive_20100005261, fetched 2026-10-26 (unofficial)
