# Scalar Quantization

Also called: Per-block scalar quantization, Scalar Quantization Impact

## Overview
Scalar quantization (per-block) is a random-access decompression technique that reconstructs voxel values on-the-fly by computing a minimum and maximum value per block, along with a local index [S2, S3]. It solves the problem of storing large volumetric datasets in limited GPU memory by approximating voxel values within a block using linear interpolation between these extremes [S2, S3]. Unlike general-purpose codecs, this method operates on small, independent blocks, enabling parallel reconstruction on the GPU [S2, S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A compressed block containing the block minimum value ($min$), block maximum value ($max$), and a local index ($index$) for each voxel in the block. The index is stored using $ibits$ bits [S2, S3].
*   **Output:** The decompressed voxel value $v_{ijk}$ for each voxel $(i,j,k)$ in the block [S2, S3].

**Data Structures:**
The compressed block stores three components:
1.  $min$: The minimum value in the block [S2, S3].
2.  $max$: The maximum value in the block [S2, S3].
3.  $index$: A bitstream of length $ibits$ per voxel, representing the local position between $min$ and $max$ [S2, S3].
Not given in the sources: exact bit-packing layout, endianness, or storage precision for $min$ and $max$ [G].

**Steps:**
1.  **Compute Block Extremes:** For each block, determine the minimum value ($min$) and the maximum value ($max$) of the original data contained within that block [S2, S3].
2.  **Compute Local Index:** For each voxel in the block, compute a local index ($index$) that represents its position relative to the block's range [S2, S3].
3.  **Reconstruct Value:** Calculate the decompressed value $v_{ijk}$ using the linear interpolation formula:
    $$ v_{ijk} = min + (max - min) \times \frac{index}{2^{ibits-1}} $$
    where $ibits$ is the number of bits used to represent the index values [S2, S3].

**Parameters:**
*   $ibits$: The number of bits used to represent the index [S2, S3]. Typical values are not explicitly fixed in the general definition but are chosen to balance compression ratio and reconstruction error [G].
*   $min, max$: The dynamic range of the current block [S2, S3].

**Edge Cases and Pitfalls:**
*   **Precision Loss:** The reconstruction error roughly doubles for each reduction by one bit in the scalar quantizer because the precision of the quantized interpolation weight is halved [S1].
*   **Block Uniformity:** If $min = max$, the term $(max - min)$ becomes zero, resulting in $v_{ijk} = min$ for all voxels, which correctly handles uniform blocks [S2, S3].
*   **Index Range:** The index is derived from $ibits$ bits, implying a range of $[0, 2^{ibits}-1]$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decompress_scalar_quantization_block(min_val, max_val, ibits, indices):
    """
    Decompresses a block of voxel values using per-block scalar quantization.
    
    Args:
        min_val (float): The minimum value in the block.
        max_val (float): The maximum value in the block.
        ibits (int): The number of bits used to represent each index.
        indices (list of int): A list of integer indices for each voxel in the block.
        
    Returns:
        list of float: The decompressed voxel values.
    """
    # Calculate the denominator for linear interpolation as specified in the source formula
    denominator = 2 ** (ibits - 1)
    
    decompressed_values = []
    for index in indices:
        # Linear interpolation between min and max using the exact source formula
        value = min_val + (max_val - min_val) * (index / denominator)
        decompressed_values.append(value)
        
    return decompressed_values
```

## Subtopics

### [Fixed-rate Block-coding (VTC/S3TC)](5727-fixed-rate-block-coding-vtc-s3tc.md)
Fixed-rate block-coding, specifically Volume Texture Compression (VTC), is a hardware-accelerated compression method that extends the 2D S3TC algorithm to 3D volumes by retiling in the Z direction. It solves the problem of storing large volumetric datasets in limited GPU memory by approximating voxel values through linear interpolation from a small set of representative values, enabling real-time rendering without decompressing the entire volume into system memory. Unlike general-purpose codecs, VTC is a fixed-rate format with specific block sizes (4x4x1, 4x4x2, or 4x4x4) and is distinct from its sibling(52-s3tc.md) by its native support for 3D textures.

### [Uniform Quantization](5855-uniform-quantization.md)
Uniform quantization is a lossy compression method that maps a continuous or high-precision range of raw data values to a limited set of discrete levels using equal spacing, typically achieving a 4:1 compression ratio by representing 32-bit data with 8 bits. It sets itself apart from [Non-uniform Quantization](5858-non-uniform-quantization.md) by distributing quantization error uniformly across the data domain rather than allocating more levels to regions of perceptual or functional importance, and from [Fixed-rate Block-coding (VTC/S3TC)](5727-fixed-rate-block-coding-vtc-s3tc.md) by operating on individual scalar attributes independently rather than grouping multiple attributes into shared codebooks.

### [Quantization Functions](13871-quantization-functions.md)
Quantization functions map continuous floating-point values to discrete integer representations to enable storage or transmission via standard codecs. This method defines the mathematical mapping and spatial channel packing strategies required to convert multichannel feature planes into fixed-precision integer canvases compatible with image and video compression standards. It differs from [Scalar Quantization](5726-scalar-quantization.md) by focusing on global or channel-wise normalization for codec compatibility rather than per-block random-access reconstruction, and from [Uniform Quantization](5855-uniform-quantization.md) by explicitly coupling numerical range mapping with packing strategies to minimize cross-channel mixing artifacts during encoding.

## Operating characteristics
*   **Time Complexity:** Decompression is parallelizable on the GPU [S2, S3]. Encoding time decreases faster than the number of nodes because similar choices are made in the early stages of the greedy algorithm, reducing the search space by roughly the same absolute amount regardless of bitrate [S1].
*   **Memory Complexity:** The output size remains relatively constant across bitrates because the bulk of the output size is allotted to voxel data at the finest level [S1].
*   **Performance:** Reconstruction error roughly doubles for each reduction by one bit in the scalar quantizer [S1]. Lower bitrates lead to fewer nodes in the data structure (e.g., Mixture Graph), which can speed up encoding and reconstruction times due to reduced search space [S1].
*   **Strengths:** Random-access decompression, parallelizable on GPU, simple implementation [S2, S3].
*   **Limitations:** Reconstruction error increases significantly with lower bitrates [S1].
*   **When to use:** When random access to voxel data is required and hardware acceleration is available [G]. Suitable for real-time volume rendering where full decompression is too expensive [G].
*   **When not to use:** When high fidelity is required across the entire volume and block artifacts are unacceptable [G]. Not suitable for data with large dynamic ranges within a single block if $ibits$ is small [G].

## Background
Random-access decompression methods using per-block scalar quantization were introduced for GPU-based direct volume rendering [S2, S3]. The approach builds on earlier work in thresholding and quantization models [S2, S3]. Its impact on performance, including the trade-off between bitrate and reconstruction error, has been studied in the context of Mixture Graphs for compressing segmentation histograms [S1].

## Sources
[S1] The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms, https://doi.org/10.1109/tvcg.2020.3030451, fetched 2026-10-26
[S2] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
