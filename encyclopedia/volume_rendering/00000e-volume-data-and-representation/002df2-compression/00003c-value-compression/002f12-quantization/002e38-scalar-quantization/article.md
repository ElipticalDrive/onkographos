# Scalar Quantization
Also called: Per-block scalar quantization, Scalar Quantization Impact

## Overview
Scalar quantization (per-block) is a random-access decompression method used in compressed volume rendering to reconstruct voxel values on-the-fly without full decompression into system memory [S2, S3]. It solves the problem of storing large volumetric datasets in limited GPU memory by mapping a block of data to a local range defined by its minimum and maximum values, allowing parallel reconstruction of individual voxels [S2, S3].

## How it works
**Inputs:** A block of compressed scalar data containing the block minimum ($min$), block maximum ($max$), and a sequence of local indices for each voxel in the block [S3].
**Outputs:** The decompressed floating-point value $v_{ijk}$ for each voxel $(i,j,k)$ in the block [S3].

**Data Structures:**
The compressed block stores the following fields [S2, S3]:
1. `min`: The minimum scalar value in the block.
2. `max`: The maximum scalar value in the block.
3. `indices`: An array of integers, where each integer represents the local index for a voxel. The number of bits per index is `ibits` [S3].

**Steps:**
1. Retrieve the `min` and `max` values for the target block [S3].
2. For each voxel in the block, retrieve its local `index` from the compressed data [S3].
3. Compute the decompressed value using the linear interpolation formula:
   $$ v_{ijk} = min + (max - min) \times \frac{index}{2^{ibits-1}} $$
   where:
   * $v_{ijk}$ is the decompressed value [S3].
   * $min$ is the block minimum [S3].
   * $max$ is the block maximum [S3].
   * $index$ is the local index for the voxel [S3].
   * $ibits$ is the number of bits used to represent the index values [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decompress_voxel_block(block_min, block_max, indices, ibits):
    """
    Decompresses a block of scalar values using per-block scalar quantization.
    
    Args:
        block_min (float): The minimum value in the block.
        block_max (float): The maximum value in the block.
        indices (list[int]): List of local indices for each voxel in the block.
        ibits (int): Number of bits used to represent each index.
        
    Returns:
        list[float]: List of decompressed voxel values.
    """
    # Calculate the scaling factor based on the bit depth
    # The denominator is 2^(ibits - 1) as per the source formula [S2, S3]
    denominator = 2 ** (ibits - 1)
    
    decompressed_values = []
    for index in indices:
        # Linear interpolation between min and max
        value = block_min + (block_max - block_min) * (index / denominator)
        decompressed_values.append(value)
        
    return decompressed_values
```

**Edge Cases and Pitfalls:**
*   **Precision:** The reconstruction error roughly doubles for each reduction by one bit in the scalar quantizer [S1]. This is because each bit reduction halves the precision of the quantized interpolation weight [S1].
*   **Index Range:** The index must be within the valid range $[0, 2^{ibits-1}]$ to ensure the decompressed value falls within $[min, max]$ [S3].

## Subtopics

### [Fixed-rate Block-coding (VTC/S3TC)](5727-fixed-rate-block-coding-vtc-s3tc.md)
Fixed-rate block-coding, specifically Volume Texture Compression (VTC), is a hardware-accelerated compression method that extends the 2D S3TC algorithm to 3D volumes by retiling in the Z direction. It solves the problem of storing large volumetric datasets in limited GPU memory by approximating voxel values through linear interpolation from a small set of representative values, enabling real-time rendering without decompressing the entire volume into system memory. Unlike general-purpose codecs, VTC is a fixed-rate format with specific block sizes (4x4x1, 4x4x2, or 4x4x4) and is distinct from its sibling S3TC by its native support for 3D textures.

### [Uniform Quantization](5855-uniform-quantization.md)
Uniform quantization is a lossy compression method that maps a continuous or high-precision range of raw data values to a limited set of discrete levels using equal spacing, typically achieving a 4:1 compression ratio by representing 32-bit data with 8 bits. It sets itself apart from [Non-uniform Quantization](5858-non-uniform-quantization.md) by distributing quantization error uniformly across the data domain rather than allocating more levels to regions of perceptual or functional importance, and from [Fixed-rate Block-coding (VTC/S3TC)](5727-fixed-rate-block-coding-vtc-s3tc.md) by operating on individual scalar attributes independently rather than grouping multiple attributes into shared codebooks.

### [Quantization Functions](13871-quantization-functions.md)
Quantization functions map continuous floating-point values to discrete integer representations to enable storage or transmission via standard codecs.

## Operating characteristics
*   **Decompression Performance:** Decompression requires only a few arithmetic operations per voxel, enabling parallel processing on GPUs [S2, S3].
*   **Encoding Performance:** Encoding time decreases faster than the number of nodes because similar choices are made in early stages of the greedy algorithm, reducing search space by roughly the same absolute amount early on [S1].
*   **Memory Complexity:** The output size stays more or less constant because the bulk of output size is allotted to voxel data at the finest level [S1]. The lookup tables for the quantization parameters (min, max, indices) fit into main memory, with the largest lookup table (e.g., Neocortex) being around 251MB [S1].
*   **Bitrate Impact:** Lower bitrates in the scalar quantization stage lead to higher ambiguities between nodes, resulting in substantially fewer nodes and faster encoding and reconstruction times [S1]. However, the cost is higher reconstruction error [S1].
*   **Strengths:** Random-access decompression allows for parallel processing on GPUs [S2, S3]. It is simple to implement [S2, S3].
*   **Limitations:** The reconstruction error increases significantly with lower bitrates, doubling for each bit reduction [S1].

## Background
Scalar quantization (per-block) was introduced as a random-access decompression method for compressed GPU-based direct volume rendering [S2, S3]. It is based on the work of Yniv et al. [YNV08] and Igarashi et al. [IGM10], who proposed using per-block scalar quantization to enable efficient parallel decompression on GPUs [S2, S3]. The method has been widely adopted in various compressed volume rendering systems due to its simplicity and efficiency [S2, S3].

## Sources
[S1] The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms, https://doi.org/10.1109/tvcg.2020.3030451, fetched 2026-10-26
[S2] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
