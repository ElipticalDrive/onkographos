# Triadic Vector Quantization

Also called: Schneider and Rüdiger technique, Vector Quantization for Volume Data Compression

## Overview
Triadic Vector Quantization is a lossy compression method for volumetric data that partitions scalar fields into $4^3$ blocks, decomposes each block into a multiresolution representation of three frequency bands, and quantizes the resulting vectors using discrete codebooks [S1, unofficial]. It differs from scalar quantization by grouping spatially correlated differences into fixed-length vectors [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: A 3D scalar volume dataset [S1, unofficial].
- Output: Two codebook textures, and per-block data consisting of a 64-component vector, an 8-component vector, and a 1-component mean value [S1, unofficial].

**Data Structures**
1. **Codebook 1:** A 2D texture of size $256 \times 64$ storing 64-component codewords [S1, unofficial].
2. **Codebook 2:** A 2D texture of size $256 \times 8$ storing 8-component codewords [S1, unofficial].
3. **Block Data:** Stores the 64-component difference vector, the 8-component difference vector, and the block mean value (1 scalar) [S1, unofficial].

**Steps**
1. **Block Partitioning:** Divide the input volume into disjoint blocks of size $4^3$ voxels [S1, unofficial].
2. **Down-sampling:** Down-sample each $4^3$ block by a factor of two by averaging disjoint sets of $2^3$ voxels each, producing a $2^3$ block [S1, unofficial].
3. **Mean Computation:** Compute the arithmetic mean of all 64 voxels in the original $4^3$ block [S1, unofficial].
4. **High-Frequency Vector Construction:** Store the difference between each original data sample and the corresponding down-sampled value in a 64-component vector [S1, unofficial].
5. **Mid-Frequency Vector Construction:** Store the $2^3$ difference values lost when going from the $2^3$ down-sampled block to the final mean value in an 8-component vector [S1, unofficial].
6. **Mean Vector Construction:** Store the computed mean value of the entire block in a 1-component vector [S1, unofficial].
7. **Quantization:** Compute an appropriate mapping and codebook containing 64- and 8-component codewords for both high-frequency bands [S1, unofficial].
8. **Storage:** Store the mean value and the difference vectors for each block [S1, unofficial].

**Formulas**
Let $O$ be the 64 original voxel values, $D$ be the 8 down-sampled averages, and $M$ be the block mean. The 64-component vector stores $O[i] - \text{expanded}(D)[i]$, and the 8-component vector stores $D[j] - M$ [G].

**Parameters and Typical Values**
- Block size: $4^3$ voxels [S1, unofficial].
- Codebook sizes: $256 \times 64$ and $256 \times 8$ entries [S1, unofficial].
- Measured compression: Memory dropped from 1.4 GB to 70 MB and from 200 MB to 11.1 MB [S1, unofficial].

**Edge Cases and Pitfalls**
- **Boundary Conditions:** The method assumes volume dimensions are divisible by 4; padding or truncation is required otherwise [G].
- **Precision:** Floating-point rounding in mean and difference calculations may introduce quantization error [G].
- **Codebook Training:** The compression quality depends on codebook generation; the sources do not specify the training algorithm [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def triadic_vector_quantization_encode(volume):
    """
    Encodes a volume using Triadic Vector Quantization.
    Args:
        volume: 3D list of lists of lists of floats, shape (D, H, W).
    Returns:
        means: 3D list of floats, shape (D//4, H//4, W//4).
        vectors_64: 3D list of lists, shape (D//4, H//4, W//4), each length 64.
        vectors_8: 3D list of lists, shape (D//4, H//4, W//4), each length 8.
    """
    D, H, W = len(volume), len(volume[0]), len(volume[0][0])
    bs = 4
    out_d, out_h, out_w = D // bs, H // bs, W // bs
    means = [[[0.0] * out_w for _ in range(out_h)] for _ in range(out_d)]
    vectors_64 = [[[None] * out_w for _ in range(out_h)] for _ in range(out_d)]
    vectors_8 = [[[None] * out_w for _ in range(out_h)] for _ in range(out_d)]

    for d in range(out_d):
        for h in range(out_h):
            for w in range(out_w):
                # Extract 4x4x4 block and flatten to 64 components
                block = []
                for i in range(bs):
                    for j in range(bs):
                        for k in range(bs):
                            block.append(volume[d*bs + i][h*bs + j][w*bs + k])

                # Compute mean
                mean_val = sum(block) / 64.0
                means[d][h][w] = mean_val

                # Down-sample to 2x2x2 by averaging disjoint 2x2x2 sets
                downsampled = []
                for i2 in range(2):
                    for j2 in range(2):
                        for k2 in range(2):
                            sub_sum = 0.0
                            for di in range(2):
                                for dj in range(2):
                                    for dk in range(2):
                                        idx = (2*i2 + di)*16 + (2*j2 + dj)*4 + (2*k2 + dk)
                                        sub_sum += block[idx]
                            downsampled.append(sub_sum / 8.0)

                # Expand downsampled to 64 components matching original layout
                expanded = [0.0] * 64
                for i in range(bs):
                    for j in range(bs):
                        for k in range(bs):
                            i2, j2, k2 = i // 2, j // 2, k // 2
                            expanded[i*16 + j*4 + k] = downsampled[i2*4 + j2*2 + k2]

                # Compute vectors
                v_64 = [block[i] - expanded[i] for i in range(64)]
                v_8 = [downsampled[j] - mean_val for j in range(8)]

                # Codebook mapping/quantization step is not detailed in the sources [G].
                # The computed vectors are stored directly for implementation completeness.
                vectors_64[d][h][w] = v_64
                vectors_8[d][h][w] = v_8

    return means, vectors_64, vectors_8

def triadic_vector_quantization_decode(means, vectors_64, vectors_8):
    """
    Decodes a volume using Triadic Vector Quantization.
    """
    out_d, out_h, out_w = len(means), len(means[0]), len(means[0][0])
    bs = 4
    D, H, W = out_d * bs, out_h * bs, out_w * bs
    volume = [[[0.0] * W for _ in range(H)] for _ in range(D)]

    for d in range(out_d):
        for h in range(out_h):
            for w in range(out_w):
                mean_val = means[d][h][w]
                v_64 = vectors_64[d][h][w]
                v_8 = vectors_8[d][h][w]

                # Reconstruct downsampled 2x2x2
                downsampled = [v_8[j] + mean_val for j in range(8)]

                # Expand downsampled
                expanded = [0.0] * 64
                for i in range(bs):
                    for j in range(bs):
                        for k in range(bs):
                            i2, j2, k2 = i // 2, j // 2, k // 2
                            expanded[i*16 + j*4 + k] = downsampled[i2*4 + j2*2 + k2]

                # Reconstruct original block
                block = [v_64[i] + expanded[i] for i in range(64)]

                # Place back into volume
                for i in range(bs):
                    for j in range(bs):
                        for k in range(bs):
                            volume[d*bs + i][h*bs + j][w*bs + k] = block[i * 16 + j * 4 + k]

    return volume
```

## Operating characteristics
- **Time Complexity:** Encoding is $O(N \cdot C)$ where $N$ is the number of voxels and $C$ is the codebook size, dominated by distance calculations against the codebooks [G]. Decoding is $O(N)$, dominated by texture lookups and arithmetic [G].
- **Memory Complexity:** Compressed size scales with the number of blocks times the vector sizes, plus fixed codebook memory [G].
- **Performance:** Achieves significant memory reduction, dropping 1.4 GB to 70 MB and 200 MB to 11.1 MB in tested sequences [S1, unofficial].
- **Strengths:** Effective compression for volumetric data [S1, unofficial].
- **Limitations:** Lossy reconstruction; visual quality depends on codebook training; block boundaries may introduce artifacts at high compression ratios [G].

## Background
Triadic Vector Quantization was proposed by Schneider and Rüdiger [S1, unofficial]. It extends the general vector quantization concept, which maps multidimensional vectors to a discrete subspace using a codebook, to volumetric data by integrating triadic frequency band decomposition [S1, unofficial].

## Sources
[S1] Volumetric Medical Images Visualization on Mobile Devices, http://hdl.handle.net/2099.1/11308, fetched 2026-10-26 (unofficial)
