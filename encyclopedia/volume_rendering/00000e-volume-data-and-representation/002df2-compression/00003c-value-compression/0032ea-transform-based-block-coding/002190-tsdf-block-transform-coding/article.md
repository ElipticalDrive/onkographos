# TSDF Block Transform Coding

Also called: 3D DCT coding, Intra-frame coding, Intra-frame compression

## Overview
TSDF Block Transform Coding is a lossy compression method for Truncated Signed Distance Field (TSDF) volumes, designed for real-time streaming of implicit surfaces [S1]. It partitions the volume into fixed-size blocks, applies a 3D Discrete Cosine Transform (DCT) to concentrate energy in low frequencies, and entropy codes the retained coefficients [S1]. It differs from its siblings by using a fixed, data-independent 3D DCT rather than learned transforms (like KLT) or wavelets, avoiding the overhead of transmitting transform parameters and enabling cross-scene compatibility [S1].

## How it works
**Inputs:** A sparse TSDF volume represented as a set of active voxel blocks [S1]. Each block contains $8 \times 8 \times 8$ voxels [S1].
**Outputs:** A bitstream of entropy-coded coefficients [S1].

**Data Structures:**
*   **Active Block List:** A collection of $8 \times 8 \times 8$ voxel blocks where at least one voxel lies within the truncation band of the observed surface [S1].
*   **Coefficient Stream:** For each retained DCT index $k \in [0, N-1]$, a list of quantized integers collected from all active blocks [S1].

**Numbered Steps:**
1.  **Identify Active Blocks:** Iterate through the voxel grid to find blocks containing voxels within the truncation band of the observed surface [S1].
2.  **Transform:** For each active block, apply the 3D DCT to map spatial voxel values to frequency coefficients [S1].
3.  **Select Coefficients:** Sort the DCT coefficients by increasing index sum (Manhattan distance from the DC component $(0,0,0)$) and retain the first $N$ coefficients, setting all others to zero [S1].
4.  **Quantize:** Quantize the retained coefficients using a fixed step for the DC term and a tunable step for AC coefficients [S1].
5.  **Group by Index:** Group the quantized coefficients by their DCT index across all active blocks to produce $N$ separate streams, rather than encoding each block as a mixed vector [S1].
6.  **Entropy Code:** Apply lossless range coding to each of the $N$ coefficient streams [S1].

**Formulas:**
The 3D DCT is implemented as a separable 1D DCT-II along each axis [G]. For a 1D signal $x[m]$ of length $n$, the transform is:
$$X[k] = \alpha(k) \sum_{m=0}^{n-1} x[m] \cos\left(\frac{\pi k (2m + 1)}{2n}\right), \quad k = 0, \dots, n-1$$
where $\alpha(0) = \sqrt{1/n}$ and $\alpha(k) = \sqrt{2/n}$ for $k > 0$ [G]. The 3D transform applies this operation sequentially along the $x$, $y$, and $z$ axes [G].

**Parameters:**
*   Block size: $8 \times 8 \times 8$ voxels [S1].
*   $N$: Number of retained DCT coefficients. Typical practical operating range is $N \in [27, 64]$ [S1].
*   $\Delta_{AC}$: Tunable quantization step for AC coefficients [S1].
*   $\Delta_{DC}$: Fixed quantization step for the DC term. Value used in experiments is $0.001$ [S1].

**Edge Cases and Pitfalls:**
*   **Non-watertight surfaces:** Global inside/outside signs are ill-defined for meshes with thin sheets or overlapping components [S1]. Use an unsigned-distance offset fallback to define the signed distance field before TSDF conversion [S1].
*   **Precision:** The quantization step $\Delta_{AC}$ controls the trade-off between distortion and bitrate [S1]. Smaller $\Delta_{AC}$ reduces rounding error but increases bitrate by producing fewer zeros and a wider integer dynamic range [S1].
*   **Streaming:** Explicit histogram transmission is avoided to reduce per-stream metadata overhead when producing many short streams [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def tsdf_block_transform_coding(active_blocks, N, delta_ac, delta_dc):
    """
    Compresses a set of active TSDF blocks using 3D DCT and range coding.
    """
    coefficient_streams = {}

    for block in active_blocks:
        # Step 2: Transform
        coeffs = apply_3d_dct(block)

        # Step 3: Select Coefficients
        flat = []
        for i in range(8):
            for j in range(8):
                for k in range(8):
                    flat.append(((i, j, k), i + j + k, coeffs[i][j][k]))
        # Sort by Manhattan distance, then lexicographically for deterministic ordering
        flat.sort(key=lambda x: (x[1], x[0]))
        retained = flat[:N]

        # Step 4: Quantize & Step 5: Group by Index
        for (idx, dist, val) in retained:
            i, j, k = idx
            if i == 0 and j == 0 and k == 0:
                q = int(round(val / delta_dc))
            else:
                q = int(round(val / delta_ac))

            if idx not in coefficient_streams:
                coefficient_streams[idx] = []
            coefficient_streams[idx].append(q)

    # Step 6: Entropy Code
    encoded_streams = {}
    for idx, values in coefficient_streams.items():
        encoded_streams[idx] = adaptive_range_encode(values)

    return encoded_streams

def apply_3d_dct(block):
    """Applies separable 1D DCT-II along each axis."""
    def dct1d(x):
        n = len(x)
        y = [0.0] * n
        for k in range(n):
            s = 0.0
            for m in range(n):
                s += x[m] * math.cos(math.pi * k * (2 * m + 1) / (2 * n))
            y[k] = s
        y[0] *= math.sqrt(1.0 / n)
        for k in range(1, n):
            y[k] *= math.sqrt(2.0 / n)
        return y

    temp = [[[0.0]*8 for _ in range(8)] for _ in range(8)]
    for y in range(8):
        for z in range(8):
            col = [block[x][y][z] for x in range(8)]
            res = dct1d(col)
            for x in range(8): temp[x][y][z] = res[x]

    temp2 = [[[0.0]*8 for _ in range(8)] for _ in range(8)]
    for x in range(8):
        for z in range(8):
            col = [temp[x][y][z] for y in range(8)]
            res = dct1d(col)
            for y in range(8): temp2[x][y][z] = res[y]

    result = [[[0.0]*8 for _ in range(8)] for _ in range(8)]
    for x in range(8):
        for y in range(8):
            col = [temp2[x][y][z] for z in range(8)]
            res = dct1d(col)
            for z in range(8): result[x][y][z] = res[z]

    return result

def adaptive_range_encode(values):
    # [G] Standard adaptive range encoding with online cumulative frequency model.
    # The sources do not specify the exact implementation details.
    return values
```

## Subtopics

### [DCT Transform Method](5741-dct-transform-method.md)
A lossy volume data compression technique that partitions input data into fixed-size blocks, subdivides them into smaller subblocks, and applies the 3D Discrete Cosine Transform (DCT) to convert spatial voxel values into frequency coefficients. It differs from the DFT-based approach by using the DCT, which generally provides faster compression and decompression speeds due to the absence of complex arithmetic. Choose this method when real-time streaming across arbitrary scenes is required, as it avoids the overhead of transmitting learned transform parameters. See [DCT Transform Method](5741-dct-transform-method.md).

### Adaptive Range Coding
A lossless entropy coding technique using range coding with adaptive probability models [S1]. The encoder and decoder start from the same fixed initial model and update symbol frequencies online as the stream is encoded or decoded, avoiding explicit histogram transmission [S1]. This approach eliminates the per-stream metadata overhead and streaming complexity introduced by explicit model approaches when producing many short streams [S1].

## Operating characteristics
*   **Time Complexity:** Real-time encoding is supported due to the fixed-size block processing and parallelizable nature of the DCT and entropy coding [S1].
*   **Memory Complexity:** Sparse representation; only active blocks are processed [S1].
*   **Performance:** In the practical operating range $N \in [27, 64]$, cross-scene KLT closely tracks DCT in performance, but DCT is preferred for its lack of parameter transmission overhead [S1].
*   **Strengths:** Real-time streaming capability, cross-scene compatibility, and no need to transmit transform parameters [S1].
*   **Limitations:** Performance degrades with significant non-rigid motion if not compensated by inter-frame prediction [S1].

## Background
Originated in the work on implicit surface compression using DCT and motion compensation [S1]. The method was developed to enable real-time streaming of implicit surfaces, leveraging the energy compaction properties of the 3D DCT for locally smooth TSDF fields [S1]. It builds on the principles of value compression and transform-based block coding [G].

## Sources
[S1] Implicit Surface Compression -- with Good Old Discrete Cosine Transform and Motion Compensation, https://doi.org/10.1145/3811298, fetched 2026-10-30
