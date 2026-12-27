# Wavelet Octree Multiresolution

Also called: Wavelet-based Multi-resolution Compression

## Overview
A multiresolution volume rendering method that partitions volumetric data into blocks, applies a 3D wavelet transform, and organizes the resulting coefficients into an octree structure for hardware-accelerated decoding and rendering [S1][S2, unofficial]. It partitions data into independent subsets and builds a hierarchical wavelet tree per subset, unlike its parent [Biorthogonal Wavelet Compression](5381-biorthogonal-wavelet-compression.md) which transforms blocks independently without hierarchical linking [S1][S2, unofficial]. It differs from its sibling [JPEG 2000 9x7 Wavelet Kernel](7828-jpeg-2000-9x7-wavelet-kernel.md) by utilizing Haar wavelets and Vector Quantization (VQ) optimized for GPU-based real-time reconstruction rather than standard JPEG 2000 entropy coding [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Raw volumetric data, partitioned into independent 3D sub-sets (e.g., $128^3$ blocks) [S2, unofficial].
*   **Output:** A compressed octree structure where leaf nodes store VQ indices into the codebook, and internal nodes store the low-pass wavelet coefficients required for the next resolution level [S2, unofficial].

**Data Structures:**
*   **Octree (Wavelet Tree):** Each independent data subset forms its own octree [S2, unofficial]. Each node represents a spatial block at a specific resolution level [S1][S2, unofficial].
*   **Node Content:** Stores wavelet coefficients (low-pass and high-pass) resulting from the transform [S2, unofficial]. In the compressed format, coefficients are replaced by indices into a codebook [S2, unofficial].
*   **Codebook:** Generated using a Principal Component Analysis (PCA) improved LBG (Linde-Buzo-Gray) algorithm with a multi-resolution technique to improve VQ quality [S2, unofficial].

**Steps:**
1.  **Partitioning:** Divide the input volume into unit cubes of size $(2k)^3$ [S2, unofficial].
2.  **Initial Transform:** Perform a 3D wavelet transform on each $(2k)^3$ cube [S2, unofficial].
3.  **Recursive Subdivision:**
    *   Merge adjacent 8 unit cubes' $k^3$ low-pass blocks to form a new, larger $(2k)^3$ cube [S2, unofficial].
    *   Perform a 3D wavelet transform on this new merged cube [S2, unofficial].
    *   Repeat the merge and transform process until a single unit cube remains [S2, unofficial].
    *   This process forms a wavelet tree (octree) [S2, unofficial].
4.  **Quantization:** Compress the wavelet coefficients using Vector Quantization (VQ) [S2, unofficial].
5.  **Decoding/Reconstruction (Runtime):**
    *   Decode VQ indices to retrieve wavelet coefficients [S2, unofficial].
    *   Perform 3D wavelet reconstruction. This is split into two stages for GPU fragment program efficiency:
        1.  2D wavelet reconstruction in the X and Y directions [S2, unofficial].
        2.  1D wavelet reconstruction in the Z direction on the result of step 1 [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Node:
    def __init__(self, coeffs=None, children=None, index=None):
        self.coeffs = coeffs
        self.children = children if children is not None else []
        self.index = index

def haar_1d_forward(signal):
    """Forward 1D Haar wavelet transform."""
    n = len(signal)
    low = [(signal[i] + signal[i+1]) / 2.0 for i in range(0, n, 2)]
    high = [(signal[i] - signal[i+1]) / 2.0 for i in range(0, n, 2)]
    return low + high

def haar_1d_inverse(signal):
    """Inverse 1D Haar wavelet transform."""
    n = len(signal)
    mid = n // 2
    low, high = signal[:mid], signal[mid:]
    result = [0.0] * n
    for i in range(mid):
        result[2*i] = low[i] + high[i]
        result[2*i+1] = low[i] - high[i]
    return result

def haar_3d_forward(data):
    """Separable 3D Haar wavelet transform on a 3D list [x][y][z]."""
    X, Y, Z = len(data), len(data[0]), len(data[0][0])
    # Transform along Z
    data = [[[haar_1d_forward(data[x][y][z]) for z in range(Z)] for y in range(Y)] for x in range(X)]
    # Transform along Y
    Y_new = Y // 2
    data = [[[haar_1d_forward(data[x][y][z]) for z in range(Z)] for y in range(Y_new)] for x in range(X)]
    # Transform along X
    X_new = X // 2
    data = [[[haar_1d_forward(data[x][y][z]) for z in range(Z)] for y in range(Y_new)] for x in range(X_new)]
    return data

def build_wavelet_octree(volume, k):
    """
    Builds the wavelet octree from raw volume data.
    volume: 3D list of shape (N, N, N)
    k: integer such that block size is (2k)^3
    """
    block_size = 2 * k
    octree = []
    # Step 1 & 2: Partition into (2k)^3 cubes and transform
    for i in range(0, len(volume), block_size):
        for j in range(0, len(volume[0]), block_size):
            for l in range(0, len(volume[0][0]), block_size):
                block = [[[volume[i+dx][j+dy][l+dz] for dz in range(block_size)]
                          for dy in range(block_size)] for dx in range(block_size)]
                octree.append(Node(haar_3d_forward(block)))

    # Step 3: Recursive merge and transform
    current_level = octree
    while len(current_level) > 1:
        next_level = []
        for idx in range(0, len(current_level), 8):
            low_pass_blocks = []
            for child in current_level[idx:idx+8]:
                # Extract low-pass subband (first k^3 coefficients)
                lp = [[[child.coeffs[x][y][z] for z in range(k)]
                       for y in range(k)] for x in range(k)]
                low_pass_blocks.append(lp)
            # Merge into a new (2k)^3 cube
            new_block = [[[0.0 for z in range(2*k)] for y in range(2*k)] for x in range(2*k)]
            for dx in range(2):
                for dy in range(2):
                    for dz in range(2):
                        src = low_pass_blocks[dx*4 + dy*2 + dz]
                        for x in range(k):
                            for y in range(k):
                                for z in range(k):
                                    new_block[dx*k + x][dy*k + y][dz*k + z] = src[x][y][z]
            next_level.append(Node(haar_3d_forward(new_block)))
        current_level = next_level
    return octree

def decode_vq(octree, codebook):
    """Decodes VQ indices to retrieve wavelet coefficients."""
    decoded = []
    for node in octree:
        decoded.append(Node(coeffs=codebook[node.index], children=[]))
        decoded[-1].children = decode_vq(node.children, codebook)
    return decoded

def reconstruct_volume(octree, codebook):
    """
    Reconstructs volume from compressed octree for rendering.
    Split into 2D (XY) then 1D (Z) for GPU fragment programs [S2, unofficial].
    """
    # Step 1: VQ Decoding
    decoded_coeffs = decode_vq(octree, codebook)
    # Step 2: 3D Wavelet Reconstruction
    reconstructed = []
    for node in decoded_coeffs:
        # Inverse along Z
        data_z = haar_1d_inverse(node.coeffs)
        # Inverse along Y
        data_y = [haar_1d_inverse(data_z[x][y]) for x in range(len(data_z)) for y in range(len(data_z[0]))]
        # Inverse along X
        data_xy = [haar_1d_inverse(data_y[x*len(data_z[0]) + y]) for x in range(len(data_z)) for y in range(len(data_z[0]))]
        reconstructed.append(data_xy)
    return reconstructed
```

**Parameters:**
*   **Wavelet Basis:** Haar wavelet [S2, unofficial].
*   **Block Size:** $(2k)^3$. Example: $2k=8$ (block size $8^3$) [S2, unofficial].
*   **Compression Method:** Vector Quantization (VQ) with PCA-improved LBG codebook and multi-resolution codebook technique [S2, unofficial].
*   **Typical Values:** For $128^3$ sub-sets, a tree depth of 5 was used [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **GPU Fragment Program Limits:** Complex arithmetic is unsuitable for fragment programs; hence, Haar wavelets (simple averaging/subtraction) and split-axis reconstruction are used [S2, unofficial].
*   **Resolution Setting:** $N_x$ and $N_y$ for the Nested Tileboard structure must be set based on the highest possible resolution of leaf nodes, as the actual resolution is unknown before reconstruction [S2, unofficial].
*   **Memory:** The method assumes sufficient texture memory for compressed data and codebooks [S2, unofficial].

## Subtopics

### Wavelet-based Multi-resolution Compression
A variant focusing on the compression aspect using VQ with PCA-improved LBG and multi-resolution codebooks to reduce error compared to standard VQ [S2, unofficial]. It is chosen when high compression ratios are needed for large datasets (e.g., 5D plasma data) while maintaining interactive rendering speeds on GPUs [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Reconstruction is linear with respect to the number of coefficients, optimized for GPU parallelism via fragment programs [S2, unofficial].
*   **Memory Complexity:** Compressed size is significantly reduced. For 128GB of 5D plasma simulation data, compression ratio is ~1.074% (approx. 1.38GB), excluding codebook storage [S2, unofficial].
*   **Measured Performance:** On an NVIDIA 7900 GPU at 640x480 resolution, rendering speed is 17 fps for 5D plasma data [S2, unofficial]. This is faster than the reference method [9] which achieved 7-8 fps [S2, unofficial].
*   **Strengths:** High rendering speed on GPU; suitable for large datasets that exceed texture memory; multi-resolution access allows level-of-detail rendering [S1][S2, unofficial].
*   **Limitations:** Haar wavelets may introduce blockiness compared to smoother wavelets like 9/7; VQ introduces quantization error (mitigated by PCA/LBG) [S2, unofficial].
*   **When to Use:** Interactive visualization of very large volumetric datasets (e.g., scientific simulations) where bandwidth between CPU and GPU is a bottleneck [S2, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
The method was proposed by Wetekam et al. [WSKW05] as a multiresolution approach building an octree storing wavelet transforms computed as in [GWGS02] [S1]. It was further implemented and optimized for GPU-based direct volume rendering by Luo et al. (2009) [S2, unofficial]. The approach addresses the challenges of large data sizes and slow rendering speeds in direct volume rendering by leveraging hardware acceleration for data reconstruction [S2, unofficial].

## Sources
[S1] A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] 基于GPU 的多分辨率体数据重构和渲染, https://www.jcad.cn/cn/article/pdf/preview/1c6dd3c2-aded-412d-b728-5a8f44255807.pdf, fetched 2026-10-30 (unofficial)
