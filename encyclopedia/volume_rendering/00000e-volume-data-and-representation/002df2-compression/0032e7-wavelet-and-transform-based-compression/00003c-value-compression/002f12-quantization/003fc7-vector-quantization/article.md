# Vector Quantization

Also called: LBG algorithm modification, Vector Quantization Compression, 基于字典的压缩

## Overview
Vector Quantization (VQ) is a lossy compression method that groups neighboring voxels into blocks (bricks) and maps their attribute vectors to the closest representative entry in a learned codebook [S1, unofficial][S8]. It solves the problem of high storage requirements for volumetric data by exploiting spatial redundancy, replacing individual voxel storage with compact indices [S3, S8]. Unlike [Scalar Quantization](5726-scalar-quantization.md) which treats values independently, VQ clusters correlated attributes, achieving higher compression ratios for data with significant similarity between blocks [S5, S8]. It is distinguished from [Hierarchical Vector Quantization](827-hierarchical-vector-quantization.md) by using a single codebook level [S3, S8].

## How it works
**Inputs:** A volumetric dataset $V$ of size $D_x \times D_y \times D_z$, a block size $B$ (typically $4 \times 4 \times 4$) [S1, S10, unofficial], and a target codebook size $K = 2^r$ where $r$ is the bit-depth of the index [S2, unofficial].
**Outputs:** A codebook $C$ containing $K$ representative vectors, and a compressed volume represented by an index map $I$ where each block maps to an index $j \in [0, K-1]$ [S3, S8].

**Data Structures:**
1.  **Codebook ($C$):** A list of $K$ vectors [S2, S6, unofficial]. Each codeword $c_j \in \mathbb{R}^d$ matches the dimension of a block vector [S2, S6, unofficial].
2.  **Index Map ($I$):** A 3D array of integers (typically 8-bit, $r=8$) storing the index $j$ for each block position [S2, unofficial][S3].

**Algorithm Steps:**
1.  **Partitioning:** Divide the volume $V$ into non-overlapping blocks (bricks) of size $B \times B \times B$ [S1, unofficial][S8]. Let $N$ be the total number of blocks.
2.  **Codebook Training:** Learn the codebook $C$ using an iterative algorithm such as Linde-Buzo-Gray (LBG) or K-means [S5][S6, unofficial].
    *   Initialize $K$ centroids randomly or using a splitting strategy (e.g., PCA-based splitting to avoid empty cells) [S2, S6, unofficial].
    *   Iterate until convergence:
        a.  **Assignment:** For each block vector $x_m$, find the index $j$ minimizing the distortion metric $\delta(x_m, c_j) = \| x_m - c_j \|_2^2$ [S6, unofficial].
        b.  **Update:** Recalculate each centroid $c_j$ as the mean of all vectors assigned to it [S5].
    *   The goal is to minimize the average distortion:
        $$ D_{avg} = \frac{1}{N} \sum_{m=1}^N \| x_m - c_{j_m} \|^2 $$
        [S2, S6, unofficial].
3.  **Encoding:** For each block $x_m$ in the volume, find the closest codeword index $j_m = \arg \min_j \| x_m - c_j \|^2$ and store $j_m$ in the index map $I$ [S8].
4.  **Decoding/Rendering:**
    *   **Standard Decompression:** Retrieve $c_{j_m}$ for each index $j_m$ in $I$ to reconstruct the block [S8].
    *   **Render Without Decompression:** Project precomputed templates of the codebook entries directly during rendering, avoiding explicit reconstruction [S1, unofficial].
    *   **GPU Texture Mapping:** Store the index map as a 3D texture [S2, unofficial][S8]. Use fragment shaders to sample the codebook (stored in another texture or memory) using the index as a coordinate or lookup key [S2, unofficial][S8].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def train_codebook(blocks, k, max_iters=100, tol=1e-4):
    """
    Train a codebook of size k using LBG/K-means.
    blocks: np.array of shape (N, d) where N is number of blocks, d is block dimension.
    k: number of codewords.
    """
    N, d = blocks.shape
    centroids = blocks[np.random.choice(N, k, replace=False)]
    
    for _ in range(max_iters):
        distances = np.sum((blocks[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2)
        indices = np.argmin(distances, axis=1)
        
        new_centroids = np.zeros_like(centroids)
        for j in range(k):
            mask = indices == j
            if np.any(mask):
                new_centroids[j] = blocks[mask].mean(axis=0)
            else:
                new_centroids[j] = centroids[j]
        
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            break
            
    return centroids

def encode_volume(volume, block_size, codebook):
    """
    Encode volume into indices using the trained codebook.
    volume: np.array of shape (Dx, Dy, Dz, channels)
    block_size: int, size of the cubic block (e.g., 4)
    codebook: np.array of shape (K, d) where d = block_size^3 * channels
    """
    Dx, Dy, Dz, C = volume.shape
    N_blocks = (Dx // block_size) * (Dy // block_size) * (Dz // block_size)
    d = block_size ** 3 * C
    
    blocks = volume.reshape(Dx//block_size, block_size, 
                            Dy//block_size, block_size, 
                            Dz//block_size, block_size, C)
    blocks = blocks.transpose(0, 2, 4, 1, 3, 5, 6)
    blocks = blocks.reshape(N_blocks, d)
    
    distances = np.sum((blocks[:, np.newaxis, :] - codebook[np.newaxis, :, :]) ** 2, axis=2)
    indices = np.argmin(distances, axis=1)
    
    index_grid = indices.reshape(Dx//block_size, Dy//block_size, Dz//block_size)
    return index_grid

def decode_volume(index_grid, codebook, block_size, channels):
    """
    Decode index grid back to volume.
    index_grid: np.array of shape (Dx//B, Dy//B, Dz//B)
    codebook: np.array of shape (K, d)
    """
    Dx, Dy, Dz = index_grid.shape
    d = codebook.shape[1]
    block_vol_size = block_size ** 3
    channels = d // block_vol_size
    
    flat_indices = index_grid.flatten()
    decoded_blocks = codebook[flat_indices]
    
    decoded_blocks = decoded_blocks.reshape(Dx//block_size, Dy//block_size, Dz//block_size, 
                                            block_size, block_size, block_size, channels)
    decoded_blocks = decoded_blocks.transpose(0, 3, 1, 4, 2, 5, 6)
    volume = decoded_blocks.reshape(Dx, Dy, Dz, channels)
    return volume
```

**Parameters:**
*   **Block Size:** Typically $4 \times 4 \times 4$ or similar small cubes [S1, S10, unofficial].
*   **Codebook Size ($K$):** Determines compression ratio. Larger $K$ reduces distortion but increases storage overhead [S8].
*   **Bit-depth ($r$):** Number of bits per index. Controls the trade-off between quality and compression [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Empty Cells:** Iterative algorithms like LBG can result in empty cells (no vectors assigned to a centroid), increasing distortion and execution time [S6, unofficial]. Use PCA-based splitting or reinitialization to avoid this [S2, S6, unofficial].
*   **Accumulated Error:** In time-varying data, if only differences (P-frames) are encoded and added to previous frames, errors accumulate [S2, unofficial]. Use I-frames (original data) periodically to reset error [S2, unofficial].
*   **GPU Implementation Limits:** Cg/HLSL may not support shift/bitwise operations for integer division/modulo. Use texture mapping features (GL_NEAREST, GL_REPEAT, GL_CLAMP) to simulate integer arithmetic [S2, unofficial].
*   **Dictionary Size Limit:** The dictionary size imposes a hard limit on achievable quality and compression rate [S8].

## Subtopics

### [Hierarchical Vector Quantization](827-hierarchical-vector-quantization.md)
Uses multiple resolution levels (codebooks) to capture coarse and fine details, distinguishing it from single-level VQ. Choose it for large-scale or time-varying data requiring adaptive detail.

### [LBG Algorithm](840-lbg-algorithm.md)
An iterative method to train the codebook by minimizing distortion, distinguishing it from static initialization. Choose it when an optimal codebook is needed for a specific dataset.

### [Progressive Encoding of Time-Varying Sequences](959-progressive-encoding-of-time-varying-sequences.md)
Compresses time-varying data using I-frames and P-frames, reusing codebooks to improve compression and speed. Choose it for sequences with high temporal redundancy.

### [Vector Quantization for Volumetric Radiance Fields](1870-vector-quantization-for-volumetric-radiance-fields.md)
Applies VQ to NeRF grids, combining adaptive pruning and weight quantization to reduce model size to ~1 MB. Choose it for compressing implicit neural representations.

### [Fortune's Palette Compression](4988-fortune-s-palette-compression.md)
Lossless VQ for sparse data with few unique values, using bit-packed indices. Choose it for highly sparse volumetric data.

### [Compact3D / C3DGS / EAGLES](6139-compact3d-c3dgs-eagles.md)
Applies VQ to 3D Gaussian Splatting attributes (SH coefficients, shape) using codebooks and R-VQ. Choose it for compressing Gaussian splatting models.

### [Codebook Sharing](7563-codebook-sharing.md)
Reuses a single codebook across levels or images to reduce memory. Choose it for smooth data or similar images.

### [Brood-based Vector Quantization](7595-brood-based-vector-quantization.md)
Applies VQ to residuals in adaptive trees (quadtrees/octrees) to exploit spatial coherence. Choose it for data stored in adaptive hierarchical structures.

### [Residual Vector Quantization (R-VQ)](12711-residual-vector-quantization-r-vq.md)
Cascades multiple codebooks to encode residuals, improving fidelity for high-variance attributes. Choose it when single-level VQ introduces too much error.

## Operating characteristics
*   **Performance:** Achieves compression ratios of ~5:1 to 20:1 with acceptable quality [S1, unofficial][S3]. Rendering can be extremely fast if done without decompression (template projection) or via GPU texture lookup [S1, unofficial][S8].
*   **Strengths:** High compression for data with spatial redundancy; fast decoding; suitable for real-time rendering on GPUs [S2, unofficial][S8].
*   **Limitations:** Lossy; quality depends heavily on codebook design and clustering algorithm [S5]; training can be slow; empty cell problem in LBG [S6, unofficial]; not suitable for highly sparse data without modification (e.g., Fortune's Palette) [S2, unofficial].
*   **When to Use:** Large volumetric datasets with high spatial coherence (e.g., medical imaging, fluid simulation); time-varying data with redundancy [S2, unofficial].
*   **When Not to Use:** Data with low redundancy or high entropy; when lossless compression is required (unless using specialized sparse variants) [S2, unofficial][S8].

## Background
Vector Quantization was first introduced to volume rendering by Ning and Hesselink [NH92, NH93] [S8]. The underlying LBG algorithm was developed by Linde, Buzo, and Gray in 1980, improving on scalar quantizers by Max (1960) and Lloyd (1982) [S6, unofficial]. It has been widely used for compressing time-varying volumetric data due to its ability to exploit spatial and temporal redundancy [S2, unofficial]. Recent applications include compressing Volumetric Radiance Fields (NeRF) and 3D Gaussian Splatting attributes [S3, S4, S5].

## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
[S2] A system for real-time rendering of compressed time-varying volume data, https://doi.org/10.7939/r3041m, fetched 2026-10-26 (unofficial)
[S3] Compressing Volumetric Radiance Fields to 1 MB, https://doi.org/10.1109/cvpr52729.2023.00411, fetched 2026-10-26
[S4] Compression in 3D Gaussian Splatting: A Survey of Methods, Trends, and Future Directions, https://doi.org/10.1109/TCSVT.2026.3676048, fetched 2026-10-26
[S5] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S6] Compression Domain Volume Rendering, https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2003/Compression_Domain_Volume_Rendering/vis03-vq.pdf, fetched 2026-10-26 (unofficial)
[S7] A 129 FPS Full HD Real-Time Accelerator for 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3683714, fetched 2026-10-27
[S8] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S9] GauStudio: A Modular Framework for 3D Gaussian Splatting and Beyond, https://doi.org/10.48550/arXiv.2403.19632, fetched 2026-10-30 (unofficial)
[S10] 体数据压缩技术综述, https://www.jcad.cn/article/id/9d3ce9cd-c97c-4fab-9291-a72fbe7ba37e, fetched 2026-10-30 (unofficial)
