# Triadic frequency band decomposition

Also called: Hierarchical Data Decomposition, Hierarchical quantization scheme

## Overview
Triadic frequency band decomposition is a lossy compression method for volumetric data that partitions a scalar field into disjoint $4^3$ blocks, decomposes each block into a multiresolution representation of three frequency bands (high-frequency differences, mid-frequency differences, and mean), and encodes these into vectors of length 64, 8, and 1 respectively [S1, unofficial]. It relies on hardware-friendly dependent texture fetches for on-chip decoding [S1, unofficial].

## How it works
**Inputs:** A 3D scalar volume $V$ of dimensions $N_x \times N_y \times N_z$ [S1, unofficial].
**Outputs:** An RGB index texture $I$, two codebook textures $C_1$ and $C_2$, and an address texture $A$ [S1, unofficial].

**Data Structures:**
1.  **Index Texture $I$:** A 3D texture of size $(N_x/4) \times (N_y/4) \times (N_z/4)$ [S1, unofficial]. Each texel stores three 8-bit values: $R$ stores the mean value of the corresponding $4^3$ block, $G$ stores an 8-bit index into codebook $C_1$, and $B$ stores an 8-bit index into codebook $C_2$ [S1, unofficial].
2.  **Codebook $C_1$:** A 2D texture of size $256 \times 64$ [S1, unofficial]. The $s$-coordinate is the index from $I.G$, and the $t$-coordinate is determined by the address texture $A$ [S1, unofficial]. It stores 64-component codewords representing high-frequency differences [S1, unofficial].
3.  **Codebook $C_2$:** A 2D texture of size $256 \times 8$ [S1, unofficial]. The $s$-coordinate is the index from $I.B$, and the $t$-coordinate is determined by $A$ [S1, unofficial]. It stores 8-component codewords representing mid-frequency differences [S1, unofficial].
4.  **Address Texture $A$:** A 2D texture of size $4^3$ (matching the encoded texel region size) [S1, unofficial]. It is mapped via nearest-neighbor interpolation [S1, unofficial]. The $R$-component stores 64 different addresses to index specific components within a codeword in $C_1$, and the $G$-component stores 8 different addresses to index specific components within a codeword in $C_2$ [S1, unofficial].

**Algorithm Steps:**

1.  **Partitioning:** Divide the input volume $V$ into disjoint blocks of size $4^3$ voxels [S1, unofficial].
2.  **First Decomposition (High-Frequency):** For each $4^3$ block, down-sample by a factor of 2 along each axis by averaging disjoint sets of $2^3$ voxels [S1, unofficial]. This produces a coarser $2^3$ representation [S1, unofficial]. Calculate the difference between the original 64 voxels in the block and their corresponding down-sampled values [S1, unofficial]. Store these 64 difference values in a vector $D_1$ of length 64 [S1, unofficial].
3.  **Second Decomposition (Mid-Frequency):** Take the $2^3$ averaged values obtained in Step 2 [S1, unofficial]. Down-sample this $2^3$ block by a factor of 2 (averaging the 8 values into a single scalar) [S1, unofficial]. This produces a single scalar value representing the mean of the entire $4^3$ block [S1, unofficial]. Calculate the difference between the $2^3$ averaged values from Step 2 and the final single mean value [S1, unofficial]. Store these 8 difference values in a vector $D_2$ of length 8 [S1, unofficial].
4.  **Mean Storage:** Store the single mean value from Step 3 in a vector $M$ of length 1 [S1, unofficial].
5.  **Thresholding:** Apply thresholding to vectors $D_1$ and $D_2$ [S1, unofficial]. If the detail coefficients in a vector are small or zero (indicating homogeneous or empty regions), map the entire vector to the zero vector [S1, unofficial]. This maximizes the usage of codewords for significant non-zero vectors and simplifies quantization [S1, unofficial].
6.  **Vector Quantization:** Quantize vector $D_1$ using a codebook $C_1$ of length 256 [S1, unofficial]. Store the resulting index in $I.G$ [S1, unofficial]. Quantize vector $D_2$ using a codebook $C_2$ of length 256 [S1, unofficial]. Store the resulting index in $I.B$ [S1, unofficial]. Store the mean value $M$ directly in $I.R$ as an 8-bit value [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def triadic_decomposition(volume, codebook_c1, codebook_c2, threshold=1e-3):
    """
    Compresses a 3D volume using triadic frequency band decomposition.
    
    Args:
        volume: 3D list of lists of lists of shape (Nx, Ny, Nz)
        codebook_c1: 2D list of shape (256, 64) representing high-freq codebook
        codebook_c2: 2D list of shape (256, 8) representing mid-freq codebook
        threshold: scalar value for zeroing small difference vectors
        
    Returns:
        index_texture: 3D list of shape (Nx/4, Ny/4, Nz/4) with RGB channels
    """
    Nx, Ny, Nz = len(volume), len(volume[0]), len(volume[0][0])
    assert Nx % 4 == 0 and Ny % 4 == 0 and Nz % 4 == 0
    
    index_texture = [[[ [0, 0, 0] for _ in range(Nz // 4)] for _ in range(Ny // 4)] for _ in range(Nx // 4)]
    
    # Address texture A generation logic is not detailed in the sources [S1, unofficial].
    # It stores 64 addresses in R and 8 addresses in G for decoding codeword components.
    
    for x in range(0, Nx, 4):
        for y in range(0, Ny, 4):
            for z in range(0, Nz, 4):
                # Extract 4x4x4 block
                block = [[[volume[x+i][y+j][z+k] for k in range(4)] for j in range(4)] for i in range(4)]
                
                # Step 1: Down-sample by averaging 2x2x2 sets
                mean_2x2x2 = [[[0.0 for _ in range(2)] for _ in range(2)] for _ in range(2)]
                for i in range(2):
                    for j in range(2):
                        for k in range(2):
                            sub_sum = 0.0
                            for di in range(2):
                                for dj in range(2):
                                    for dk in range(2):
                                        sub_sum += block[2*i+di][2*j+dj][2*k+dk]
                            mean_2x2x2[i][j][k] = sub_sum / 8.0
                
                # Step 2: Calculate high-frequency differences (D1)
                d1 = [0.0] * 64
                idx = 0
                for i in range(4):
                    for j in range(4):
                        for k in range(4):
                            m_i, m_j, m_k = i // 2, j // 2, k // 2
                            d1[idx] = block[i][j][k] - mean_2x2x2[m_i][m_j][m_k]
                            idx += 1
                
                # Step 3: Down-sample 2x2x2 to 1x1x1 (single mean)
                mean_1x1x1 = sum(mean_2x2x2[i][j][k] for i in range(2) for j in range(2) for k in range(2)) / 8.0
                
                # Step 4: Calculate mid-frequency differences (D2)
                d2 = [0.0] * 8
                idx = 0
                for i in range(2):
                    for j in range(2):
                        for k in range(2):
                            d2[idx] = mean_2x2x2[i][j][k] - mean_1x1x1
                            idx += 1
                
                # Step 5: Thresholding
                norm_d1 = sum(v**2 for v in d1)**0.5
                if norm_d1 < threshold:
                    d1 = [0.0] * 64
                norm_d2 = sum(v**2 for v in d2)**0.5
                if norm_d2 < threshold:
                    d2 = [0.0] * 8
                    
                # Step 6: Vector Quantization
                # Quantize d1 using C1 and d2 using C2. Specific distance metric not given in sources [S1, unofficial].
                idx_c1 = min(range(256), key=lambda c: sum((d1[k] - codebook_c1[c][k])**2 for k in range(64)))
                idx_c2 = min(range(256), key=lambda c: sum((d2[k] - codebook_c2[c][k])**2 for k in range(8)))
                
                # Store results
                # R: Mean value (8-bit, clipped to 0-255)
                # G: Index to C1 (8-bit)
                # B: Index to C2 (8-bit)
                mean_val = int(round(mean_1x1x1))
                mean_val = max(0, min(255, mean_val))
                index_texture[x//4][y//4][z//4] = [mean_val, idx_c1, idx_c2]
                
    return index_texture
```

**Parameters:**
*   Block size: $4^3$ voxels [S1, unofficial].
*   Down-sampling factor: 2, using disjoint sets of $2^3$ voxels for averaging [S1, unofficial].
*   Codebook length: 256 entries for both $C_1$ and $C_2$, allowing indices to be stored as one 8-bit value [S1, unofficial].
*   Mean value storage: 8-bit value, stored directly without codebook lookup [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Homogeneous Regions:** Thresholding maps zero-difference vectors to the zero vector. This requires the codebooks to contain a zero vector or a vector very close to zero to efficiently represent these regions [S1, unofficial].
*   **Precision:** Mean values are stored as 8-bit integers. This may introduce quantization error for the base level, which is then compounded by the difference vectors [S1, unofficial].
*   **Boundary Conditions:** The volume dimensions must be divisible by 4. If not, padding or partial block handling is required (not specified in sources) [G].

## Subtopics

### [Triadic Vector Quantization](6504-triadic-vector-quantization.md)
A lossy compression method that partitions scalar fields into $4^3$ blocks, decomposes each into three frequency bands, and quantizes the resulting vectors using discrete codebooks. It differs from scalar quantization by grouping spatially correlated differences into fixed-length vectors, and from pure transform coding by relying on hardware-friendly texture lookups for decoding. Choose it when hardware supports dependent texture fetches and vector quantization codebooks.

### Spectral decomposition and error band partitioning
This variant, described in the context of evaluating Gaussian Splatting fidelity, computes centered Fourier spectra and partitions frequency coordinates into low, mid, and high bands to measure spectral magnitude reconstruction errors [S2, unofficial].
*   **Definition:** Computes centered Fourier spectra and partitions frequency coordinates into low, mid, and high bands to measure spectral magnitude reconstruction errors [S2, unofficial].
*   **Steps:**
    1.  Compute the 2D discrete Fourier transform $\mathcal{F}(I)$ of the grayscale image $I$ [S2, unofficial].
    2.  Apply `fftshift` to center the zero-frequency component, yielding the centered complex spectrum $\hat{I}$ [S2, unofficial].
    3.  Extract the magnitude spectrum $A_I = |\hat{I}|$ [S2, unofficial].
    4.  For each frequency coordinate $(\xi, \eta)$, compute the Euclidean radial distance $D(\xi, \eta)$ from the centered zero-frequency location [S2, unofficial].
    5.  Partition coordinates into three bands:
        *   Low: $D(\xi, \eta) \leq 30$
        *   Mid: $30 < D(\xi, \eta) \leq 80$
        *   High: $D(\xi, \eta) > 80$
        [S2, unofficial]
*   **Formulas:**
    $$ \hat{I} = \text{fftshift}(\mathcal{F}(I)), \quad A_I = |\hat{I}| $$
    $$ \Omega_{\text{low}} = \{(\xi, \eta) : D(\xi, \eta) \leq 30\}, \quad \Omega_{\text{mid}} = \{(\xi, \eta) : 30 < D(\xi, \eta) \leq 80\}, \quad \Omega_{\text{high}} = \{(\xi, \eta) : D(\xi, \eta) > 80\} $$
    [S2, unofficial]

## Operating characteristics
*   **Time Complexity:** Encoding involves block-wise averaging and vector quantization. Vector quantization requires computing distances to all 256 codewords for each block, which is $O(N \cdot 256)$ where $N$ is the number of blocks. Decoding is $O(1)$ per voxel using texture lookups [S1, unofficial].
*   **Memory Complexity:** The compressed representation requires an RGB index texture of size $(N_x/4) \times (N_y/4) \times (N_z/4)$ (3 bytes per voxel), plus codebook textures $C_1$ ($256 \times 64$ texels) and $C_2$ ($256 \times 8$ texels), and an address texture $A$ ($4^3$ texels) [S1, unofficial].
*   **Measured Performance:** The method was tested on an ATI 9700 GPU, exploiting per-fragment arithmetic and dependent texture fetches [S1, unofficial].
*   **Strengths:** Hardware-friendly decoding via texture lookups; enhanced fidelity by assembling signals from separate frequency bands; efficient representation of homogeneous regions via thresholding [S1, unofficial].
*   **Limitations:** Lossy compression; requires pre-computed codebooks [S1, unofficial].
*   **When to use:** When rendering volumetric data on hardware that supports dependent texture fetches and vector quantization codebooks, and when memory bandwidth is a bottleneck [S1, unofficial].

## Background
Triadic frequency band decomposition, also known as hierarchical quantization scheme, was introduced in the context of compression domain volume rendering. It was presented in a paper titled "Compression Domain Volume Rendering" by researchers associated with the Technical University of Munich (TUM) [S1, unofficial]. The method exploits OpenGL API features on ATI hardware to perform efficient on-chip decoding [S1, unofficial].

## Sources
[S1] Compression Domain Volume Rendering, https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2003/Compression_Domain_Volume_Rendering/vis03-vq.pdf, fetched 2026-10-26 (unofficial)
[S2] EffGS: Efficient and High-Fidelity Gaussian Splatting, https://arxiv.org/abs/2609.39553, fetched 2026-10-29 (unofficial)
