# Karhunen-Loeve Transform (KLT)
Also called: Eigen-vector Transform, PCA-like decorrelation

## Overview
The Karhunen-Loeve Transform (KLT) is a linear decorrelation technique used in volume rendering compression to remove redundancy by estimating a covariance matrix and computing its eigenvectors [S1, S2]. Closely related to Principal Component Analysis (PCA) and also called the Eigen-vector Transform, it provides better decorrelation than the Discrete Cosine Transform (DCT) [S1, S2]. Unlike fixed-basis transforms, KLT derives data-specific bases, but its bases are not independent and it lacks fast forward or inverse transforms [S1, S2].

## How it works
**Inputs and Outputs:**
- **Input:** Data blocks (small volume blocks or feature vectors) from the volume dataset [S1, S2].
- **Output:** Decorrelated coefficients, the covariance matrix, eigenvectors, and compressed indices [S1, S2].

**Data Structures:**
- **Covariance Matrix:** Estimated from the training data blocks to capture statistical dependencies [S1, S2].
- **Eigenvectors:** Computed from the covariance matrix to form the transformation basis [S1, S2].
- **Codebook:** A lookup table storing representative vectors or precomputed partial reprojections to accelerate decoding [S1, S2].

**Steps:**
1. **Block Decomposition:** Subdivide the volume dataset into small, non-overlapping blocks to handle dependent bases and reduce computational complexity [S1, S2].
2. **Covariance Estimation:** Compute the covariance matrix for the data blocks [S1, S2].
3. **Eigendecomposition:** Compute the eigenvectors of the covariance matrix [S1, S2].
4. **Transformation:** Project each data block onto the eigenvectors to obtain decorrelated coefficients [S1, S2].
5. **Vector Quantization (VQ):** Encode the decorrelated coefficients using a codebook [S1, S2]. In multi-band variants, encode residuals iteratively with separate dictionaries for low, band, and high-frequency components [S1].
6. **Precomputation:** To mitigate the computational intensity of the inverse KLT during rendering, precompute partial reprojections and store them in the codebooks instead of raw coefficients [S1].

**Formulas:**
- Covariance matrix: $C = \frac{1}{N} \sum_{i=1}^N (\mathbf{x}_i - \boldsymbol{\mu})(\mathbf{x}_i - \boldsymbol{\mu})^\top$, where $\mathbf{x}_i$ are centered data vectors, $\boldsymbol{\mu}$ is the mean vector, and $N$ is the number of samples [G].
- Forward projection: $\mathbf{y} = \mathbf{V}^\top (\mathbf{x} - \boldsymbol{\mu})$, where $\mathbf{V}$ contains the eigenvectors as columns [G].
- Inverse projection: $\mathbf{x} = \mathbf{V} \mathbf{y} + \boldsymbol{\mu}$ [G].

**Parameters:**
- **Block Size:** Not given in the sources.
- **Threshold for Residual Encoding:** Used in Multi-Band VQ to decide if a residual should be encoded with a secondary dictionary. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Dependent Bases:** The bases are not independent, which complicates fast implementation [S1, S2].
- **Computational Intensity:** The inverse KLT is computationally expensive, necessitating precomputation strategies like storing partial reprojections in codebooks [S1].
- **No Fast Transform:** There are no fast forward or inverse transforms comparable to FFT or DCT, making real-time full decompression challenging [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def klt_compress(data_blocks, codebook_low, codebook_band, codebook_high, threshold):
    # Step 1: Compute mean and center data
    n = len(data_blocks)
    dim = len(data_blocks[0])
    mu = [0.0] * dim
    for block in data_blocks:
        for i in range(dim):
            mu[i] += block[i]
    for i in range(dim):
        mu[i] /= n
        
    centered = [[block[i] - mu[i] for i in range(dim)] for block in data_blocks]
    
    # Step 2: Compute covariance matrix
    C = [[0.0] * dim for _ in range(dim)]
    for block in centered:
        for i in range(dim):
            for j in range(dim):
                C[i][j] += block[i] * block[j]
    for i in range(dim):
        for j in range(dim):
            C[i][j] /= n
            
    # Step 3: Eigendecomposition (standard numerical routine)
    # Returns eigenvalues and eigenvectors sorted descending
    eigenvalues, eigenvectors = standard_eig(C)
    
    # Step 4 & 5: Transform and VQ
    compressed_data = []
    for block in data_blocks:
        x_centered = [block[i] - mu[i] for i in range(dim)]
        # Project onto eigenvectors: y = V^T * x
        y = [sum(eigenvectors[i][k] * x_centered[k] for k in range(dim)) for i in range(dim)]
        
        # Low band VQ
        idx_low, recon_low = find_nearest(y, codebook_low)
        residual = [y[i] - recon_low[i] for i in range(dim)]
        
        # Multi-band residual encoding
        if norm(residual) > threshold:
            idx_band, recon_band = find_nearest(residual, codebook_band)
            residual = [residual[i] - recon_band[i] for i in range(dim)]
            if norm(residual) > threshold:
                idx_high, _ = find_nearest(residual, codebook_high)
                compressed_data.append((idx_low, idx_band, idx_high))
            else:
                compressed_data.append((idx_low, idx_band, None))
        else:
            compressed_data.append((idx_low, None, None))
            
    return compressed_data, C, eigenvectors, mu

def klt_decompress(compressed_indices, codebook_low, codebook_band, codebook_high):
    # Step 6: Retrieve precomputed partial reprojections from codebooks
    # Avoids inverse KLT computation during rendering [S1]
    reconstructed_blocks = []
    for idx_low, idx_band, idx_high in compressed_indices:
        y = list(codebook_low[idx_low])
        if idx_band is not None:
            y = [y[i] + codebook_band[idx_band][i] for i in range(len(y))]
        if idx_high is not None:
            y = [y[i] + codebook_high[idx_high][i] for i in range(len(y))]
        reconstructed_blocks.append(y)
    return reconstructed_blocks

def find_nearest(vector, codebook):
    best_idx, best_dist = -1, float('inf')
    for i, centroid in enumerate(codebook):
        d = sum((vector[j] - centroid[j])**2 for j in range(len(vector)))
        if d < best_dist:
            best_dist, best_idx = d, i
    return best_idx, codebook[best_idx]

def norm(vector):
    return sum(v**2 for v in vector)**0.5

def standard_eig(matrix):
    # Standard eigendecomposition routine [G]
    pass
```

## Subtopics

### [KLT Decompression with VQ](5374-klt-decompression-with-vq.md)
KLT Decompression with VQ accelerates KLT decoding by precomputing partial reprojections during compression and storing them in an auxiliary codebook. It solves the problem of slow KLT reconstruction during visualization by allowing direct lookup of precomputed values, thereby reducing memory pressure and avoiding full decompression of the data. Unlike methods requiring full decompression, this technique reduces memory pressure during rendering because it does not need to fully decompress the data.

### [Principal Component Analysis (PCA)](6565-principal-component-analysis-pca.md)
Principal Component Analysis (PCA) is a linear dimensionality reduction technique that finds a subspace maximizing the variance of projected data, assuming sample points lie on or near a linear subspace. In volume rendering and neural compression, it decorrelates feature channels or residuals to enable efficient storage and transmission by projecting high-dimensional data onto a smaller set of orthogonal principal directions.

### Karhunen-Loeve Transform (KLT) with Multi-Band VQ
A method by Fout and Ma [FM07] that subdivides volume into blocks, applies KLT, and encodes low, band, and high-pass components with separate dictionaries [S1]. It identifies three bands encoded with three separate dictionaries, reducing occupancy for most elements while retaining detail for higher-frequency signals [S1]. The inverse transform is computationally intensive, so partial reprojections are precomputed and stored in codebooks instead of coefficients [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources. The method is noted as computationally intensive, with no fast forward or inverse transforms [S1, S2].
- **Memory Complexity:** Not given in the sources. Requires storing the covariance matrix, eigenvectors, and codebooks [S1, S2].
- **Measured Performance:** Better decorrelation than DCT, leading to higher quality at similar bitrates [S1, S2]. Computational intensity limits real-time full decompression [S1].
- **Scaling:** Block-wise decomposition helps scale to larger volumes but introduces boundary artifacts if blocks are too small or large [S1, S2].
- **Strengths:** Optimal decorrelation for Gaussian-like data; better quality than DCT [S1, S2].
- **Limitations:** No fast forward/inverse transforms; dependent bases; computationally intensive inverse transform [S1, S2].
- **When to Use:** Offline compression where quality is prioritized over decompression speed; when combined with VQ and precomputed reprojections [S1, S2].
- **When Not to Use:** Real-time rendering without precomputed reprojections; data with non-stationary statistics across large regions [S1, S2].

## Background
The Karhunen-Loeve Transform was selected by Fout et al. [FM07] for better quality decorrelation in volume rendering compression [S1]. It is closely related to PCA and is also referred to as the eigen-vector transform [S1, S2].

## Sources
[S1] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
