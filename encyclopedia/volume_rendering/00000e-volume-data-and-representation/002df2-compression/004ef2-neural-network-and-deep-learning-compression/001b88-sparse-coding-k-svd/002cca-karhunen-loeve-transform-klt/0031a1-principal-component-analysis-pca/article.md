# Principal Component Analysis (PCA)

Also called: Local PCA, Local Principal Component Analysis (Local PCA), PCA Compression, Principal Component Analysis for Residuals

## Overview
Principal Component Analysis (PCA) is a linear dimensionality reduction technique that finds a subspace maximizing the variance of projected data, assuming sample points lie on or near a linear subspace [S3]. In volume rendering and neural compression, it decorrelates feature channels or residuals to enable efficient storage and transmission by projecting high-dimensional data onto a smaller set of orthogonal principal directions [S2].

## How it works
**Inputs:** A set of input vectors $\{X_i\}_{i=1}^N$ (typically feature voxels or residuals) in $\mathbb{R}^D$ [S3].
**Outputs:** A low-dimensional representation $\{Y_i\}_{i=1}^N$ in $\mathbb{R}^d$ (where $d < D$) and the principal directions (eigenvectors) $\hat{u}_j$ [S3].

**Data Structures:**
1. **Input Matrix $X$**: An $N \times D$ matrix where each row is a sample vector $X_i$ [S3]. In volume rendering contexts, this is reshaped from a 3D grid of non-empty voxels into an $m \times n$ feature matrix [S2].
2. **Covariance Matrix $C$**: A $D \times D$ symmetric matrix computed from the sample points [S3].
3. **Eigenvectors $U$**: A $D \times d$ matrix containing the top $d$ eigenvectors [S3].
4. **Projected Data $Y$**: An $N \times d$ matrix representing the low-dimensional coordinates [S3].

**Steps:**
1. **Reshape Data**: If the input is a 3D grid of features or residuals, reshape it into a 2D feature matrix $X$ of size $m \times n$, where $m$ is the number of non-empty voxels and $n$ is the number of feature channels [S2].
2. **Compute Covariance Matrix**: Calculate the covariance matrix $C$ of the sample points $X_i$ [S3].
   $$ C = \frac{1}{N} \sum_{i=1}^N (X_i - \bar{X})(X_i - \bar{X})^T $$ [G]
3. **Solve Eigenvalue Equation**: Compute the eigenvectors and eigenvalues of $C$ by solving $C\hat{u} = \lambda\hat{u}$ using Singular Value Decomposition (SVD) [S3]. Select the top $d$ eigenvectors $\hat{u}_j$ corresponding to the largest eigenvalues $\lambda_j$ for $j=1, \dots, d$ [S3].
4. **Project Data**: Compute the low-dimensional representation $Y_i$ for each input $X_i$ by taking the inner product with the selected eigenvectors [S3].
   $$ Y_{ij} = X_i \cdot \hat{u}_j $$ [S3]
   In matrix form, if $U_d$ is the $D \times d$ matrix of top eigenvectors: $Y = X U_d$ [S3]. For residual compression specifically, the residual matrix $r_t$ is projected onto the principal directions $V$ as $r_t' = r_t \cdot V$ [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def pca_compress(X: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compress data X using PCA.
    X: numpy array of shape (N, D) - N samples, D dimensions.
    d: int - target dimensionality.
    Returns: Y (compressed data), U_principal (principal directions).
    """
    # Step 1: Center the data (subtract mean)
    mean = np.mean(X, axis=0)
    X_centered = X - mean
    
    # Step 2: Perform SVD on the centered data matrix
    # X_centered = U_svd @ diag(S) @ Vh
    # Vh contains the right singular vectors (V^T), which correspond to the eigenvectors of the covariance matrix [S3].
    U_svd, S, Vh = np.linalg.svd(X_centered, full_matrices=False)
    
    # Step 3: Select top d eigenvectors
    # Vh rows correspond to eigenvectors sorted by descending singular values [S3].
    U_principal = Vh[:d, :]  # Shape (d, D)
    
    # Step 4: Project data onto the principal directions
    # Matches Y = X_centered @ U_principal.T, equivalent to rt' = rt * V [S2]
    Y = X_centered @ U_principal.T
    
    return Y, U_principal

def pca_decompress(Y: np.ndarray, U_principal: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """
    Decompress data Y using PCA.
    Y: numpy array of shape (N, d) - compressed data.
    U_principal: numpy array of shape (d, D) - principal directions.
    mean: numpy array of shape (D,) - mean of original data.
    Returns: X_reconstructed.
    """
    X_reconstructed = Y @ U_principal + mean
    return X_reconstructed
```

**Parameters:**
* $d$: The number of principal components to retain [S3]. Not given in the sources as a fixed value for general PCA, but specific applications suggest values like 15 for SH coefficients [S4].
* Exponent: In the context of structural confidence regularization using PCA results, a heavy-tailed generalized Gaussian prior with an exponent of 1.65 is used [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Non-linearity**: PCA assumes sample points are on or near a linear subspace [S3]. If the data has non-linear structures, PCA fails to preserve the shape faithfully [S3].
* **Computational Cost**: PCA is computationally expensive due to the SVD or eigenvalue decomposition [S3].
* **Mean Centering**: Data must be centered before covariance computation; otherwise, the first component aligns with the mean rather than maximum variance [G].

## Subtopics

### [Clustered Principal Component Analysis (CPCA)](10896-clustered-principal-component-analysis-cpca.md)
Clustered Principal Component Analysis (CPCA) is a compression strategy applied to wavelet coefficients of aggregated interior visibility (AIV) and aggregated boundary visibility (ABV) to reduce memory cost while preserving visual quality, addressing the high memory cost of high-angular-resolution visibility data. It partitions the angular domain into tiles and applies PCA to clusters of tiles covering the same subset of the domain, allowing early culling of visible/occluded tiles. Unlike standard PCA which assumes sample points are on or near a linear subspace globally, CPCA exploits spatial and angular locality by grouping tiles, making it suitable for compressing basis coefficients where global linearity does not hold.

### [PCA-based TSDF Compression](12932-pca-based-tsdf-compression.md)
This method compresses Truncated Signed Distance Field (TSDF) voxel blocks by projecting them onto a low-dimensional feature space defined by principal component vectors derived from a training dataset. It applies the general statistical technique specifically to volumetric TSDF data structures. The approach preserves important structural information while filtering noise, which stabilizes camera tracking against the compressed model.

### [Local-PCA Coordinate System](21147-local-pca-coordinate-system.md)
The Local-PCA Coordinate System constructs a local basis for each initialized center in a 3D Gaussian reconstruction pipeline by performing Principal Component Analysis on its nearest neighbors. It serves as a geometric anchor that adapts projection constraints to the local structure (line-like vs. plane-like) to prevent artifacts in texture-degraded scenes. Unlike standard PCA which assumes global linearity, this method computes a fixed, unweighted covariance for each center to ensure the coordinate system remains stable and is not altered by subsequent volume rendering statistics or consensus weights.

### SH Coefficient Redundancy Analysis
Principal Component Analysis is applied to 27-dimensional Spherical Harmonic (SH) coefficients to select the top-K linear-independent principle components, reducing redundancy in view-dependent appearance modeling [S4]. Analysis indicates SH coefficients are rank-deficient, with performance stabilizing around 15 components, suggesting that a 27-dimensional vector is redundant [S4].

### WPCA-based Anisotropic Kernel Construction
Weighted PCA (WPCA) constructs an anisotropy matrix for fluid particles by performing SVD on a weighted covariance matrix of neighboring particles, generalizing the isotropic kernel to stretch along fluid surface tangents [S5]. It avoids sensitivity to outliers found in traditional PCA due to non-uniform particle distribution in Lagrangian simulations [S5]. If the number of neighboring particles is $\le 20$, the anisotropic kernel is not used [S5]. A scale control factor $s=1400$ is applied to keep particle volume constant [S5].

## Operating characteristics
**Time Complexity:** Computationally expensive due to the Singular Value Decomposition (SVD) or eigenvalue decomposition required to compute the covariance matrix eigenvectors [S3]. A naive implementation of nearest-neighbor search (if used for local PCA) can be $O(N^2 D)$, but sophisticated implementations can optimize this [S3]. The SVD itself is typically $O(\min(mn^2, m^2n))$ for an $m \times n$ matrix [G].

**Memory Complexity:** Requires storing the covariance matrix ($D \times D$) or the full data matrix for SVD [G]. The compressed output requires storing only the top $d$ coefficients and the basis vectors ($D \times d$) [G].

**Measured Performance:**
* For SH coefficients, reducing from 27 to 15 components stabilizes PSNR, indicating efficient compression with minimal quality loss [S4].
* In TSDF compression, it preserves structural information and filters noise [S1, unofficial].

**Strengths:**
* Simple algorithm [S3].
* Solution is a global minimum for the variance maximization problem [S3].
* Effective for decorrelating linearly related features [S2].
* WPCA variant avoids sensitivity to outliers in non-uniform distributions [S5].

**Limitations:**
* Assumes linear subspace; fails on non-linear data [S3].
* Computationally expensive for large datasets [S3].
* Standard PCA is sensitive to outliers in non-uniform distributions (addressed by WPCA) [S5].

**When to Use:**
* When data is approximately linear and dimensionality reduction is needed for compression or visualization [S3].
* When decorrelating feature channels in volume data [S2].
* When constructing local geometric anchors in 3D Gaussian splatting [S1, unofficial].

**When Not to Use:**
* When data has strong non-linear structures [S3].
* When computational resources are extremely limited and approximate methods are acceptable [G].

## Background
Principal Component Analysis (PCA) is a foundational statistical technique for dimensionality reduction [G]. It was widely used in many fields due to its simplicity and global optimality [S3]. In the context of volume rendering and neural graphics, it has been adapted for compressing feature grids [S2], selecting components for Spherical Harmonic coefficients [S4], and estimating neighborhood structural directions for geometric anchoring regularizers [S1, unofficial].

## Sources
[S1] Visibility-Aware Texture Consensus and Local Structural Constraints for 3D Gaussian Reconstruction in Texture- Degraded Scenes, https://doi.org/10.21203/rs.3.rs-10727268/v1, fetched 2026-10-26 (unofficial)
[S2] Neural Residual Radiance Fields for Streamably Free-Viewpoint Videos, https://doi.org/10.1109/cvpr52729.2023.00016, fetched 2026-10-26
[S3] PDF Dimensionality reduction on multi-dimensional transfer functions for ..., https://cseweb.ucsd.edu/~hskim/files/IVS_ivs20106.pdf, fetched 2026-10-27
[S4] Disorder-Invariant Implicit Neural Representation, https://doi.org/10.1109/tpami.2024.3366237, fetched 2026-10-26
[S5] Anisotropic screen space rendering for particle-based fluid simulation, https://zenodo.org/records/10018402, fetched 2026-10-26
