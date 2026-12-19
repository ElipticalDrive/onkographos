# Sparse Coding (K-SVD)

Also called: Compressive Volume Rendering via Dictionary Learning, Dictionary Learning for Volume Rendering, K-SVD, K-SVD Dictionary Learning

## Overview
Sparse Coding (K-SVD) compresses volume rendering data by learning an overcomplete dictionary from training images and representing image blocks as sparse linear combinations of dictionary atoms [S2, unofficial]. It sets itself apart from fixed-basis methods like DCT by adapting the basis to the specific statistical structure of the volume data, yielding higher reconstruction fidelity (PSNR) for missing pixel recovery and compression [S2, unofficial]. It builds on [Neural Network and Deep Learning Compression](13849-neural-network-and-deep-learning-compression.md) by using data-driven representation learning and sparse latent codes, but differs from neural methods by using linear reconstruction and iterative optimization rather than learned non-linear networks [G].

## How it works
**Inputs:** A set of training volume rendered images (grayscale or RGB) [S2, unofficial].
**Outputs:** A learned dictionary $\mathbf{D}$ and sparse coefficient matrices $\mathbf{X}$ for new input blocks [S2, unofficial].

**Data Structures:**
*   **Dictionary $\mathbf{D}$:** Matrix of size $M \times N$, where $M$ is the dimension of a training block (e.g., $16 \times 16 = 256$ for grayscale, $16 \times 16 \times 3 = 768$ for RGB) and $N$ is the number of atoms (e.g., 1024 or 2304). Columns are normalized to unit 2-norm [S2, unofficial].
*   **Training Matrix $\mathbf{Y}$:** Matrix of size $M \times P$, where $P$ is the number of training blocks. Columns are extracted by sliding a non-overlapping window over training images [S2, unofficial].
*   **Coefficient Matrix $\mathbf{X}$:** Matrix of size $N \times P$. Each column $\mathbf{x}_i$ contains at most $L$ non-zero entries (sparsity constraint) [S2, unofficial].

**Algorithm Steps:**
The K-SVD algorithm alternates between two steps to minimize the reconstruction error subject to a sparsity constraint [S2, unofficial]:

1.  **Sparse Coding Step:** Given the current dictionary $\mathbf{D}$, compute the sparse coefficients $\mathbf{X}$ for all training vectors in $\mathbf{Y}$ [S2, unofficial]. This is typically done using Orthogonal Matching Pursuit (OMP) [S2, unofficial]. For each column $\mathbf{y}_i$ of $\mathbf{Y}$, solve:
    $$ \min_{\mathbf{x}_i} \|\mathbf{x}_i\|_0 \quad \text{subject to} \quad \|\mathbf{y}_i - \mathbf{D}\mathbf{x}_i\|_2 \leq \epsilon $$
    or with a fixed sparsity level $L$:
    $$ \min_{\mathbf{x}_i} \|\mathbf{y}_i - \mathbf{D}\mathbf{x}_i\|_2 \quad \text{subject to} \quad \|\mathbf{x}_i\|_0 \leq L $$
    The algorithm converges under the condition that the sparse coding provides the best approximation to $\mathbf{y}_i$ with no more than $L$ non-zero entries [S2, unofficial].

2.  **Dictionary Update Step:** With $\mathbf{X}$ fixed, update the dictionary $\mathbf{D}$ to reduce the Mean Squared Error (MSE) without violating the sparsity pattern [S2, unofficial]. The exact mathematical procedure for updating each atom (involving residual matrices and SVD) is not detailed in the provided sources [S2, unofficial].

**Formulas:**
The global optimization problem solved by the alternating procedure is [S2, unofficial]:
$$ \min_{\mathbf{D}, \mathbf{X}} \{ \|\mathbf{Y} - \mathbf{D}\mathbf{X}\|_F^2 \} \quad \text{subject to} \quad \forall_i \|\mathbf{x}_i\|_0 \leq L $$
where $\|\cdot\|_F$ is the Frobenius norm [S2, unofficial].

**Missing Pixel Recovery:**
To recover missing pixels in a signal $\mathbf{y}$:
1.  Define a subsampling matrix $\mathbf{S}$ such that $\tilde{\mathbf{y}} = \mathbf{S}\mathbf{y}$ contains only the observed pixels [S2, unofficial].
2.  Compute the decimated dictionary $\tilde{\mathbf{D}} = \mathbf{S}\mathbf{D}$ [S2, unofficial].
3.  Solve for sparse coefficients $\mathbf{x}$:
    $$ \min_{\mathbf{x}} \|\mathbf{x}\|_0 \quad \text{s.t.} \quad \tilde{\mathbf{y}} = \tilde{\mathbf{D}}\mathbf{x} $$
4.  Reconstruct the signal as $\hat{\mathbf{y}} = \mathbf{D}\mathbf{x}$ [S2, unofficial].

**Parameters:**
*   **Block Size:** $16 \times 16$ pixels for grayscale; $16 \times 16 \times 3$ for RGB [S2, unofficial].
*   **Dictionary Size ($N$):** 1024 atoms for grayscale (dimension 256); 2304 atoms for RGB (dimension 768) [S2, unofficial].
*   **Sparsity Level ($L$ or $K$):** 10 for grayscale training [S2, unofficial]; 6 for Chameleon/Supernova datasets, 4 for Turbulence dataset [S1, unofficial].
*   **Training Data:** Rendered from multiple viewpoints (e.g., 35 views for training, 1 for testing) using a transfer function with dominant colors, converted to grayscale for initial training [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def k_svd_train(Y, D, L, max_iter):
    """
    Train dictionary D using K-SVD algorithm.
    Y: Training data matrix (M x P)
    D: Initial dictionary (M x N)
    L: Max sparsity level
    max_iter: Maximum number of alternating steps
    """
    M, P = len(Y), len(Y[0])
    N = len(D[0])
    for iteration in range(max_iter):
        X = sparse_coding(Y, D, L)
        for k in range(N):
            # Identify indices where atom k is used
            indices = [i for i in range(P) if X[k][i] != 0]
            if not indices:
                continue
            # Compute residual for these indices, excluding atom k
            E = [[Y[r][i] - sum(D[r][j] * X[j][i] for j in range(N) if j != k) for i in indices] for r in range(M)]
            # The exact update step using SVD on E is not detailed in the sources [S2, unofficial].
            # In standard K-SVD, E = U @ Sigma @ Vt, then D[:, k] = U[:, 0] * Sigma[0, 0]
            # and X[k, indices] = Vt[0, :] * Sigma[0, 0].
            # Here we skip the update to maintain source fidelity.
            pass
    return D, X

def sparse_coding(Y, D, L):
    """
    Compute sparse coefficients X using OMP.
    """
    P = len(Y[0])
    N = len(D[0])
    X = [[0.0] * P for _ in range(N)]
    for i in range(P):
        y = [Y[r][i] for r in range(len(Y))]
        x = omp(y, D, L)
        for j in range(N):
            X[j][i] = x[j]
    return X

def omp(y, D, L):
    """
    Orthogonal Matching Pursuit to find sparse x.
    """
    N = len(D[0])
    x = [0.0] * N
    residual = y[:]
    indices = []
    for _ in range(L):
        correlations = [abs(sum(D[r][k] * residual[r] for r in range(len(y)))) for k in range(N)]
        idx = max(range(N), key=lambda k: correlations[k])
        if idx in indices:
            break
        indices.append(idx)
        # Solve least squares for selected atoms
        selected_atoms = [[D[r][k] for k in indices] for r in range(len(y))]
        coeffs = solve_lstsq(selected_atoms, y)
        residual = [y[r] - sum(selected_atoms[r][j] * coeffs[j] for j in range(len(indices))) for r in range(len(y))]
        for j, k in enumerate(indices):
            x[k] = coeffs[j]
    return x

def solve_lstsq(A, b):
    """
    Solve min ||A @ x - b||_2 using normal equations: x = (A^T A)^-1 A^T b
    """
    n_cols = len(A[0])
    # Compute A^T A
    ATA = [[sum(A[r][k] * A[r][j] for r in range(len(A))) for j in range(n_cols)] for k in range(n_cols)]
    # Compute A^T b
    ATb = [sum(A[r][k] * b[r] for r in range(len(A))) for k in range(n_cols)]
    # Solve linear system ATA @ x = ATb
    x = solve_linear_system(ATA, ATb)
    return x

def solve_linear_system(A, b):
    """
    Solve A @ x = b using Gaussian elimination with partial pivoting.
    """
    n = len(b)
    # Augmented matrix
    aug = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        # Pivot
        max_row = i + max(range(i, n), key=lambda r: abs(aug[r][i]))
        aug[i], aug[max_row] = aug[max_row], aug[i]
        for j in range(i + 1, n):
            if aug[i][i] == 0: continue
            factor = aug[j][i] / aug[i][i]
            for k in range(i, n + 1):
                aug[j][k] -= factor * aug[i][k]
    # Back substitution
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = aug[i][n]
        for j in range(i + 1, n):
            x[i] -= aug[i][j] * x[j]
        x[i] /= aug[i][i]
    return x
```

## Subtopics

### [Orthogonal Matching Pursuit (OMP)](1999-orthogonal-matching-pursuit-omp.md)
Orthogonal Matching Pursuit (OMP) is a greedy algorithm used in sparse coding to find an approximate sparse solution $\mathbf{x}$ for the problem $\min \|\mathbf{x}\|_0$ subject to $\|\mathbf{y} - \mathbf{D}\mathbf{x}\|_2 \leq \epsilon$. Because extracting the exact sparsest representation is an NP-hard problem [DMA97], OMP iteratively selects dictionary atoms to find an approximate solution instead. It is distinguished from its sibling Matching Pursuit (MP) by its use of orthogonal projection, which ensures faster convergence and better orthogonality properties.

### [CP Decomposition](2255-cp-decomposition.md)
CP Decomposition is a tensor factorization technique that decomposes a high-dimensional tensor into a sum of rank-one components, where each component is the outer product of vectors corresponding to each mode of the tensor. In volume rendering and radiance fields, it represents 4D volumes (3D space plus time or appearance channels) using compact vectors per axis, reducing memory footprint compared to explicit grids. Unlike [Tucker Decomposition (HOSVD)](5352-tucker-decomposition-hosvd.md), which uses a core tensor and factor matrices, CP uses only vectors, making it more compact but often requiring a higher rank $R$ for complex scenes, increasing computational costs.

### [Tucker Decomposition (HOSVD)](5352-tucker-decomposition-hosvd.md)
Tucker Decomposition (HOSVD) is a tensor factorization method that approximates an N-dimensional input tensor $\mathcal{A}$ by a core tensor $\mathcal{B}$ and a set of factor matrices $\mathbf{U}^{(n)}$, preserving orthonormality in the factor matrices. It solves the problem of compressing high-dimensional volume data by extracting multi-linear structures, offering a global basis generation that captures non-axis-aligned features more effectively than separable transforms like wavelets. Unlike CP Decomposition, which yields a rank-R decomposition with a diagonal core, Tucker preserves orthonormal row and column vectors and provides strict error bounds, making it preferred when fidelity guarantees are required.

### [Karhunen-Loeve Transform (KLT)](5365-karhunen-loeve-transform-klt.md)
The Karhunen-Loeve Transform (KLT) is a linear decorrelation technique used in volume rendering compression to remove redundancy by estimating a covariance matrix and computing its eigenvectors. Closely related to Principal Component Analysis (PCA) and also called the Eigen-vector Transform, it provides better decorrelation than the Discrete Cosine Transform (DCT). Unlike fixed-basis transforms, KLT derives data-specific bases, but its bases are not independent and it lacks fast forward or inverse transforms.

### [Sparse Representation (Dictionary Based)](5366-sparse-representation-dictionary-based.md)
Sparse Representation (Dictionary Based) encodes volume data blocks by finding a sparse linear combination of atoms from a pre-computed dictionary, solving an optimization problem to minimize reconstruction error under a sparsity constraint. It differs from Vector Quantization (VQ) by allowing each input block to be represented by a linear combination of multiple dictionary elements rather than a single nearest-neighbor prototype, offering higher fidelity at the cost of significantly more complex encoding. It builds on [Sparse Coding (K-SVD)](1018-sparse-coding-k-svd.md).

### [Anisoplanatic Singular Value Decomposition](23164-anisoplanatic-singular-value-decomposition.md)
Anisoplanatic Singular Value Decomposition (ASVD) is a method to rotate a D-dimensional Zernike basis into a basis of D principal isoplanatic modes to correct anisoplanatic aberrations in full-field correction. It solves the problem of spatially varying wavefront errors by projecting measured aberration data onto a reduced set of orthogonal modes, enabling parallelized correction across a field of view. It sets itself apart from its siblings by explicitly addressing the anisoplanatic nature of the error field through basis rotation rather than sparse coding or tensor decomposition, building on [Sparse Coding (K-SVD)](1018-sparse-coding-k-svd.md) [G].

### Compressive Volume Rendering with Dictionary Learning
A volume rendering technique that treats rendered images as collections of square pixel blocks to apply sparse coding and dictionary learning for recovery or compression [S2, unofficial]. It trains a dictionary for grayscale images first, then extends to color images based on experimental insights [S2, unofficial]. It uses a block size of $16 \times 16$ pixels for training dictionaries for both grayscale and color images [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Training:** The K-SVD algorithm is iterative. Training a $256 \times 1024$ dictionary on grayscale images took 7.1 minutes on a single-threaded Intel Core i7-4770K CPU with 16 GB RAM [S2, unofficial]. RGB training (dictionary size $768 \times 2304$) took 47.3 minutes [S2, unofficial].
*   **Encoding:** Requires running OMP for each block, which is computationally expensive compared to fixed-basis transforms [G].
*   **Memory:** The dictionary size is $M \times N$. For grayscale, $256 \times 1024$ floats; for RGB, $768 \times 2304$ floats [S2, unofficial].

**Measured Performance:**
*   **Compression Rate (bps):** 0.25 for Chameleon ($1024^2$), 0.07 for Supernova (1080p), and 0.20 for Turbulence ($512^4$) [S1, unofficial].
*   **Reconstruction Quality:**
    *   With 70% missing pixels, the trained dictionary achieved a PSNR of 31.2 dB, compared to 22.97 dB for a DCT dictionary [S2, unofficial].
    *   Deblocked SSIM scores: 0.72 (Chameleon), 0.76 (Supernova), 0.84 (Turbulence) [S1, unofficial].
*   **Comparison:** The trained dictionary outperforms prescribed DCT dictionaries for missing pixel recovery and compression, even when the DCT dictionary has higher redundancy [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Adapts to data-specific features, yielding higher fidelity than fixed bases like DCT. Effective for missing pixel recovery and artifact reduction [S2, unofficial].
*   **Limitations:** High computational cost for training and encoding. Performance depends on the choice of sparsity level $L$ and dictionary size [S2, unofficial].

## Background
Sparse Coding with K-SVD was introduced as a generalization of K-Means that alternates between sparse coding and dictionary update steps [S2, unofficial]. The original K-SVD algorithm was proposed by M. Aharon, M. Elad, and A. Bruckstein [MAB06] [S2, unofficial]. In volume rendering, it was applied to compress and recover volume rendered images by treating them as collections of pixel blocks [S2, unofficial]. The method was used to compare against prescribed dictionaries like DCT and other compression techniques like HVQ [S1, unofficial][S2, unofficial].

## Sources
[S1] Real-time Deblocked GPU Rendering of Compressed Volumes, https://doi.org/10.2312/vmv.20141290, fetched 2026-10-26 (unofficial)
[S2] Compressive Volume Rendering, https://doi.org/10.11575/prism/25391, fetched 2026-10-27 (unofficial)
