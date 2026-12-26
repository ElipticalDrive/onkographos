# Tensor Approximation
Also called: Tucker Model, Tucker formulation, Tucker Approximation, Tucker decomposition, Tucker Tensor Approximation

## Overview
Tensor Approximation (TA) is a lossy data compression and feature extraction method that represents multidimensional volume data (modeled as an N-th order tensor) as a compact product of a core tensor and N basis matrices [S1, unofficial][S2, unofficial][S4][S8, book]. It solves the problem of high storage and bandwidth requirements for large volumetric datasets by reducing data size while preserving essential structural features [S1, unofficial][S2, unofficial]. Unlike Wavelet Transform (WT), which uses fixed, axis-aligned bases, TA learns data-specific, feature-aligned bases that capture non-axis-aligned structures and multiscale correlations more effectively [S4][S7, unofficial][S8, book]. It differs from its sibling [Tucker Decomposition (HOSVD)](5352-tucker-decomposition-hosvd.md) by focusing on the general Tucker model framework and its application to volume rendering, whereas HOSVD is a specific algorithm to compute the decomposition [S3][S8, book].

## How it works
**Inputs and Outputs:**
*   **Input:** An N-th order tensor $\mathbf{A} \in \mathbb{R}^{I_1 \times I_2 \times \dots \times I_N}$ representing the volume data (e.g., a 3D volume where $N=3$) [S1, unofficial][S4][S7, unofficial].
*   **Output:** A compressed representation consisting of:
    *   A core tensor $\mathbf{B} \in \mathbb{R}^{R_1 \times R_2 \times \dots \times R_N}$ [S4][S7, unofficial][S8, book].
    *   $N$ basis (factor) matrices $\mathbf{U}^{(n)} \in \mathbb{R}^{I_n \times R_n}$ for $n=1, \dots, N$ [S4][S7, unofficial][S8, book].
    *   The approximation $\tilde{\mathbf{A}}$ is reconstructed from these components [S1, unofficial][S8, book].

**Data Structures:**
*   **Core Tensor $\mathbf{B}$:** A dense N-dimensional array of size $R_1 \times \dots \times R_N$. It contains coefficients indicating the interaction between the components of the basis matrices [S4][S8, book].
*   **Basis Matrices $\mathbf{U}^{(n)}$:** Each matrix has dimensions $I_n \times R_n$. It contains $R_n$ column vectors, each of length $I_n$, representing the learned basis for mode $n$ [S4][S7, unofficial][S8, book].
*   **Rank Parameters:** $R_n$ is the reduced rank for mode $n$, where $R_n \le I_n$. Typically, $R_n$ is chosen experimentally or as a fraction of $I_n$ (e.g., $R_n = I_n/2$) [S4][S8, book].

**Formulas:**
The Tucker model approximates $\mathbf{A}$ as the multilinear product of the core tensor and the basis matrices [S2, unofficial][S4][S7, unofficial][S8, book]:
$$ \tilde{\mathbf{A}} = \mathbf{B} \times_1 \mathbf{U}^{(1)} \times_2 \mathbf{U}^{(2)} \cdots \times_N \mathbf{U}^{(N)} $$
where $\times_n$ denotes the n-mode product [S3][S8, book].

The n-mode product between a tensor $\mathbf{X}$ and a matrix $\mathbf{U}$ is defined via unfolding (matricization) [S1, unofficial][S3]:
$$ \mathbf{Y} = \mathbf{X} \times_n \mathbf{U} \iff \mathbf{Y}^{(n)} = \mathbf{U} \mathbf{X}^{(n)} $$
where $\mathbf{X}^{(n)}$ is the mode-n unfolding of $\mathbf{X}$ into a matrix [S3].

The voxel-wise reconstruction formula for an element $\tilde{a}_{i_1 i_2 \dots i_N}$ is [S3][S7, unofficial]:
$$ \tilde{a}_{i_1 i_2 \dots i_N} = \sum_{r_1=1}^{R_1} \sum_{r_2=1}^{R_2} \dots \sum_{r_N=1}^{R_N} b_{r_1 r_2 \dots r_N} \cdot u_{i_1 r_1}^{(1)} \cdot u_{i_2 r_2}^{(2)} \cdots u_{i_N r_N}^{(N)} $$

**Parameters:**
*   **Ranks ($R_1, \dots, R_N$):** User-defined parameters controlling the compression ratio and feature preservation. Lower ranks remove small-scale features, acting as a feature filter rather than simple blurring [S3][S5][S8, book].
*   **Compression Ratio (CR):** Defined as the ratio of original elements to compressed elements [S2, unofficial]:
    $$ CR = \frac{\prod_{i=1}^N I_i}{\prod_{i=1}^N R_i + \sum_{i=1}^N (I_i \times R_i)} $$
    Typical values: For a 3D volume, CR > 60:1 with <5% error is achievable [S2, unofficial].

**Steps:**
1.  **Unfolding:** Reorganize the input tensor $\mathbf{A}$ into matrices (unfoldings) along each mode for computation [S1, unofficial].
2.  **Initialization:** Calculate initial basis matrices $\mathbf{U}^{(n)}_0$ using the Higher-Order SVD (HOSVD) algorithm. $\mathbf{U}^{(n)}_0$ consists of the left singular vectors of the mode-n unfolding of $\mathbf{A}$ [S2, unofficial][S3].
3.  **Optimization (Decomposition):** Compute the core tensor $\mathbf{B}$ and refined basis matrices $\mathbf{U}^{(n)}$ using an iterative algorithm such as Higher-Order Orthogonal Iteration (HOOI) or Alternating Least Squares (ALS) [S2, unofficial][S3].
    *   HOOI directly obtains a reduced-rank decomposition, avoiding the suboptimal truncation of HOSVD results [S3].
    *   The core tensor is calculated as: $\mathbf{B} = \mathbf{A} \times_1 \mathbf{U}^{(1)T} \times_2 \mathbf{U}^{(2)T} \cdots \times_N \mathbf{U}^{(N)T}$ [S2, unofficial].
    *   Optimization step: Permute the order of modes such that $R_1$ has the smallest rank for overall best performance [S4].
4.  **Rank Reduction:** Truncate the decomposition by selecting the desired ranks $R_n \le I_n$. This removes redundancy and achieves data reduction [S5][S8, book].
5.  **Reconstruction:** Reconstruct the volume $\tilde{\mathbf{A}}$ from the truncated $\mathbf{B}$ and $\mathbf{U}^{(n)}$ using the n-mode product formula [S1, unofficial][S8, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def unfold(tensor, mode):
    """Unfolds tensor along mode n into a matrix."""
    axes = list(range(tensor.ndim))
    axes.remove(mode)
    axes.insert(0, mode)
    return tensor.transpose(axes).reshape(tensor.shape[mode], -1)

def fold(matrix, mode, original_shape):
    """Folds matrix back into tensor along mode n."""
    tensor = matrix.reshape(original_shape[mode], *[s for i, s in enumerate(original_shape) if i != mode])
    axes = list(range(tensor.ndim))
    axes.remove(0)
    axes.insert(mode, 0)
    return tensor.transpose(axes)

def svd(matrix):
    """Standard SVD: returns U, S, V such that matrix = U @ diag(S) @ V."""
    return np.linalg.svd(matrix, full_matrices=False)

def tensor_approximation_decomposition(tensor_A, target_ranks, max_iter=10):
    """
    Decomposes tensor A into core B and basis matrices U using HOOI.
    tensor_A: N-dimensional numpy array of shape (I1, I2, ..., IN)
    target_ranks: list of integers [R1, R2, ..., RN]
    Returns: core_B, basis_matrices_U
    """
    N = tensor_A.ndim
    I = tensor_A.shape
    U = [np.eye(I[n]) for n in range(N)]
    
    # Step 1: HOSVD initialization
    for n in range(N):
        A_unfolded = unfold(tensor_A, n)
        U_mat, _, _ = svd(A_unfolded)
        U[n] = U_mat[:, :target_ranks[n]]
        
    # Step 2: HOOI iterations
    for iteration in range(max_iter):
        for n in range(N):
            # Compute core B using current U matrices
            B = tensor_A
            for m in range(N):
                B = mode_multiply(B, U[m].T, m)
            
            # Unfold B along mode n
            B_unfolded = unfold(B, n)
            # SVD to update U_n
            U_mat, _, _ = svd(B_unfolded)
            U[n] = U_mat[:, :target_ranks[n]]
            
    # Step 3: Compute final core tensor
    B = tensor_A
    for n in range(N):
        B = mode_multiply(B, U[n].T, n)
        
    return B, U

def mode_multiply(tensor_X, matrix_U, mode):
    """Computes n-mode product Y = X x_n U."""
    X_unfolded = unfold(tensor_X, mode)
    Y_unfolded = matrix_U @ X_unfolded
    Y = fold(Y_unfolded, mode, tensor_X.shape)
    return Y

def tensor_approximation_reconstruction(core_B, basis_matrices_U):
    """
    Reconstructs the volume from the Tucker components.
    Uses optimized n-mode product order for performance.
    """
    N = len(basis_matrices_U)
    result = core_B
    for n in range(N):
        result = mode_multiply(result, basis_matrices_U[n].T, n)
    return result
```

## Subtopics

### [Hierarchical Tensor-based Transform](5369-hierarchical-tensor-based-transform.md)
A method that recursively partitions the domain into blocks, applying TA to each. It represents the volume as a summation of incomplete tensor approximations across resolution levels, handling residuals between levels.

### [Tensor Times Matrix (TTM) Reconstruction](7404-tensor-times-matrix-ttm-reconstruction.md)
A GPU-accelerated reconstruction method that refactors the n-mode product into memory-efficient kernel calls, reducing per-voxel complexity from $O(R^3)$ to $O(R)$.

### [Tensor-Train (TT) Decomposition](14059-tensor-train-tt-decomposition.md)
A factorization into a sequence of 2D/3D cores (TT cores) that avoids the exponential parameter growth of dense cores, suitable for high-dimensional data.

### [Tensor Approximation Decomposition via HOOI](15433-tensor-approximation-decomposition-via-hooi.md)
Specifies the HOOI iterative optimization procedure used to compute the basis matrices and core tensor, avoiding suboptimal truncation.

### [Rank-1 Tensor Approximation](20719-rank-1-tensor-approximation.md)
The fundamental building block representing a tensor as a single outer product of vectors, used as a component in higher-rank approximations.

## Operating characteristics
*   **Time Complexity:**
    *   Decomposition: Dominated by SVDs on unfolded matrices. HOOI is iterative [S2, unofficial][S3].
    *   Reconstruction: Naive progressive reconstruction is $O(R_1 R_2 R_3 I_1 I_2 I_3)$ [S4]. Optimized TTM reconstruction is $O(R_1 I_1 I_2 I_3)$ or linear in rank $O(R)$ per voxel [S3][S4].
*   **Memory Complexity:** The storage size is $O(R_1 R_2 R_3 + R_1 I_1 + R_2 I_2 + R_3 I_3)$ for 3D volumes [S4].
*   **Performance:** Achieves compression ratios >60:1 for 3D steady flow data and >70:1 for 4D unsteady flow data with <5% error [S2, unofficial]. For 3D data, SVD achieves ~5.4:1 at 5% error, while TD achieves ~60:1; for 4D data, SVD achieves ~4.0:1 while TD achieves ~70:1 [S2, unofficial].
*   **Strengths:** Captures non-axis-aligned features better than wavelets; highlights specific structural features at different scales by adjusting rank; compact representation [S3][S4][S7, unofficial].
*   **Limitations:** Block boundaries become apparent at low ranks in brick-based implementations; artifacts can be alleviated by interpolation at the cost of rendering time [S3]. Computational time for decomposition can be high [S2, unofficial].
*   **When to use:** Interactive visualization of massive volumes where feature preservation and compression are critical; transferring large CAE data [S2, unofficial][S3][S5].
*   **When not to use:** When random noise statistics are the primary concern (WT may be better) [S8, book].

## Background
Tensor Approximation is a higher-order extension of Singular Value Decomposition (SVD) and Principal Component Analysis (PCA) [S1, unofficial][S3][S4]. It was applied to volume data compression and visualization in the early 2010s, with notable work by Suter et al. [S4] and Wu et al. [S1, unofficial][S3]. It is used in Direct Volume Rendering (DVR) for interactive exploration of large datasets [S3][S5].

## Sources
[S1] Interactive Multiresolution and Multiscale Visualization of Large Volume Data, https://doi.org/10.2312/diss.20138322, fetched 2026-10-26 (unofficial)
[S2] A Study on the Compression of Voxel Simulation Results Using Tensor Decomposition, http://www.sapub.org/global/showpaperpdf.aspx?doi=10.5923/j.jmea.20160605.01, fetched 2026-10-26 (unofficial)
[S3] PDF Interactive Multiscale Tensor Reconstruction for Multiresolution Volume ..., https://ics.uci.edu/~gopi/SamplePubs/MultiscaleTensorVis.pdf, fetched 2026-10-26
[S4] Application of Tensor Approximation to Multiscale Volume Feature Representations, https://doi.org/10.2312/pe/vmv/vmv10/203-210, fetched 2026-10-26
[S5] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S6] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S7] PDF Tensor Approximation Properties for Multiresolution and ... - UZH, https://www.ifi.uzh.ch/dam/jcr:00000000-4c65-90f4-0000-00006dc77a03/TA_Poster.pdf, fetched 2026-10-29 (unofficial)
[S8] Multiscale Tensor Approximation for Volume Data, https://www.ifi.uzh.ch/dam/jcr:00000000-5bd6-887a-ffff-ffffb737772b/TA_Volumes.pdf, fetched 2026-10-29 (book)
