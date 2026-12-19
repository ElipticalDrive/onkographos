# Truncated Tensor Decomposition

Also called: Low-Rank Approximation via Truncation, Rank Truncation, Rank-reduced tensor decomposition, Tucker Truncation

## Overview
Truncated Tensor Decomposition is a rank-reduction technique applied to an existing Tucker decomposition to achieve data compression and interactive level-of-detail rendering [S1, S3, unofficial]. It solves the problem of managing memory and computational cost for large volume datasets by explicitly choosing a multilinear rank $(R_1, R_2, ..., R_N)$ that is smaller than the initial decomposition ranks $(I_1, I_2, ..., I_N)$ [S1, unofficial]. It sets itself apart from [Tensor Approximation](5362-tensor-approximation.md) by operating on an already computed decomposition rather than computing it from scratch, and from [Spatial Selectivity](15073-spatial-selectivity.md) by reducing tensor ranks rather than spatial resolution [S1, S3, unofficial]. It differs from [Tucker Thresholding](15071-tucker-thresholding.md) by reducing the dimensions of the core tensor and factor matrices rather than zeroing out small-magnitude elements within a fixed-size core [S3, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A full Tucker decomposition of an $N$-dimensional tensor $\mathcal{A}$, consisting of factor matrices $\mathbf{U}^{(n)} \in \mathbb{R}^{I_n \times R_n}$ for $n=1 \dots N$, and a core tensor $\mathcal{B} \in \mathbb{R}^{R_1 \times R_2 \times \dots \times R_N}$ [S1, unofficial][S2].
- Target Ranks: A tuple of desired lower ranks $(K_1, K_2, \dots, K_N)$ where $K_n < R_n$ for all $n$ [S1, unofficial][S2].
- Output: A rank-reduced approximation $\tilde{\mathcal{A}}$ defined by truncated factor matrices $\mathbf{U}_k^{(n)}$ and a truncated core tensor $\mathcal{B}_k$ [S2].

**Data Structures:**
- Factor Matrices: Each $\mathbf{U}^{(n)}$ is stored as a 2D array of size $I_n \times R_n$ [S1, unofficial]. The truncated version $\mathbf{U}_k^{(n)}$ retains the first $K_n$ columns [S2].
- Core Tensor: Stored as an $N$-dimensional array of size $R_1 \times \dots \times R_N$ [S1, unofficial]. The truncated version $\mathcal{B}_k$ is the sub-block of size $K_1 \times \dots \times K_N$ [S2].

**Steps:**
1. **Initialization**: Start with the full Tucker decomposition $\mathcal{A} \approx \mathcal{B} \times_1 \mathbf{U}^{(1)} \times_2 \mathbf{U}^{(2)} \times_3 \cdots \times_N \mathbf{U}^{(N)}$ [S1, unofficial].
2. **Truncation**: For each mode $n$ from 1 to $N$:
   a. Extract the first $K_n$ columns from $\mathbf{U}^{(n)}$ to form $\mathbf{U}_k^{(n)} \in \mathbb{R}^{I_n \times K_n}$ [S2].
   b. Extract the sub-block of $\mathcal{B}$ corresponding to indices $1 \dots K_1$ in mode 1, $1 \dots K_2$ in mode 2, ..., $1 \dots K_N$ in mode $N$ to form $\mathcal{B}_k \in \mathbb{R}^{K_1 \times K_2 \times \dots \times K_N}$ [S2].
3. **Reconstruction**: The approximated tensor is given by:
   $$ \tilde{\mathcal{A}} = \mathcal{B}_k \times_1 \mathbf{U}_k^{(1)} \times_2 \mathbf{U}_k^{(2)} \times_3 \cdots \times_N \mathbf{U}_k^{(N)} $$
   This minimizes the least-squares cost function:
   $$ \widetilde{\mathcal{A}} = \arg \min_{\tilde{\mathcal{A}}} \left\| \mathcal{A} - \tilde{\mathcal{A}} \right\|^2 $$
   [S1, unofficial].

**Parameters:**
- Target Ranks $(K_1, \dots, K_N)$: Typically chosen to be significantly smaller than initial ranks to achieve compression [S1, unofficial]. In practice, the first few principal components define most of the variability, so low $K_n$ values often preserve major structures while eliminating negligible components [S1, unofficial].

**Edge Cases and Pitfalls:**
- **CP Decomposition**: Truncation cannot be applied directly to CP decomposition produced by Alternating Least Squares (ALS) because it lacks the all-orthogonality property of the Tucker core [S1, unofficial].
- **Progressive Truncation**: Truncation can be performed ex post (after full decomposition) due to the all-orthogonality of the Tucker core, allowing progressive choice of lower ranks [S1, unofficial]. Alternatively, one can start with the desired low rank initially [S1, unofficial].
- **Precision**: Selecting different ranks selects different features; reducing ranks too aggressively may remove important details [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def truncated_tensor_decomposition(factor_matrices, core_tensor, target_ranks):
    """
    Performs rank truncation on a Tucker decomposition.
    
    Args:
        factor_matrices: List of N matrices U^(n), each of shape (I_n, R_n).
        core_tensor: N-dimensional array of shape (R_1, R_2, ..., R_N).
        target_ranks: List of N integers (K_1, K_2, ..., K_N) where K_n < R_n.
        
    Returns:
        truncated_factors: List of N matrices of shape (I_n, K_n).
        truncated_core: N-dimensional array of shape (K_1, K_2, ..., K_N).
    """
    truncated_factors = []
    n_modes = len(factor_matrices)
    
    # Truncate factor matrices
    for n in range(n_modes):
        K_n = target_ranks[n]
        # Take the first K_n columns of U^(n)
        U_k = factor_matrices[n][:, :K_n]
        truncated_factors.append(U_k)
        
    # Truncate core tensor
    # Extract sub-block defined by indices 0..K_1-1, 0..K_2-1, etc.
    slices = tuple(slice(0, k) for k in target_ranks)
    truncated_core = core_tensor[slices]
    
    return truncated_factors, truncated_core
```

## Subtopics

### [Adaptive Rank Selection via Binary Search](9822-adaptive-rank-selection-via-binary-search.md)
Determines optimal ranks $(R_1, R_2, R_3)$ per block using binary search to balance compression and PSNR.

### [Rank-Residual Learning](13305-rank-residual-learning.md)
Training strategy that simulates SVD low-rank approximation by training multiple truncation levels in parallel with rank-residual loss.

### [Tucker Thresholding](15071-tucker-thresholding.md)
Post-processing technique that zeros out small core elements and uses entropy encoding, operating on values rather than dimensions.

### [Tensor Rank Reduction](15445-tensor-rank-reduction.md)
Reconstructs full-resolution volume at coarser scales by selecting subset of columns, maintaining voxel grid while discarding high-frequency details.

## Operating characteristics
- **Time Complexity**: The truncation step is very fast to apply compared to the initial decomposition [S3, unofficial]. Not given in the sources.
- **Memory Complexity**: Reduces storage requirements by lowering the dimensions of the factor matrices and core tensor, with the compression ratio depending on how much smaller $K_n$ are relative to $R_n$ [S1, unofficial]. Not given in the sources.
- **Performance**: Allows interactive level-of-detail rendering by quickly switching between different rank approximations [S3, unofficial].
- **Strengths**: Fast to apply ex post; effective for compressing data where principal components decay rapidly [S1, S3, unofficial].
- **Limitations**: Not applicable to CP decomposition; requires an initial full Tucker decomposition; aggressive truncation may lose significant details if ranks are too low [S1, S3, unofficial].

## Background
Truncated Tensor Decomposition builds on the Tucker model (HOSVD) and leverages the all-orthogonality property of the core tensor, a concept rooted in multilinear algebra [De Lathauwer et al., 2000a] cited in [S1, unofficial]. It is widely used in compression-domain volume rendering to enable interactive visualization of large datasets by providing a mechanism for adaptive level-of-detail [S1, S3, unofficial].

## Sources
[S1] Interactive Multiresolution and Multiscale Visualization of Large Volume Data, https://doi.org/10.2312/diss.20138322, fetched 2026-10-26 (unofficial)
[S2] An Algorithm for Choosing Optimal Rank in Tensor Approximation of Multi-Resolution Volume Rendering, https://doi.org/10.12677/csa.2018.811183, fetched 2026-10-26
[S3] PDF Analysis of Tensor Approximation for Compression-Domain Volume ..., https://www.ifi.uzh.ch/vmml/publications/analysistensorapproximationtalk/tensorapproximation.pdf, fetched 2026-10-29 (unofficial)
