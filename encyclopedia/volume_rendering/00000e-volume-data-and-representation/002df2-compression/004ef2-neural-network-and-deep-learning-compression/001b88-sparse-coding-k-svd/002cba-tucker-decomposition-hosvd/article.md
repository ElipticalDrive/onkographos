# Tucker Decomposition (HOSVD)

Also called: Higher-Order SVD, Higher-Order Singular Value Decomposition, Multilinear SVD

## Overview
Tucker Decomposition (HOSVD) is a tensor factorization method that approximates an N-dimensional input tensor $\mathcal{A}$ by a core tensor $\mathcal{B}$ and a set of factor matrices $\mathbf{U}^{(n)}$, preserving orthonormality in the factor matrices [S1, unofficial][S4, unofficial]. It solves the problem of compressing high-dimensional volume data by extracting multi-linear structures, offering a global basis generation that captures non-axis-aligned features more effectively than separable transforms like wavelets [S2][S3]. Unlike CP Decomposition, which yields a rank-R decomposition with a diagonal core, Tucker preserves orthonormal row and column vectors and provides error bounds, making it preferred when fidelity guarantees are required [S1, unofficial][S4, unofficial].

## How it works
**Inputs:**
- Input tensor $\mathcal{A} \in \mathbb{R}^{I_1 \times I_2 \times \dots \times I_N}$ [S1, unofficial].
- Multilinear rank $(R_1, R_2, \dots, R_N)$, where $R_n \le I_n$ [S1, unofficial]. Typical initial choice is $R_n = I_n / 2$ [S2][S3].

**Outputs:**
- Core tensor $\mathcal{B} \in \mathbb{R}^{R_1 \times R_2 \times \dots \times R_N}$ [S1, unofficial].
- Factor matrices $\mathbf{U}^{(n)} \in \mathbb{R}^{I_n \times R_n}$ for $n=1 \dots N$, with orthonormal columns [S1, unofficial].

**Data Structures:**
- **Tensor Unfolding (Matricization):** $\mathcal{A}$ is reshaped into matrix $A^{(n)} \in \mathbb{R}^{I_n \times (I_1 \dots I_{n-1} I_{n+1} \dots I_N)}$ by stacking mode-$n$ fibers as columns [S1, unofficial].
- **SVD Output:** $A^{(n)} = U^{(n)} \Sigma^{(n)} V^{(n)T}$, where $U^{(n)}$ contains left singular vectors [S1, unofficial].

**Steps:**
1. **Unfold:** For each mode $n \in \{1, \dots, N\}$, unfold $\mathcal{A}$ into $A^{(n)}$ [S1, unofficial].
2. **SVD:** Compute the matrix SVD of $A^{(n)}$ [S1, unofficial]:
   $$A^{(n)} = U^{(n)} \Sigma^{(n)} V^{(n)T}$$
3. **Truncate:** Select the $R_n$ leading left singular vectors from $U^{(n)}$ to form the basis matrix $\mathbf{U}^{(n)} \in \mathbb{R}^{I_n \times R_n}$ [S1, unofficial].
4. **Core Computation:** Compute the core tensor $\mathcal{B}$ by projecting $\mathcal{A}$ onto the transposes of the factor matrices [S1, unofficial]:
   $$\mathcal{B} = \mathcal{A} \times_1 \mathbf{U}^{(1)T} \times_2 \mathbf{U}^{(2)T} \times_3 \cdots \times_N \mathbf{U}^{(N)T}$$
   Element-wise, this is:
   $$b_{r_1 r_2 \dots r_N} = \sum_{i_1=1}^{I_1} \sum_{i_2=1}^{I_2} \dots \sum_{i_N=1}^{I_N} a_{i_1 i_2 \dots i_N} \cdot u_{i_1, r_1}^{(1)} \cdot u_{i_2, r_2}^{(2)} \cdots u_{i_N, r_N}^{(N)}$$
   [S1, unofficial].
5. **Reconstruction (Optional):** The approximation $\hat{\mathcal{A}}$ is given by:
   $$\hat{\mathcal{A}} = \mathcal{B} \times_1 \mathbf{U}^{(1)} \times_2 \mathbf{U}^{(2)} \times_3 \cdots \times_N \mathbf{U}^{(N)}$$
   [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hosvd(tensor_A, ranks):
    """
    Computes the Higher-Order SVD (HOSVD) of a tensor.
    
    Args:
        tensor_A: array of shape (I1, I2, ..., IN)
        ranks: list of integers [R1, R2, ..., RN]
        
    Returns:
        core_B: array of shape (R1, R2, ..., RN)
        U_matrices: list of arrays, where U_matrices[n] has shape (In, Rn)
    """
    N = len(tensor_A.shape)
    U_matrices = []

    # Step 1-3: Compute factor matrices via mode-n SVD
    for n in range(N):
        # Unfold tensor along mode n: A(n) has shape (In, product of all other dimensions)
        # Move mode n to the front, then flatten remaining dimensions
        A_n = tensor_A.moveaxis(n, 0).reshape(tensor_A.shape[n], -1)

        # Compute matrix SVD: A(n) = U * S * V^T
        U, S, Vt = svd(A_n)

        # Truncate to rank Rn: keep leading Rn left singular vectors
        Rn = ranks[n]
        U_truncated = U[:, :Rn]

        U_matrices.append(U_truncated)

    # Step 4: Compute core tensor B = A x1 U1^T x2 U2^T ... xN UN^T
    core_B = tensor_A

    for n in range(N):
        U_T = U_matrices[n].T  # Shape (Rn, In)

        # n-mode product: contract n-th mode of core_B with U_T
        # Move n-th mode to front, flatten rest, multiply, reshape back
        core_B = core_B.moveaxis(n, 0).reshape(core_B.shape[n], -1)
        
        # Matrix multiplication: (Rn, In) @ (In, Rest) -> (Rn, Rest)
        core_B = U_T @ core_B
        
        # Reshape back to tensor shape, replacing n-th dimension with Rn
        new_shape = [U_T.shape[0]] + list(core_B.shape[1:])
        # Restore original axis order
        core_B = core_B.reshape(new_shape).moveaxis(0, n)

    return core_B, U_matrices
```

**Edge Cases and Pitfalls:**
- **Non-uniqueness:** The Tucker decomposition is not unique; core tensor rotations (modifying $\mathcal{B}$ and $\mathbf{U}$ simultaneously) do not affect the model fit [S1, unofficial].
- **Core Size:** Standard HOSVD produces a core tensor $\mathcal{B}$ with the same size as input $\mathcal{A}$ if $R_n = I_n$, and quadratic factor matrices [S1, unofficial].
- **Memory:** Large volumes require memory-mapped files and parallel memory-aligned matrix-matrix multiplications during unfolding and SVD [S2].

## Subtopics

### [Tensor Approximation](5362-tensor-approximation.md)
Tensor Approximation (TA) is a lossy data compression and feature extraction method that represents multidimensional volume data (modeled as an N-th order tensor) as a compact product of a core tensor and N basis matrices. It solves the problem of high storage and bandwidth requirements for large volumetric datasets by reducing data size while preserving essential structural features. Unlike Wavelet Transform (WT), which uses fixed, axis-aligned bases, TA learns data-specific, feature-aligned bases that capture non-axis-aligned structures and multiscale correlations more effectively. It differs from its sibling [Tucker Decomposition (HOSVD)](5352-tucker-decomposition-hosvd.md) by focusing on the general Tucker model framework and its application to volume rendering, whereas HOSVD is a specific algorithm to compute the decomposition.

### [Tensor-Specific Quantization](6775-tensor-specific-quantization.md)
Tensor-Specific Quantization is a fixed bit-length encoding strategy used to compactly represent Tucker decomposition coefficients, thereby reducing disk-to-host-to-device bandwidth during volume rendering. It distinguishes itself from generic floating-point storage by applying uniform linear quantization to factor matrices and logarithmic quantization to the core tensor, a design choice that simplifies parallel decoding on the GPU.

### [Truncated Tensor Decomposition](7540-truncated-tensor-decomposition.md)
Truncated Tensor Decomposition is a rank-reduction technique applied to an existing Tucker decomposition to achieve data compression and interactive level-of-detail rendering[unofficial]. It solves the problem of managing memory and computational cost for large volume datasets by explicitly choosing a multilinear rank $(R_1, R_2, ..., R_N)$ that is smaller than the initial decomposition ranks $(I_1, I_2, ..., I_N)$[unofficial]. It sets itself apart from [Tensor Approximation](5362-tensor-approximation.md) by operating on an already computed decomposition rather than computing it from scratch, and from [Spatial Selectivity](15073-spatial-selectivity.md) by reducing tensor ranks rather than spatial resolution[unofficial]. It differs from [Tucker Thresholding](15071-tucker-thresholding.md) by reducing the dimensions of the core tensor and factor matrices rather than zeroing out small-magnitude elements within a fixed-size core[unofficial].

### [Spatial Selectivity](15073-spatial-selectivity.md)
Spatial Selectivity is a property of Tensor Approximation (TA) that enables the reconstruction of a specific spatial subvolume by selecting a subset of rows from the factor matrices corresponding to the spatial dimensions[unofficial]. It distinguishes itself from sibling methods like Tensor Approximation and Truncated Tensor Decomposition by allowing direct spatial subregion access without full tensor reconstruction or rank reduction[unofficial].

### Tensor Rank Definitions
- **n-rank:** The n-rank of a tensor $\mathcal{A}$, denoted $R_n = \text{rank}_n(\mathcal{A})$, is the dimension of the vector space spanned by mode-n vectors, which are the column vectors of the unfolding $A^{(n)}$ [S1, unofficial].
- **Multilinear Rank:** A higher-order tensor has a multilinear rank $(R_1, R_2, \dots, R_N)$ if its mode-1 rank through mode-N rank are equal to $R_1, R_2, \dots, R_N$ [S1, unofficial].
- **Rank-one Tensor:** A rank-one tensor (Kruskal tensor) is an N-way tensor expressible as the outer product of N vectors: $\mathcal{A} = \mathbf{b}^{(1)} \circ \mathbf{b}^{(2)} \circ \dots \circ \mathbf{b}^{(N)}$ [S1, unofficial].
- **Tensor Rank:** The tensor rank $R = \text{rank}(\mathcal{A})$ is the minimal number of rank-one tensors that yield $\mathcal{A}$ in a linear combination [S1, unofficial]. It always holds that $R_n \le R$ [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Dominated by the SVD computations on unfolded matrices [S1, unofficial]. For an $N$-dimensional tensor $\mathcal{A} \in \mathbb{R}^{I_1 \times \dots \times I_N}$, unfolding along mode $n$ creates a matrix of size $I_n \times (I_1 \dots I_{n-1} I_{n+1} \dots I_N)$ [S1, unofficial]. Not given in the sources.
- **Memory Complexity:** Requires storing the input tensor, all unfolded matrices (temporarily), and the factor matrices [S2]. The core tensor size is $\prod R_n$, and factor matrices total $\sum I_n R_n$ [S4, unofficial]. For large volumes, memory-mapped files are necessary [S2].
- **Performance:** Reconstruction involves tensor-times-matrix products and is designed for the online stage, where fast reconstruction is critical [S4, unofficial].
- **Strengths:** Provides orthonormal bases, error bounds, and captures non-axis-aligned features better than separable transforms [S3][S4, unofficial].
- **Limitations:** Core tensor size equals input size if $R_n = I_n$, requiring truncation for compression [S1, unofficial]. Large volumes require memory-mapped files and parallel memory-aligned matrix-matrix multiplications [S2].

## Background
Tucker Decomposition, also known as the Tucker Model, is a generalization of Principal Component Analysis (PCA) and Matrix SVD to higher-order tensors [S1, unofficial][S4, unofficial]. It was introduced by Hitchcock in 1927 [S1, unofficial]. The Higher-Order SVD (HOSVD) algorithm was formalized by De Lathauwer, De Moor, and Vandewalle in 2000 [S1, unofficial]. In volume rendering, it has been adapted for Tensor Approximation (TA) to enable multiresolution visualization, notably by Suter et al. [SMP13] and Ballester-Ripoll et al. [S4, unofficial].

## Sources
[S1] Interactive Multiresolution and Multiscale Visualization of Large Volume Data, https://doi.org/10.2312/diss.20138322, fetched 2026-10-26 (unofficial)
[S2] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S4] PDF Analysis of Tensor Approximation for Compression-Domain Volume ..., https://www.ifi.uzh.ch/vmml/publications/analysistensorapproximationtalk/tensorapproximation.pdf, fetched 2026-10-29 (unofficial)
[S5] Multiscale Tensor Approximation for Volume Data, https://www.ifi.uzh.ch/dam/jcr:00000000-5bd6-887a-ffff-ffffb737772b/TA_Volumes.pdf, fetched 2026-10-29 (book)
