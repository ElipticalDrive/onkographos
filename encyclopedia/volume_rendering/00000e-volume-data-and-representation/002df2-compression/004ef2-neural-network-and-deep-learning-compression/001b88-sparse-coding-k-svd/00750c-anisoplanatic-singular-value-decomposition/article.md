# Anisoplanatic Singular Value Decomposition

Also called: Anisoplanatic SVD, Principal Isoplanatic Mode Decomposition, Principal isoplanatic modes, SVD of aberration matrix

## Overview
Anisoplanatic Singular Value Decomposition (ASVD) is a method to rotate a D-dimensional Zernike basis into a basis of D principal isoplanatic modes to correct anisoplanatic aberrations in full-field correction [S1, unofficial]. It solves the problem of spatially varying wavefront errors by projecting measured aberration data onto a reduced set of orthogonal modes, enabling parallelized correction across a field of view [S1, unofficial]. It sets itself apart from its siblings by explicitly addressing the anisoplanatic nature of the error field through basis rotation rather than sparse coding or tensor decomposition, building on [Sparse Coding (K-SVD)](1018-sparse-coding-k-svd.md) [G].

## How it works
**Inputs and Outputs:**
- Input: A Zernike matrix $W$ of size $N \times D$, where $N$ is the number of spatial points in the full-field correction data and $D$ is the number of Zernike coefficients (e.g., $D=44$) [S1, unofficial].
- Output: A distilled correction $\Sigma_K$ defined by the $K$ most significant principal isoplanatic modes [S1, unofficial].

**Data Structures:**
- $W$: Matrix of size $N \times D$. Each row represents the Zernike coefficients at a specific spatial point [S1, unofficial].
- $U$: Left singular vectors matrix of size $N \times D$ [S1, unofficial].
- $\Sigma$: Diagonal matrix of size $D \times D$ containing singular values $\sigma_i$ [S1, unofficial].
- $V$: Right singular vectors matrix of size $D \times D$ [S1, unofficial].

**Steps:**
1. Construct the Zernike matrix $W$ from $N$-point full-field correction data [S1, unofficial].
2. Perform Singular Value Decomposition (SVD) on $W$:
   $$W = U \Sigma V^\dagger$$
   where $U$ ($N \times D$), $\Sigma$ ($D \times D$), and $V$ ($D \times D$) are obtained [S1, unofficial].
3. Calculate normalized singular values $\tilde{\sigma}_i$ to determine the relative significance of each mode:
   $$\tilde{\sigma}_i = \frac{\sigma_i}{\sum_j \sigma_j}$$
   [S1, unofficial].
4. Calculate the Shannon entropy $H$ to estimate the information content of the correction:
   $$H = \sum_i \tilde{\sigma}_i \log_2 \tilde{\sigma}_i$$
   [S1, unofficial].
5. Select $K$, the number of principal modes to retain [S1, unofficial]. Zero out diagonal elements of $\Sigma$ beyond index $K$ to obtain $\Sigma_K$ [S1, unofficial].
6. Reconstruct the correction using the modified $\Sigma_K$ [S1, unofficial].

**Parameters:**
- $K$: The number of most significant principal isoplanatic modes to retain. In a 2D experiment, $K=8$ maximized the averaged Strehl ratio $\langle \tilde{S} \rangle$, while $K=5$ captured the essential information content ($H \approx 4.22$) [S1, unofficial].

**Pitfalls:**
- Adding too many principal modes (e.g., $K=D=44$) introduces excess noise, interpreted as stronger variance in higher orders [S1, unofficial].
- Less-significant principal modes (beyond the optimal $K$) contain residual noise from the calibration process [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def anisoplanatic_svd(W, K):
    """
    Perform Anisoplanatic SVD on Zernike matrix W.
    
    Args:
    W: numpy array of shape (N, D), N points, D Zernike coefficients.
    K: int, number of principal modes to retain.
    
    Returns:
    Sigma_K: numpy array of shape (D, D), diagonal matrix with top K singular values.
    U: numpy array of shape (N, D), left singular vectors.
    V: numpy array of shape (D, D), right singular vectors.
    H: float, Shannon entropy of normalized singular values.
    """
    # Step 2: Perform SVD
    U, s, Vh = np.linalg.svd(W, full_matrices=False)
    V = Vh.T
    
    # Step 3: Calculate normalized singular values
    sigma_sum = np.sum(s)
    if sigma_sum == 0:
        raise ValueError("Sum of singular values is zero.")
    sigma_tilde = s / sigma_sum
    
    # Step 4: Calculate Shannon entropy
    H = np.sum(sigma_tilde * np.log2(sigma_tilde))
    
    # Step 5: Zero out diagonal elements beyond K
    Sigma_K = np.zeros((len(s), len(s)))
    Sigma_K[:K, :K] = np.diag(s[:K])
    
    return Sigma_K, U, V, H
```

## Subtopics

### [Orthogonal Matching Pursuit (OMP)](1999-orthogonal-matching-pursuit-omp.md)
A greedy algorithm for sparse approximation. Choose when sparsity is the primary constraint and SVD basis rotation is not required.

### [CP Decomposition](2255-cp-decomposition.md)
Canonical Polyadic decomposition for tensors. Choose when data is naturally multi-dimensional and rank-1 components are desired.

### [Tucker Decomposition (HOSVD)](5352-tucker-decomposition-hosvd.md)
Higher-Order SVD for tensors. Choose when a core tensor with factor matrices is needed for multi-linear compression.

### [Karhunen-Loeve Transform (KLT)](5365-karhunen-loeve-transform-klt.md)
Optimal linear transform for data compression. Choose when minimizing mean squared error for stationary processes is the goal, rather than basis rotation for aberration correction.

### [Sparse Representation (Dictionary Based)](5366-sparse-representation-dictionary-based.md)
Represents signals as sparse linear combinations of dictionary atoms. Choose when the signal has a known sparse structure in a fixed or learned dictionary.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Requires storage for $W$ ($N \times D$), $U$ ($N \times D$), $\Sigma$ ($D \times D$), and $V$ ($D \times D$) [S1, unofficial].
- **Measured Performance:** In a 2D experiment, the principal isoplanatic correction $\Sigma_1$ outperformed all single-point isoplanatic corrections in terms of average Strehl $\langle \tilde{S} \rangle$ [S1, unofficial]. The full correction achieved $\langle \tilde{S} \rangle = 0.78$, with a minimum $\tilde{S}$ of 0.47, and corrected 43% of the SLM’s field of view to $\tilde{S} > 0.8$ [S1, unofficial].
- **Strengths:** Enables full-field, parallelized correction; outperforms single-point isoplanatic corrections; provides an information-theoretic measure of required correction order via entropy [S1, unofficial].
- **Limitations:** Adding too many modes introduces noise; optimal $K$ must be determined experimentally or via entropy thresholding [S1, unofficial].
- **When to use:** When correcting anisoplanatic aberrations in full-field applications like aberration-space holography [S1, unofficial].
- **When not to use:** When the aberration is strictly isoplanatic (constant across the field) or when sparse coding is more appropriate for the data structure [G].

## Background
Anisoplanatic Singular Value Decomposition was introduced in the context of full-volume aberration-space holography [S1, unofficial]. It was developed to address depth-dependent spherical aberrations in two-photon excitation within cuvette-bound solutions, a phenomenon described as "anisovolumism" [S1, unofficial]. The method rotates the Zernike basis into principal isoplanatic modes to optimize the correction achievable with aberration-space holography [S1, unofficial].

## Sources
[S1] Full-volume aberration-space holography, https://arxiv.org/abs/2505.08777v1, fetched 2026-10-26 (unofficial)
