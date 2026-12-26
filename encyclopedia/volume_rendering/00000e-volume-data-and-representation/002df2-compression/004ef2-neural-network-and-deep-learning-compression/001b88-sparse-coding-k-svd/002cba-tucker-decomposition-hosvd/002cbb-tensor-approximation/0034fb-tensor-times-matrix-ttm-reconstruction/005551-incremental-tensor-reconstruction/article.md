# Incremental Tensor Reconstruction

Also called: Incremental Reconstruction, Incremental TTM Reconstruction, Rearranged Summation TTM Reconstruction

## Overview
Incremental Tensor Reconstruction computes the outer-products of basis matrices and core tensor entries by rearranging the summation order to reduce computational complexity from $O(R_1 \cdot R_2 \cdot R_3 \cdot I_1 \cdot I_2 \cdot I_3)$ to $O(R_1 \cdot I_1 \cdot I_2 \cdot I_3)$ [S1]. It builds on [Tensor Times Matrix (TTM) Reconstruction](7404-tensor-times-matrix-ttm-reconstruction.md) by applying the rearranged summation to the Tucker decomposition model [S1]. It sets itself apart from [Partial Decoding](14061-partial-decoding.md) by focusing on the algebraic rearrangement of the full summation to minimize floating-point operations rather than skipping data blocks [G].

## How it works
**Inputs:**
*   Core tensor $B$ of size $R_1 \times R_2 \times R_3$ [S1].
*   Basis matrices $U^{(1)} \in \mathbb{R}^{I_1 \times R_1}$, $U^{(2)} \in \mathbb{R}^{I_2 \times R_2}$, $U^{(3)} \in \mathbb{R}^{I_3 \times R_3}$ [S1].
*   Output volume dimensions $I_1, I_2, I_3$ [S1].

**Outputs:**
*   Reconstructed volume $A_f \in \mathbb{R}^{I_1 \times I_2 \times I_3}$ [S1].

**Data Structures:**
*   $B$: Stored as a 3D array of size $R_1 \times R_2 \times R_3$ [S1].
*   $U^{(k)}$: Stored as matrices of size $I_k \times R_k$ [S1].
*   $A_f$: Output buffer of size $I_1 \times I_2 \times I_3$, initialized to zero [G].

**Steps:**
1.  **Permutation:** Permute the modes such that the first mode index corresponds to the smallest rank $R_1$ to achieve best performance [S1].
2.  **Initialization:** Allocate $A_f$ and zero-initialize it [G].
3.  **Inner Summation (Mode 3):** For each $r \in [0, R_1-1]$ and $s \in [0, R_2-1]$, compute a weighted sum of the columns of $U^{(3)}$ using the core tensor slice $B[r, s, :]$ [S1].
4.  **Middle Summation (Mode 2):** Accumulate the outer products of the columns of $U^{(2)}$ with the weighted sums from step 3 into an intermediate matrix [G].
5.  **Outer Summation (Mode 1):** Accumulate the outer products of the columns of $U^{(1)}$ with the intermediate matrix into $A_f$ [G].

**Formula:**
The reconstruction is defined by the rearranged summation [S1]:
$$ A_f = \sum_{r=1}^{R_1} U^{(1)}[:, r] \otimes \left( \sum_{s=1}^{R_2} U^{(2)}[:, s] \otimes \left( \sum_{t=1}^{R_3} B[r, s, t] \cdot U^{(3)}[:, t] \right) \right) $$

**Parameters:**
*   $R_1, R_2, R_3$: Ranks of the Tucker decomposition. To achieve best performance, $R_1$ should be the smallest rank [S1].
*   Typical values: Ranks are chosen based on visual accuracy or error thresholds. A common starting point is $R_n = I_n / 2$ for the first level, with subsequent steps dividing $R_n$ by 2 progressively [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Accumulating many small outer products can lead to floating-point precision loss. Use double precision for accumulation if high dynamic range is required [G].
*   **Memory:** The intermediate storage for the weighted sums and the intermediate matrix must fit in cache or local memory to avoid bandwidth bottlenecks. The intermediate matrix requires $I_2 \cdot I_3$ space [G].
*   **Degenerate Input:** If any $R_k = 0$, the output is zero. If $I_k < R_k$, the basis matrix columns exceed the volume dimension, which is invalid for standard reconstruction [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def zeros(shape):
    """Helper to allocate zero-initialized arrays."""
    if isinstance(shape, int):
        return [0.0] * shape
    elif len(shape) == 2:
        return [[0.0] * shape[1] for _ in range(shape[0])]
    elif len(shape) == 3:
        return [[[0.0] * shape[2] for _ in range(shape[1])] for _ in range(shape[0])]

def incremental_tensor_reconstruction(B, U1, U2, U3, I1, I2, I3):
    """
    Reconstructs volume Af from Tucker core B and basis matrices U1, U2, U3.
    Assumes modes are permuted such that U1 has the smallest rank R1 [S1].
    Indices are 0-based.
    """
    R1, R2, R3 = len(B), len(B[0]), len(B[0][0])
    Af = zeros((I1, I2, I3))

    for r in range(R1):
        # Compute intermediate matrix Mr of size I2 x I3
        Mr = zeros((I2, I3))

        for s in range(R2):
            # Compute weighted sum of U3 columns for fixed r, s
            V_rs = zeros(I3)
            for t in range(R3):
                weight = B[r][s][t]
                for i3 in range(I3):
                    V_rs[i3] += weight * U3[i3][t]

            # Outer product of U2[:, s] and V_rs
            for i2 in range(I2):
                u2_val = U2[i2][s]
                for i3 in range(I3):
                    Mr[i2][i3] += u2_val * V_rs[i3]

        # Outer product of U1[:, r] and Mr, added to Af
        for i1 in range(I1):
            u1_val = U1[i1][r]
            for i2 in range(I2):
                for i3 in range(I3):
                    Af[i1][i2][i3] += u1_val * Mr[i2][i3]

    return Af
```

## Subtopics

### Progressive Tensor Approximation Reconstruction
A technique to generate reconstructions at coarser or finer resolutions by eliminating the least significant columns of the basis matrices and corresponding data entries in the core tensor from a single initial tensor decomposition [S1]. It leverages the natural order in the rank-space where ranks with higher impact are ordered first [S1]. The approximation at rank $R_k$ is recursively defined as $A_{f_{R_k}} = \sum_{r_1=1}^{R_k} \dots \sum_{r_N=1}^{R_k} B[r_1, \dots, r_N] \cdot U^{(1)}[r_1] \otimes \dots \otimes U^{(N)}[r_N] = A_{f_{R_{k-1}}} + \sum_{r_k=R_{k-1}}^{R_k} B[\dots] \cdot U^{(1)}[\dots] \otimes \dots \otimes U^{(N)}[\dots]$ [S1]. This allows variable rank reconstruction using any index subranges $r_k \in 1 \dots \le R_k$ without recomputing the decomposition [S1]. Ranks are typically chosen as $R_n = I_n/2$ for the first level, then divided by 2 progressively for subsequent steps [S1].

## Operating characteristics
**Time Complexity:** $O(R_1 \cdot I_1 \cdot I_2 \cdot I_3)$ [S1]. This is a significant reduction from the naive $O(R_1 \cdot R_2 \cdot R_3 \cdot I_1 \cdot I_2 \cdot I_3)$ [S1].
**Space Complexity:** $O(R_1 \cdot R_2 \cdot R_3 + R_1 \cdot I_1 + R_2 \cdot I_2 + R_3 \cdot I_3)$ [S1]. This contrasts with the $O(I_1 \cdot I_2 \cdot I_3)$ space of the original uncompressed volume [S1].
**Performance:** The method is optimized for execution by rearranging summation order to maximize data reuse and minimize intermediate storage [S1]. Performance is best when $R_1$ is the smallest rank [S1].
**Strengths:** Linear growth of computational cost with respect to the volume dimensions $I_1, I_2, I_3$ (scaled by $R_1$), enabling efficient reconstruction of large volumes from compressed representations [S1]. Supports progressive/multiscale rendering without additional decomposition [S1].
**Limitations:** Requires the tensor decomposition to be pre-computed. The complexity still depends linearly on the volume size, so extremely high-resolution volumes may still be costly if ranks are not sufficiently small [G].

## Background
Originating from the application of Tensor Approximation to multiscale volume feature representations, this method was introduced by S.K. Suter, C.P.E. Zollikofer, and R. Pajarola [S1]. It builds upon the Higher-Order Singular Value Decomposition (HOSVD) and Alternating Least Squares (ALS) algorithms for tensor decomposition [S1]. The approach addresses the need for efficient visualization and compression of large 3D medical and scientific volume data, allowing for variable resolution rendering from a single compressed model [S1].

## Sources
[S1] Application of Tensor Approximation to Multiscale Volume Feature Representations, https://doi.org/10.2312/pe/vmv/vmv10/203-210, fetched 2026-10-26
[S2] Multiscale Tensor Approximation for Volume Data, https://www.ifi.uzh.ch/dam/jcr:00000000-5bd6-887a-ffff-ffffb737772b/TA_Volumes.pdf, fetched 2026-10-29 (book)
