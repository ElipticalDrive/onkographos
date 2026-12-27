# Adaptive Rank Selection via Binary Search

Also called: Binary Search for Best Rank, Optimal Rank Selection

## Overview
Adaptive Rank Selection via Binary Search is a method for determining the optimal Tucker decomposition rank $(R_1, R_2, R_3)$ for individual data blocks in multi-resolution volume rendering [S1]. It solves the trade-off between compression ratio and reconstruction error (measured by PSNR) by finding the smallest rank that satisfies a specific error threshold for each block [S1]. It sets itself apart from uniform high-rank decomposition by achieving significantly higher compression ratios while maintaining comparable rendering quality, and from uniform low-rank decomposition by avoiding quality loss in complex regions [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume data block of size $I_1 \times I_2 \times I_3$; an initial high-rank Tucker decomposition (factor matrices $U^{(1)}, U^{(2)}, U^{(3)}$ and core tensor $B$); an error threshold $T_e$ (or $T_p$); a search range $[R_s, R_e]$ where $R_s$ is the lower bound and $R_e$ is the upper bound [S1].
*   **Output:** The optimal rank tuple $(R_1, R_2, R_3)$ for the block [S1].

**Data Structures:**
*   **Factor Matrices:** $U^{(n)}$ is a matrix of size $I_n \times R_{initial}$, where $I_n$ is the dimension of the block in direction $n$, and $R_{initial}$ is the initial rank in that direction [S1]. Each column $r$ represents a basis vector for direction $n$ [S1].
*   **Core Tensor:** $B$ is a tensor of size $R_{initial} \times R_{initial} \times R_{initial}$ [S1].
*   **Truncated Structures:** For a trial rank $R$, truncated factor matrices $U_k^{(n)}$ of size $I_n \times R$ and a truncated core tensor $B_k$ of size $R \times R \times R$ are formed by selecting the first $R$ columns of $U^{(n)}$ and the corresponding sub-block of $B$ [S1].

**Formulas:**
*   **Tucker Decomposition (Initial):** The original tensor $\mathcal{A}$ is approximated by:
    $$ \mathcal{A} \approx \mathcal{B} \times_1 U^{(1)} \times_2 U^{(2)} \times_3 U^{(3)} $$
    where $\times_n$ denotes the tensor-matrix product in mode $n$ [S1].
*   **Reconstruction:** The approximated tensor $\hat{\mathcal{A}}$ for a given rank $R$ is computed via the same tensor-matrix products using the truncated matrices $U_k^{(n)}$ and core $B_k$ [S1].
*   **Mean Squared Error (MSE):**
    $$ MSE = \frac{1}{N} \sum_{n=1}^{N} (a_n - b_n)^2 $$
    where $N$ is the total number of data points in the block, $a_n$ is the original value, and $b_n$ is the reconstructed value [S1].
*   **Peak Signal-to-Noise Ratio (PSNR):**
    $$ PSNR = 10 \times \log_{10} \left( \frac{K^2}{MSE} \right) $$
    where $K$ is the range of the data values (e.g., max - min) [S1].
*   **Error Condition:** The rank $R$ is considered sufficient if the reconstruction error (MSE or derived PSNR) is within the threshold $T_e$ [S1]. The sources define the condition implicitly: if the error is less than the threshold, the rank is acceptable [S1]. The goal is to find the *smallest* $R$ satisfying this [S1].

**Parameters:**
*   **Initial Search Range:** $R_s$ (lower bound) and $R_e$ (upper bound) [S1]. Typical values for a block size of 32 are $R_s = 4$ and $R_e = 16$ [S1].
*   **Error Threshold ($T_e$ or $T_p$):** The maximum allowable error [S1]. Typical value used in experiments is $0.25$, with a range of $0.1$ to $0.4$ tested [S1].

**Steps:**
1.  **Pre-compute High-Rank Decomposition:** Perform a full Tucker decomposition (e.g., HOSVD) on the data block to obtain the initial factor matrices $U^{(1)}, U^{(2)}, U^{(3)}$ and core tensor $B$ at the maximum desired rank (e.g., $R_e$) [S1]. This avoids recomputing the decomposition for every trial rank [S1].
2.  **Initialize Binary Search:** Set the search lower bound $R_s$ and upper bound $R_e$ [S1]. Calculate the current trial rank $R = (R_s + R_e) / 2$ [S1].
3.  **Perform Rank Truncation:** Truncate the pre-computed factor matrices $U^{(1)}, U^{(2)}, U^{(3)}$ and core tensor $B$ to the current rank $R$ [S1]. This creates low-rank factor matrices $U_k^{(1)}, U_k^{(2)}, U_k^{(3)}$ and core tensor $B_k$ by selecting the first $R$ columns/indices [S1].
4.  **Evaluate Error:** Reconstruct the block using the truncated components and calculate the reconstruction error (MSE or PSNR) [S1].
5.  **Check Convergence (Lower Bound):** If the error is within the threshold $T_e$ (meaning the rank is sufficient) AND $R - R_s < 2$, output $R$ as the optimal rank and terminate [S1]. Otherwise, update $R_e = R$, update $R = (R_s + R_e) / 2$, and return to Step 3 [S1].
6.  **Check Convergence (Upper Bound):** If the error is NOT within the threshold $T_e$ (meaning the rank is insufficient) AND $R_e - R < 2$, output $R + 1$ as the optimal rank and terminate [S1]. Otherwise, update $R_s = R$, update $R = (R_s + R_e) / 2$, and return to Step 3 [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_rank_selection(block_data, initial_rank, error_threshold):
    # Step 1: Pre-compute high-rank decomposition (HOSVD)
    # U1, U2, U3 are factor matrices of shape (I_n, initial_rank)
    # B is core tensor of shape (initial_rank, initial_rank, initial_rank)
    U1, U2, U3, B = compute_hosvd(block_data, initial_rank)

    # Step 2: Initialize search range
    Rs = 4
    Re = initial_rank
    R = (Rs + Re) // 2

    while True:
        # Step 3: Perform Rank Truncation
        Uk1 = U1[:, :R]
        Uk2 = U2[:, :R]
        Uk3 = U3[:, :R]
        Bk = B[:R, :R, :R]

        # Reconstruct block from truncated components
        reconstructed_block = reconstruct_tucker(Bk, Uk1, Uk2, Uk3)

        # Step 4: Evaluate Error
        mse = calculate_mse(block_data, reconstructed_block)

        # Step 5: Check Convergence (Lower Bound)
        if mse <= error_threshold:
            if R - Rs < 2:
                return R
            else:
                Re = R
                R = (Rs + Re) // 2
        else:
            # Step 6: Check Convergence (Upper Bound)
            if Re - R < 2:
                return R + 1
            else:
                Rs = R
                R = (Rs + Re) // 2

def compute_hosvd(data, rank):
    # Computes Higher-Order SVD using standard linear algebra operations [G]
    # Mode-1 unfolding and SVD
    U1, _, _ = np.linalg.svd(data.reshape(data.shape[0], -1), full_matrices=False)
    U1 = U1[:, :rank]
    # Mode-2 unfolding and SVD
    U2, _, _ = np.linalg.svd(data.reshape(-1, data.shape[1]).T, full_matrices=False)
    U2 = U2[:, :rank]
    # Mode-3 unfolding and SVD
    U3, _, _ = np.linalg.svd(data.reshape(-1, data.shape[2]).T, full_matrices=False)
    U3 = U3[:, :rank]
    # Compute core tensor B = U1^T x U2^T x U3^T x A (sequential TTM)
    B = tensor_tt_m_mode_n(U1.T, tensor_tt_m_mode_n(U2.T, tensor_tt_m_mode_n(U3.T, data)), 1)
    return U1, U2, U3, B

def reconstruct_tucker(B, U1, U2, U3):
    # Reconstructs tensor from core B and factor matrices: B x1 U1 x2 U2 x3 U3
    T1 = tensor_tt_m_mode_n(B, U1, 1)
    T2 = tensor_tt_m_mode_n(T1, U2, 2)
    T3 = tensor_tt_m_mode_n(T2, U3, 3)
    return T3

def tensor_tt_m_mode_n(T, U, n):
    # Performs Tensor-Matrix multiplication in mode n: Y = T x_n U
    # T shape: (I1, I2, I3), U shape: (In, R)
    if n == 1:
        T_mat = T.reshape(T.shape[0], -1)
        Y_mat = U.T @ T_mat
        return Y_mat.reshape(U.shape[1], T.shape[1], T.shape[2])
    elif n == 2:
        T_mat = T.reshape(T.shape[1], -1).T
        Y_mat = U.T @ T_mat
        return Y_mat.reshape(T.shape[0], U.shape[1], T.shape[2])
    elif n == 3:
        T_mat = T.reshape(T.shape[2], -1).T
        Y_mat = U.T @ T_mat
        return Y_mat.reshape(T.shape[0], T.shape[1], U.shape[1])
    else:
        raise ValueError("Only 3D tensors supported")

def calculate_mse(original, reconstructed):
    # Calculates Mean Squared Error: (1/N) * sum((a_n - b_n)^2)
    return np.mean((original - reconstructed) ** 2)
```
*(Note: `np` refers to standard numerical array operations [G].)*

**Edge Cases and Pitfalls:**
*   **Boundaries:** The binary search termination conditions ($R - R_s < 2$ and $R_e - R < 2$) are specific to the source's implementation [S1]. If the optimal rank is exactly at the boundary, the logic correctly identifies it [S1]. The source uses integer division for $R$, which may lead to infinite loops if not handled carefully (e.g., if $R_s$ and $R_e$ are adjacent) [S1]. The condition $< 2$ ensures termination when the range is small [S1].
*   **Degenerate Input:** If the block is constant or zero, the optimal rank may be 1 or 0 [S1]. The search range should accommodate this, or the algorithm should handle low-rank cases specifically [S1]. The source does not specify handling for rank 1, but the lower bound $R_s=4$ suggests it is not considered for typical blocks [S1].

## Subtopics

### [Progressive Reconstruction](20926-progressive-reconstruction.md)
Progressive Reconstruction is a technique that restrains a model's ability to reconstruct complex scenes at early training stages to enforce consistency across different supervision viewpoints, providing stability with simple training. In the context of tensor-based volume compression, it allows for variable rank reconstruction by leveraging the natural ordering of ranks produced by Higher-Order Singular Value Decomposition (HOSVD). It sets itself apart from uniform rank decomposition by enabling a trade-off between compression ratio and reconstruction quality through selective rank usage, and differs from spatial-only multiresolution methods by operating orthogonally in the rank space.

## Operating characteristics
*   **Time Complexity:** The preprocessing time is higher than uniform high-rank decomposition because it involves multiple reconstructions and error checks [S1]. For a threshold of $T_e=T_p=0.25$, the adaptive method took 32.7 minutes, compared to 21.5 minutes for uniform rank (16,16,16) [S1]. This is approximately 50% more time than high-rank uniform decomposition [S1].
*   **Memory Complexity:** The memory usage is dominated by the storage of the initial high-rank decomposition components ($U^{(1)}, U^{(2)}, U^{(3)}, B$) for each block [S1]. The final storage is the truncated components for the optimal rank [S1].
*   **Measured Performance:**
    *   **Compression Ratio:** At $T_e=T_p=0.25$, the adaptive method achieved a compression ratio of 6.7%, compared to 17.19% for uniform rank (16,16,16), 3.9% for (8,8,8), and 1.37% for (4,4,4) [S1].
    *   **Rendering Quality:** The rendering quality (PSNR) of the adaptive method is comparable to or better than uniform high-rank (16,16,16) decomposition, and significantly better than uniform low-rank (8,8,8) or (4,4,4) decompositions [S1].
*   **Strengths:** Achieves a significantly higher compression ratio than high-rank uniform decomposition while maintaining rendering quality [S1]. Adapts to the complexity of each block, avoiding unnecessary compression in simple regions and insufficient compression in complex regions [S1].
*   **Limitations:** Higher preprocessing time compared to uniform high-rank decomposition [S1]. The binary search relies on the property that reconstruction error decreases monotonically as rank increases [S1].
*   **When to Use:** When compression ratio is critical and preprocessing time is acceptable [S1]. Suitable for multi-resolution volume rendering where different blocks have varying levels of detail [S1].
*   **When Not to Use:** When preprocessing time is strictly limited and uniform high-rank decomposition is acceptable [S1].

## Background
*   **Origin:** The method was proposed by Xiaoyan Nie and Cai Lu in 2018 in the paper "An Algorithm for Choosing Optimal Rank in Tensor Approximation of Multi-Resolution Volume Rendering" [S1].
*   **History:** Multi-resolution volume rendering has been used to address GPU memory limitations [S1]. Early methods used uniform rank decomposition, which led to either low compression or low quality [S1]. This method introduces adaptive rank selection using binary search to optimize the trade-off [S1].
*   **Usage:** Used in multi-resolution volume rendering for medical, fluid physics, meteorological, and geological data [S1].

## Sources
[S1] An Algorithm for Choosing Optimal Rank in Tensor Approximation of Multi-Resolution Volume Rendering, https://doi.org/10.12677/csa.2018.811183, fetched 2026-10-26
