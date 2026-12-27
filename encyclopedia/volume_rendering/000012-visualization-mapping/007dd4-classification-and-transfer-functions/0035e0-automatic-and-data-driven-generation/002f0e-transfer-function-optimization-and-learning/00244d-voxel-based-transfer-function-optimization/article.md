# Voxel-based Transfer Function Optimization

Also called: Least Squares Transfer Function Optimization, Linear Transfer Function Optimization

## Overview
Voxel-based Transfer Function Optimization automatically computes an optimized transfer function $T_o$ for a scalar field $F_o$ such that its pre-shaded voxel colors and opacities match those of a reference field $F_r$ rendered with a reference transfer function $T_r$ [S1, unofficial]. It solves this by formulating the problem as a linear least squares system $A T = V$, minimizing the per-voxel color residuals between the two fields [S1, unofficial]. Unlike image-based approaches that prioritize voxels with larger visual impact on the final composite image, this method treats all voxels equally in the linear system, optimizing for exact reproduction of the underlying data classification rather than the final pixel appearance [S1, unofficial].

## How it works
**Inputs:**
*   Reference scalar field $F_r$ (density values at grid vertices) [S1, unofficial].
*   Reference transfer function $T_r$ (discretized into $n_T$ bins) [S1, unofficial].
*   Optimization scalar field $F_o$ (density values at grid vertices) [S1, unofficial].
*   Number of transfer function bins $n_T$ [S1, unofficial].

**Outputs:**
*   Optimized transfer function $T_o$ (vector of $4n_T$ values: RGB$\alpha$ for each bin) [S1, unofficial].

**Data Structures:**
1.  **Transfer Function Bins:** $T$ is discretized into $n_T$ regularly spaced bins with linear interpolation between them [S1, unofficial]. Each bin stores 4 values (R, G, B, $\alpha$) [S1, unofficial]. Total size: $4n_T$ floats.
2.  **System Matrix $A$:** Dimensions $m \times n$, where $m = 4m_V$ (rows) and $n = 4n_T$ (columns) [S1, unofficial]. $m_V$ is the number of voxels. The matrix is sparse; each row has exactly two non-zero entries [S1, unofficial]. Due to the independence of color channels, there is a stride of 4 between the two non-zero entries in a row [S1, unofficial].
3.  **Target Vector $b$:** Dimensions $m \times 1$ [S1, unofficial]. Contains the linearized RGB$\alpha$ values of the reference field $F_r$ after applying $T_r$ [S1, unofficial].
4.  **Voxel Density:** Density values $D_i$ are assumed to be at the vertices of a rectangular grid [S1, unofficial].

**Steps:**

1.  **Discretize Transfer Functions:**
    Define the reference transfer function $T_r$ and the parameterized optimized transfer function $T_o$ as piecewise linear functions with $n_T$ bins [S1, unofficial]. Let $T_j$ denote the 4-dimensional vector (R, G, B, $\alpha$) at bin $j$ [S1, unofficial].

2.  **Compute Reference Voxel Colors:**
    For each voxel $i$ in the reference field $F_r$ with density $D_i$:
    a. Quantize the density to the bin index $j$ corresponding to $D_i$ [S1, unofficial].
    b. Calculate the interpolation weight $w(i)$ between the two closest transfer function entries [S1, unofficial].
    c. Compute the linearized RGB$\alpha$ color $V_{r,i}$ by interpolating between the two adjacent transfer function entries:
       $$ V_{r,i} = (1 - w(i)) T_{r,j} + w(i) T_{r,j+1} $$
       Here, $T_{r,j}$ and $T_{r,j+1}$ represent the 4-dimensional vectors at the respective bins [S1, unofficial].
    d. Store $V_{r,i}$ in the target vector $b$ at index $4i$ to $4i+3$ [S1, unofficial].

3.  **Construct System Matrix $A$:**
    For each voxel $i$ in the optimization field $F_o$ with density $D_i$:
    a. Determine the bin index $j$ and weight $w(i)$ as in Step 2 [S1, unofficial].
    b. The relationship between the optimized transfer function entries $T_o$ and the resulting voxel color $V_{o,i}$ is linear:
       $$ V_{o,i} = (1 - w(i)) T_{o,j} + w(i) T_{o,j+1} $$
       where $T_{o,j}$ is the 4-vector of the $j$-th bin of $T_o$ [S1, unofficial].
    c. Map this equation to the system $A T_o = V_o$ [S1, unofficial]. Since $V_o$ is a vector of all voxel colors, $A$ is constructed such that each row corresponds to one component (R, G, B, or $\alpha$) of one voxel [S1, unofficial].
    d. For a specific component $c \in \{R, G, B, \alpha\}$ of voxel $i$, the row in $A$ has non-zero entries at columns corresponding to the $c$-component of bins $j$ and $j+1$ [S1, unofficial]. The values are $(1-w(i))$ and $w(i)$ respectively [S1, unofficial].
    e. Due to the 4-channel structure, if the non-zero entries for the R channel are at columns $k$ and $k+1$, the entries for the G channel are at $k+4$ and $k+5$, etc. [S1, unofficial].

4.  **Solve Least Squares Problem:**
    The goal is to find $T_o$ (denoted as $x$) that minimizes the squared error between the optimized voxel colors $A T_o$ and the reference voxel colors $b$:
    $$ \min_{x} \| b - A x \|_2^2 $$
    The solution is given by the normal equations:
    $$ A^T A x = A^T b $$
    $$ x = (A^T A)^{-1} A^T b $$
    If $A$ has full rank, this provides the unique least squares solution [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def voxel_based_tf_optimization(F_r, F_o, T_r, n_T):
    # F_r, F_o: arrays of density values at grid vertices, assumed in [0, 1]
    # T_r: array of shape (n_T, 4) containing reference RGBα values per bin
    # n_T: number of transfer function bins
    m_V = len(F_r)
    m = 4 * m_V
    n = 4 * n_T
    b = np.zeros(m)
    A = np.zeros((m, n))

    for i in range(m_V):
        D_i = F_r[i]
        # Quantize density to bin index j and compute interpolation weight w
        j = int(D_i * (n_T - 1))
        j = max(0, min(n_T - 2, j))
        w = D_i * (n_T - 1) - j

        # Compute reference color V_r,i
        V_r_i = (1 - w) * T_r[j] + w * T_r[j+1]
        b[4*i : 4*i+4] = V_r_i

        # Construct row in A for optimization field F_o
        D_o_i = F_o[i]
        j_o = int(D_o_i * (n_T - 1))
        j_o = max(0, min(n_T - 2, j_o))
        w_o = D_o_i * (n_T - 1) - j_o

        # Each row corresponds to one component (R,G,B,alpha)
        for c in range(4):
            row_idx = 4*i + c
            col_idx_j = 4*j_o + c
            col_idx_j1 = 4*(j_o+1) + c
            A[row_idx, col_idx_j] = 1 - w_o
            A[row_idx, col_idx_j1] = w_o

    # Solve least squares: min ||b - A x||^2 using normal equations
    ATA = A.T @ A
    ATb = A.T @ b
    x = np.linalg.solve(ATA, ATb)
    return x.reshape(n_T, 4)
```

**Parameters:**
*   $n_T$: Number of transfer function bins. Not given in the sources.
*   $m_V$: Number of voxels in the volume.

**Edge Cases and Pitfalls:**
*   **Numerical Instability:** The condition number of the matrix $A^T A$ is the square of the condition number of $A$ ($\text{cond}(A^T A) = \text{cond}(A)^2$) [S1, unofficial]. This can lead to stability issues if $A$ is ill-conditioned [S1, unofficial].
*   **Rank Deficiency:** If the system matrix $A$ does not have full rank, the inverse $(A^T A)^{-1}$ does not exist [S1, unofficial]. This may occur if the data does not cover the full range of the transfer function or if bins are unused [G].
*   **Equal Treatment of Voxels:** Unlike image-based methods, this approach does not account for the non-linear alpha compositing in the final image [S1, unofficial]. Voxels that are occluded or have low opacity contribute equally to the error, which may not reflect visual fidelity [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Constructing the matrix $A$ and vector $b$ takes $O(m_V)$ time [G]. Solving the least squares problem depends on the solver [G]. Using normal equations involves forming $A^T A$ and solving the linear system [G]. For dense solvers, this is $O(n^3)$ where $n = 4n_T$ [G]. The source evaluates different solver implementations but does not specify a preference for sparse versus dense solvers based on $n_T$ [S1, unofficial].
*   **Memory Complexity:** Storing the sparse matrix $A$ requires $O(m_V)$ space since each row has only 2 non-zero entries [S1, unofficial]. The vector $b$ requires $O(m_V)$ space [G]. The solution $x$ requires $O(n_T)$ space [G].
*   **Strengths:** Fast computation due to the linear formulation and small number of parameters ($n_T$) [S1, unofficial]. Provides a closed-form solution (via normal equations) or a direct least squares solve [S1, unofficial]. Guarantees that the optimized transfer function reproduces the reference voxel colors exactly in the least squares sense [S1, unofficial].
*   **Limitations:** Does not optimize for the final rendered image quality, only for the pre-shaded voxel values [S1, unofficial]. May produce transfer functions that look visually different from the reference if the reference uses complex alpha compositing effects that are not captured by linear voxel colors [G]. Numerical instability can occur with ill-conditioned data [S1, unofficial].
*   **When to use:** When the goal is to automatically generate a transfer function that matches a reference classification of the data at the voxel level, and computational speed is a priority [G]. Suitable for comparative volume rendering where the underlying data classification needs to be matched [S1, unofficial].
*   **When not to use:** When visual fidelity of the final composite image is more important than exact voxel-level color matching [G]. When the reference transfer function relies heavily on non-linear alpha compositing effects that cannot be captured by linear interpolation of voxel colors [G].

## Background
This method was proposed in the context of comparative volume rendering, where the goal is to automatically optimize a transfer function for one volume to match the visual appearance of another volume with a known or reference transfer function [S1, unofficial]. It addresses the difficulty of manually designing transfer functions by formulating the optimization as a least squares problem on voxel colors [S1, unofficial]. The approach was presented alongside an image-based differentiable volume rendering approach, highlighting the trade-offs between voxel-level and image-level optimization [S1, unofficial]. The voxel-based method builds on the linearity of the transfer function application to pre-shaded voxel values, contrasting with image-based methods that must handle the non-linearity of alpha compositing [S1, unofficial].

## Sources
[S1] Transfer Function Optimization for Comparative Volume Rendering, https://doi.org/10.48550/arxiv.2306.05885, fetched 2026-10-26 (unofficial)
