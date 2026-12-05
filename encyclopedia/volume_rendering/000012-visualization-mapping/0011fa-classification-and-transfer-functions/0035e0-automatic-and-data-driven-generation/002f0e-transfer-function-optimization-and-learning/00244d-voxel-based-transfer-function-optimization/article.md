# Voxel-based Transfer Function Optimization

Also called: Least Squares Transfer Function Optimization, Linear Transfer Function Optimization

## Overview
Voxel-based Transfer Function Optimization automatically computes a target transfer function $T_o$ for a scalar field $F_o$ by minimizing the color and opacity difference between a reference volume rendered with $T_r$ and the optimization volume rendered with $T_o$ at the voxel level [S1, unofficial]. Unlike image-based approaches that prioritize voxels with larger effects on the final composite image, this method treats all voxels equally in a linear system, minimizing the residual between pre-shaded voxel colors [S1, unofficial].

## How it works
**Inputs:**
* Reference scalar field $F_r$ with known transfer function $T_r$ [S1, unofficial].
* Optimization scalar field $F_o$ (target field) for which $T_o$ is to be found [S1, unofficial].
* Number of transfer function bins $n_T$ [S1, unofficial].

**Outputs:**
* Optimized transfer function $T_o$, represented as a vector of $4n_T$ entries (R, G, B, $\alpha$ for each bin) [S1, unofficial].

**Data Structures:**
* **Transfer Function Bins:** $T$ is discretized into $n_T$ regularly spaced bins with linear interpolation between them [S1, unofficial]. Each bin has 4 components (R, G, B, $\alpha$) [S1, unofficial].
* **System Matrix $A$:** Dimensions $m \times n$, where $m = 4m_V$ (rows, one per RGB$\alpha$ component per voxel) and $n = 4n_T$ (columns, one per RGB$\alpha$ component per bin) [S1, unofficial]. The matrix is sparse, with exactly two non-zero entries per row [S1, unofficial]. For linearized RGB$\alpha$ values, there is a stride of 4 between the two non-zero entries in a row because color channels do not interact [S1, unofficial].
* **Voxel Color Vector $V$:** Dimensions $m \times 1$, containing the linearized RGB$\alpha$ values of the reference field [S1, unofficial].

**Steps:**
1. **Discretize Transfer Functions:** Discretize both $T_r$ and $T_o$ into $n_T$ regularly spaced bins with linear interpolation [S1, unofficial].
2. **Compute Voxel Colors:** For each voxel $i$ in the reference field $F_r$ with density $D_i$, calculate the color $V_i$ by applying $T_r$ [S1, unofficial]. The color is a linear combination of two adjacent transfer function entries based on the interpolation weight $w(i)$:
   $$ V_i = (1 - w(i))T_j(D_i) + w(i)T_{j+1}(D_i) $$
   where $j$ quantizes the density $D_i$ to the nearest bin index [S1, unofficial].
3. **Construct System Matrix $A$:** Formulate the system of linear equations $AT = V$ for all voxels [S1, unofficial]. The matrix $A$ relates the transfer function entries to the voxel colors [S1, unofficial]. For the optimization problem, we set $A = A_o$ (derived from $F_o$) and $b = V_r$ (the reference colors) [S1, unofficial].
4. **Solve Least Squares:** Solve the over-determined least squares problem to find $T_o$ such that $A_o T_o$ closely matches $V_r$ [S1, unofficial]. The problem minimizes the energy term:
   $$ E(x) = ||b - Ax||_2^2 = (b - Ax)^T (b - Ax) $$
   where $x$ is the optimized transfer function vector [S1, unofficial].
5. **Compute Solution:** Use the normal equations:
   $$ A^T A x = A^T b $$
   The solution is $x = (A^T A)^{-1} A^T b$ if $A$ has full rank [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_based_tf_optimization(reference_field, optimization_field, reference_tf, n_bins):
    """
    Optimizes transfer function To for optimization_field to match reference_field.
    
    Args:
        reference_field: Array of density values D_r for all voxels.
        optimization_field: Array of density values D_o for all voxels.
        reference_tf: Vector of size 4 * n_bins containing the known reference TF values.
        n_bins: Number of bins in the transfer function.
        
    Returns:
        T_opt: Optimized transfer function vector of size 4 * n_bins.
    """
    m_voxels = len(reference_field)
    m = 4 * m_voxels
    n = 4 * n_bins
    
    density_min = min(min(reference_field), min(optimization_field))
    density_max = max(max(reference_field), max(optimization_field))
    bin_width = (density_max - density_min) / n_bins
    
    def get_tf_params(density):
        idx = int((density - density_min) / bin_width)
        idx = max(0, min(idx, n_bins - 1))
        if idx == n_bins - 1:
            return idx, 0.0, idx
        start_of_idx = density_min + idx * bin_width
        w = (density - start_of_idx) / bin_width
        return idx, w, idx + 1

    # Store A in row-major sparse format: A_rows[row] = [(col, val), ...]
    A_rows = [[] for _ in range(m)]
    b = [0.0] * m
    
    for i in range(m_voxels):
        d_r = reference_field[i]
        d_o = optimization_field[i]
        idx_r, w_r, idx_r_next = get_tf_params(d_r)
        idx_o, w_o, idx_o_next = get_tf_params(d_o)
        
        for c in range(4):
            row_idx = 4 * i + c
            b[row_idx] = (1.0 - w_r) * reference_tf[4 * idx_r + c] + w_r * reference_tf[4 * idx_r_next + c]
            
            col1 = 4 * idx_o + c
            col2 = 4 * idx_o_next + c
            A_rows[row_idx].append((col1, 1.0 - w_o))
            A_rows[row_idx].append((col2, w_o))

    # Form normal equations: A^T A x = A^T b
    ATA = [[0.0] * n for _ in range(n)]
    ATb = [0.0] * n
    for row in range(m):
        for c1, v1 in A_rows[row]:
            ATb[c1] += v1 * b[row]
            for c2, v2 in A_rows[row]:
                ATA[c1][c2] += v1 * v2

    # Solve linear system ATA * x = ATb using a standard linear solver (e.g., Cholesky or LU decomposition)
    x = solve_linear_system(ATA, ATb)
    return x
```

**Parameters:**
* $n_T$: Number of transfer function bins. Typical values are not given in the sources. [S1, unofficial]
* $m_V$: Number of voxels. [S1, unofficial]
* $m = 4m_V$: Number of rows in $A$. [S1, unofficial]
* $n = 4n_T$: Number of columns in $A$. [S1, unofficial]

**Edge Cases and Pitfalls:**
* **Numerical Instability:** The condition number of the normal equations matrix is the square of the condition number of $A$ ($\text{cond}(A^T A) = \text{cond}(A)^2$). This leads to stability issues if the matrix becomes ill-conditioned [S1, unofficial].
* **Ill-Conditioned Matrix:** If $A$ does not have full rank, the solution $x = (A^T A)^{-1} A^T b$ is not unique or stable. A pseudo-inverse or regularization may be needed [G].

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Strengths:** Fast solution due to linear formulation; treats all voxels equally; minimizes both color and opacity differences [S1, unofficial].
* **Limitations:** Numerical instability due to squaring of condition number; assumes linear relationship between TF entries and voxel colors (valid for pre-shading); does not account for the non-linear nature of volume rendering compositing [S1, unofficial].
* **When to Use:** When a quick, approximate transfer function is needed that matches a reference in terms of voxel-level appearance; when computational resources are limited for iterative optimization [S1, unofficial].
* **When Not to Use:** When high fidelity to the final rendered image is required, as image-based methods prioritize voxels with larger effects on the composite image [S1, unofficial].

## Background
The voxel-based transfer function optimization method was proposed in the context of comparative volume rendering to automatically compute a transfer function for a target field that matches a reference field's appearance [S1, unofficial]. It is based on the observation that pre-shaded voxel colors depend linearly on the transfer function entries, allowing the problem to be formulated as a least squares problem [S1, unofficial]. This approach contrasts with image-based methods that use differentiable volume rendering and automatic differentiation [S1, unofficial]. The method builds on earlier work in transfer function optimization using least squares, such as that by Günther et al. [GRT13] and Günther et al. [GTG17], but extends it to handle both color and opacity [S1, unofficial].

## Sources
[S1] Transfer Function Optimization for Comparative Volume Rendering, https://doi.org/10.48550/arxiv.2306.05885, fetched 2026-10-26 (unofficial)
