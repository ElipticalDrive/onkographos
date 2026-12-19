# Quadric Error Metric Parameterization

Also called: Garland-Heckbert quadric parameterization, Quadric Error Clustering parameterization

## Overview
Quadric Error Metric Parameterization converts a cluster of triangle error metrics into a compact tuple $(\mathbf{A}, \mathbf{p}, \epsilon)$ that explicitly defines the optimal vertex position $\mathbf{p}$ and the resulting error $\epsilon$, while retaining the matrix $\mathbf{A}$ for further aggregation [S1]. It solves the problem of efficiently storing and merging simplification costs in [Quadric Error Metrics Simplification](16816-quadric-error-metrics-simplification.md) by providing a closed-form solution for the vertex location that minimizes the accumulated quadratic error, even when the error matrix is singular [S1]. It differs from raw quadric storage by pre-computing the minimum, allowing immediate retrieval of the simplified vertex position without re-solving the linear system during rendering or further simplification steps [S1].

## How it works
**Inputs:** A cluster of triangles, each contributing a quadric error matrix $Q_i$. The aggregate error matrix for the cluster is $\mathbf{A} = \sum Q_i$ [S1].
**Outputs:** A parameterization tuple $(\mathbf{A}, \mathbf{p}, \epsilon)$, where $\mathbf{A}$ is the $3 \times 3$ symmetric matrix, $\mathbf{p}$ is the $3 \times 1$ optimal vertex position, and $\epsilon$ is the scalar minimum error [S1].

**Data Structures:**
*   $\mathbf{A}$: $3 \times 3$ symmetric matrix. Stored as 6 unique values (upper triangular) or 9 values [S1].
*   $\mathbf{p}$: 3D vector $(x, y, z)$ [S1].
*   $\epsilon$: Scalar float [S1].

**Steps:**
1.  **Aggregate Quadrics:** Compute $\mathbf{A} = \sum_{i} Q_i$ for all triangles in the cluster [S1].
2.  **Eigen Decomposition:** Decompose $\mathbf{A}$ into $\mathbf{P} \mathbf{\Lambda} \mathbf{P}^T$, where $\mathbf{P}$ is an orthogonal rotation matrix and $\mathbf{\Lambda} = \text{diag}(\lambda_1, \lambda_2, \lambda_3)$ is the diagonal matrix of eigenvalues [S1].
3.  **Identify Null Space:** If $\mathbf{A}$ is non-singular (all $\lambda_i > 0$), the minimum is unique. If $\mathbf{A}$ is singular (some $\lambda_i = 0$), there are infinitely many minima. In this case, the solution $\mathbf{p}$ is chosen as the point in the null space closest to the grid cell center [S1].
4.  **Compute Optimal Position $\mathbf{p}$:**
    *   Let $\mathbf{P} = [\hat{\mathbf{x}}_1, \hat{\mathbf{x}}_2, \hat{\mathbf{x}}_3]$ be the columns of $\mathbf{P}$, where $\hat{\mathbf{x}}_i$ are the eigenvectors [S1].
    *   The first column $\hat{\mathbf{x}}_1$ is parallel to the surface normal $\hat{\mathbf{n}}$ [S1].
    *   If $\mathbf{A}$ is non-singular, $\mathbf{p}$ is the solution to $\mathbf{A}_{3 \times 3} \mathbf{p} = -\mathbf{b}$, derived from the bottom-left $3 \times 1$ block of $\mathbf{A}$ and the bottom-right scalar [G].
    *   If $\mathbf{A}$ is singular, $\mathbf{p}$ lies in the subspace spanned by eigenvectors corresponding to zero eigenvalues. The specific $\mathbf{p}$ is the one with minimum norm relative to the grid cell center [S1].
5.  **Compute Error $\epsilon$:** Evaluate the quadratic form at $\mathbf{p}$: $\epsilon = \mathbf{p}^T \mathbf{A}_{3 \times 3} \mathbf{p} + 2 \mathbf{b}^T \mathbf{p} + d$, where $\mathbf{A}$ is partitioned as $\begin{pmatrix} \mathbf{A}_{3 \times 3} & \mathbf{b} \\ \mathbf{b}^T & d \end{pmatrix}$ [G].
6.  **Boundary Constraint:** Check if $\mathbf{p}$ falls outside its associated grid cell. If it does, constrain $\mathbf{p}$ to the cell boundaries using the procedure from [Lindstrom and Silva 2001]. This constrained $\mathbf{p}$ may not strictly minimize $\epsilon$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def quadric_parameterization(A_matrix, cell_center):
    # A_matrix: 3x3 symmetric aggregate quadric matrix
    # cell_center: 3D vector of the grid cell center
    
    # 1. Eigen decomposition of symmetric 3x3 matrix
    eigenvalues, eigenvectors = symmetric_eigen_3x3(A_matrix)
    
    # 2. Sort eigenvalues descending
    sort_idx = argsort_descending(eigenvalues)
    eigenvalues = eigenvalues[sort_idx]
    eigenvectors = eigenvectors[:, sort_idx]
    
    # 3. Compute optimal position p
    if eigenvalues[-1] < 1e-9:
        # Singular: infinitely many minima, choose closest to cell center [S1]
        null_mask = eigenvalues < 1e-9
        null_vecs = eigenvectors[:, null_mask]
        p_optimal = null_vecs @ (null_vecs.T @ cell_center)
    else:
        # Non-singular: unique minimum [S1]
        # Solve linear system from quadric partition [G]
        p_optimal = solve_linear_system(A_matrix, -b_vector)
        
    # 4. Compute error epsilon
    epsilon = p_optimal.T @ A_matrix @ p_optimal
    
    # 5. Boundary constraint
    if not is_inside_grid_cell(p_optimal, cell_center):
        p_final = constrain_to_grid_cell(p_optimal, cell_center)
    else:
        p_final = p_optimal
        
    return (A_matrix, p_final, epsilon)
```

## Subtopics

### Surface Normal Extraction from Quadric
Extracts the dominant surface normal $\hat{\mathbf{n}}$ from the quadric matrix $\mathbf{A}$ [S1]. Since $\mathbf{A}$ is the covariance matrix of the weighted normals of the triangles in the cluster, the eigenvector corresponding to the largest eigenvalue $\lambda_1$ of $\mathbf{A}$ is the dominant normal direction $\hat{\mathbf{n}}$ [S1]. Note that if $\hat{\mathbf{n}}$ is an eigenvector, so is $-\hat{\mathbf{n}}$; the sign must be resolved based on the orientation of the original triangles to ensure correct rendering [S1]. Decompose $\mathbf{A}$ into $\mathbf{P} \mathbf{\bar{\rho}} \mathbf{P}^T$, where $\mathbf{P}$ is an orthogonal rotation matrix and $\mathbf{\bar{\rho}} = \text{diag}(\bar{\rho}_1, \bar{\rho}_2, \bar{\rho}_3)$ with $\bar{\rho}_1 \bar{\rho}_2 \bar{\rho}_3 \bar{\rho}_4 0$. The first column of $\mathbf{P}$ is parallel to $\hat{\mathbf{n}}$ [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by the eigen decomposition of a $3 \times 3$ matrix, which is constant time $O(1)$ per cluster [G].
*   **Memory Complexity:** Stores the $3 \times 3$ matrix $\mathbf{A}$, the position $\mathbf{p}$, and the scalar $\epsilon$ [S1].
*   **Strengths:** Provides immediate access to the optimal vertex position without re-solving linear systems. Handles singular matrices gracefully by selecting the minimum-norm solution [S1].
*   **Limitations:** The computed optimum $\mathbf{p}$ may fall outside the grid cell, requiring additional constraint logic which may result in a non-optimal error value [S1].
*   **When to use:** When the simplified mesh needs to be rendered or further processed with explicit vertex positions readily available [S1].

## Background
This parameterization is described in [S1] as a method to directly yield the vertex position $\mathbf{p}$ and the error $\epsilon$ at $\mathbf{p}$ from the aggregate quadric matrix $\mathbf{A}$, facilitating efficient multiresurface construction and visualization [S1].

## Sources
[S1] Out-of-Core Construction and Visualization of Multiresolution Surfaces, https://digital.library.unt.edu/ark:/67531/metadc1406579/?q=multiresolution volume rendering, fetched 2026-10-28
