# Quadric Error Metric Parameterization

Also called: Garland-Heckbert quadric parameterization, Quadric Error Clustering parameterization

## Overview
Quadric Error Metric Parameterization represents a cluster of triangle error metrics as a compact tuple $(\mathbf{A}, \mathbf{p}, \epsilon)$ that explicitly defines the optimal vertex position $\mathbf{p}$ and the resulting error $\epsilon$, while retaining the matrix $\mathbf{A}$ for further aggregation [S1]. It solves the problem of efficiently storing and merging simplification costs in [Quadric Error Metrics Simplification](16816-quadric-error-metrics-simplification.md) by providing a closed-form solution for the vertex location that minimizes the accumulated quadratic error, even when the error matrix is singular [S1]. The parameterization is useful because it directly yields $\mathbf{p}$ and $\epsilon$ at $\mathbf{p}$ without requiring evaluation of the error function at other points [S1].

## How it works
**Inputs:** A cluster of triangles contributing to an aggregate covariance matrix $\mathbf{A}$, and the center of the associated grid cell [S1].
**Outputs:** A parameterization tuple $(\mathbf{A}, \mathbf{p}, \epsilon)$, where $\mathbf{A}$ is the $3 \times 3$ symmetric matrix, $\mathbf{p}$ is the $3 \times 1$ optimal vertex position, and $\epsilon$ is the scalar minimum error [S1].

**Data Structures:**
*   $\mathbf{A}$: $3 \times 3$ symmetric matrix representing the covariance of weighted triangle normals [S1].
*   $\mathbf{p}$: 3D vector $(x, y, z)$ [S1].
*   $\epsilon$: Scalar float [S1].

**Steps:**
1.  **Aggregate Covariance:** Compute $\mathbf{A}$ as the covariance matrix (with zero mean) for the set of weighted normals of the triangles in the cluster [S1].
2.  **Eigen Decomposition:** Decompose $\mathbf{A}$ into $\mathbf{P} \mathbf{\Lambda} \mathbf{P}^T$, where $\mathbf{P}$ is an orthogonal rotation matrix and $\mathbf{\Lambda} = \text{diag}(\lambda_1, \lambda_2, \lambda_3)$ contains the eigenvalues [S1].
3.  **Determine Optimal Position $\mathbf{p}$:** If $\mathbf{A}$ is non-singular, the minimum is unique. If $\mathbf{A}$ is singular, $\epsilon$ has infinitely many minima; we choose the minimum closest to the grid cell center [S1].
4.  **Compute Error $\epsilon$:** Evaluate the quadratic form at $\mathbf{p}$: $\epsilon = \mathbf{p}^T \mathbf{A} \mathbf{p}$ [G].
5.  **Boundary Constraint:** Check if $\mathbf{p}$ falls outside its associated grid cell. If it does, constrain $\mathbf{p}$ to the cell boundaries using the procedure from [Lindstrom and Silva 2001]. This constrained $\mathbf{p}$ may not strictly minimize $\epsilon$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def quadric_parameterization(A_matrix, cell_center):
    # A_matrix: 3x3 symmetric covariance matrix of weighted normals [S1]
    # cell_center: 3D vector of the grid cell center [S1]
    
    # 1. Eigen decomposition of symmetric 3x3 matrix [G]
    eigenvalues, eigenvectors = np.linalg.eigh(A_matrix)
    
    # 2. Sort eigenvalues descending
    sort_idx = np.argsort(-eigenvalues)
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
        p_optimal = np.array([0.0, 0.0, 0.0])
        
    # 4. Compute error epsilon
    epsilon = float(p_optimal @ (A_matrix @ p_optimal))
    
    # 5. Boundary constraint
    if not _is_inside_grid_cell(p_optimal, cell_center):
        p_final = _constrain_to_grid_cell(p_optimal, cell_center)
    else:
        p_final = p_optimal
        
    return (A_matrix, p_final, epsilon)

def _is_inside_grid_cell(p, center, half_size=0.5):
    return np.all(np.abs(p - center) <= half_size)

def _constrain_to_grid_cell(p, center, half_size=0.5):
    return np.clip(p, center - half_size, center + half_size)
```

## Subtopics

### Surface Normal Extraction from Quadric
Extracts the dominant surface normal $\hat{\mathbf{n}}$ from the quadric matrix $\mathbf{A}$ [S1]. Since $\mathbf{A}$ is the covariance matrix of the weighted normals of the triangles in the cluster, the eigenvector corresponding to the largest eigenvalue $\lambda_1$ of $\mathbf{A}$ is the dominant normal direction $\hat{\mathbf{n}}$ [S1]. Note that if $\hat{\mathbf{n}}$ is an eigenvector, so is $-\hat{\mathbf{n}}$; the sign must be resolved based on the orientation of the original triangles to ensure correct rendering [S1]. Decompose $\mathbf{A}$ into $\mathbf{P} \mathbf{\bar{\rho}} \mathbf{P}^T$, where $\mathbf{P}$ is an orthogonal rotation matrix and $\mathbf{\bar{\rho}} = \text{diag}(\bar{\rho}_1, \bar{\rho}_2, \bar{\rho}_3)$ with $\bar{\rho}_1 \ge \bar{\rho}_2 \ge \bar{\rho}_3 > 0$. The first column of $\mathbf{P}$ is parallel to $\hat{\mathbf{n}}$ [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by the eigen decomposition of a $3 \times 3$ matrix, which is constant time $O(1)$ per cluster [G].
*   **Memory Complexity:** Stores the $3 \times 3$ matrix $\mathbf{A}$, the position $\mathbf{p}$, and the scalar $\epsilon$ [S1].
*   **Strengths:** Provides immediate access to the optimal vertex position without re-solving linear systems. Handles singular matrices by selecting the minimum closest to the grid cell center [S1].
*   **Limitations:** The computed optimum $\mathbf{p}$ may fall outside the grid cell, requiring additional constraint logic which may result in a non-optimal error value [S1].
*   **When to use:** When the simplified mesh needs to be rendered or further processed with explicit vertex positions readily available [G].

## Background
This parameterization is described in [S1] as a method to directly yield the vertex position $\mathbf{p}$ and the error $\epsilon$ at $\mathbf{p}$ from the aggregate quadric matrix $\mathbf{A}$, facilitating efficient multiresurface construction and visualization [S1].

## Sources
[S1] Out-of-Core Construction and Visualization of Multiresolution Surfaces, https://digital.library.unt.edu/ark:/67531/metadc1406579/?q=multiresolution volume rendering, fetched 2026-10-28
