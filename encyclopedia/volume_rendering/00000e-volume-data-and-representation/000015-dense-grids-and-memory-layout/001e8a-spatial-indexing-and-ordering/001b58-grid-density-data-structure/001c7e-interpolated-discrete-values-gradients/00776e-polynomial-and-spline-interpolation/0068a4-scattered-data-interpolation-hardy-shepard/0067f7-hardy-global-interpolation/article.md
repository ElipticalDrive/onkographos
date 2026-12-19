# Hardy Global Interpolation

Also called: Hardy Coefficient Calculation, Hardy's Multiquadric Interpolation, Hardy's method, Multiquadric interpolant

## Overview
Hardy Global Interpolation is a scattered data approximation scheme used when data sites are randomly distributed and no connectivity information is known [S1]. It constructs a smooth global approximant using the multiquadric radial basis function [S1]. Unlike local methods such as [Shepard Local Interpolation](19992-shepard-local-interpolation.md) which use a fixed-size support neighborhood, Hardy's method considers all data points globally to determine interpolation coefficients [S1]. The method requires solving a dense linear system and inverting an $(n+1) \times (n+1)$ matrix, which is slow [S1].

## How it works
**Inputs:**
*   $N$ sample points $\mathbf{p}_i \in \mathbb{R}^3$ for $i=0, \dots, N-1$ [S1].
*   Scalar values $f_i$ associated with each sample point [S1].
*   A shape parameter $R > 0$ (positive constant) [S1].
*   A set of query points $\mathbf{q}_k$ (e.g., vertices of a target grid $T$) [S1].

**Outputs:**
*   Interpolated values $f(\mathbf{q}_k)$ at each query point [S1].

**Data Structures:**
*   Matrix $A$ of size $N \times N$, where $A_{ij} = \sqrt{\|\mathbf{p}_i - \mathbf{p}_j\|^2 + R^2}$ [S1].
*   Vector $\mathbf{f}$ of size $N$, containing sample values $f_i$ [S1].
*   Vector $\boldsymbol{\alpha}$ of size $N$, containing interpolation coefficients [S1].

**Steps:**
1.  **Construct Kernel Matrix:** Compute the Euclidean distance between every pair of sample points. Populate the symmetric matrix $A$ such that:
    $$ A_{ij} = \sqrt{\|\mathbf{p}_i - \mathbf{p}_j\|^2 + R^2} $$
    where $\|\cdot\|$ denotes the Euclidean norm [S1].
2.  **Solve for Coefficients:** Solve the linear system for the coefficient vector $\boldsymbol{\alpha}$:
    $$ A \boldsymbol{\alpha} = \mathbf{f} $$
    This requires inverting the $N \times N$ matrix $A$ [S1].
3.  **Evaluate at Query Points:** For each query point $\mathbf{q}$, compute the interpolated value:
    $$ f(\mathbf{q}) = \sum_{i=0}^{N-1} \alpha_i \sqrt{\|\mathbf{q} - \mathbf{p}_i\|^2 + R^2} $$
    [S1].

**Parameters:**
*   $R$: A positive constant controlling the shape of the basis function. The sources do not specify a typical value or selection heuristic [S1].

**Edge Cases and Pitfalls:**
*   **Computational Cost:** The computation requires inverting an $(n+1) \times (n+1)$ matrix, which is slow [S1].
*   **Precision:** The method involves computing square roots for every pair of points, making it considerably slower than polynomial splines [S1].
*   **Global Dependency:** If the source grid spacing is uniform, the distances are constant and the matrix needs to be inverted only once [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hardy_global_interpolation(sample_points, sample_values, query_points, R):
    """
    sample_points: list of (x, y, z) tuples
    sample_values: list of scalar values
    query_points: list of (x, y, z) tuples
    R: positive float shape parameter
    """
    N = len(sample_points)
    
    # Step 1: Construct the N x N kernel matrix A
    A = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            dx = sample_points[i][0] - sample_points[j][0]
            dy = sample_points[i][1] - sample_points[j][1]
            dz = sample_points[i][2] - sample_points[j][2]
            dist_sq = dx*dx + dy*dy + dz*dz
            A[i][j] = math.sqrt(dist_sq + R * R)
            
    # Step 2: Solve for coefficients alpha
    # Solve linear system A * alpha = sample_values using a standard solver [G]
    # alpha = solve_linear_system(A, sample_values)
    alpha = [0.0] * N  # Placeholder for solver output [G]
    
    # Step 3: Evaluate at query points
    results = []
    for q in query_points:
        val = 0.0
        for i in range(N):
            dx = q[0] - sample_points[i][0]
            dy = q[1] - sample_points[i][1]
            dz = q[2] - sample_points[i][2]
            dist_sq = dx*dx + dy*dy + dz*dz
            basis_val = math.sqrt(dist_sq + R * R)
            val += alpha[i] * basis_val
        results.append(val)
        
    return results
```

## Subtopics

### Multiquadric Basis Function
The core radial basis function $\phi(r) = \sqrt{r^2 + R^2}$ used in Hardy's method [S1]. It is globally supported and smoothly interpolates values at data sites [S1]. Choose this when data is sparse and irregular, and smoothness is critical [S1]. Link to [Polynomial and Spline Interpolation](19990-polynomial-and-spline-interpolation.md) for comparison with local bases [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** The method is considerably slower than tricubic spline approximation due to the computation of square roots and matrix inversion [S1].
*   **Strengths:** It handles irregularly distributed data without connectivity information [S1]. Exact interpolation at sample sites is achieved [S1].
*   **Limitations:** High computational cost for large $N$ makes it unsuitable for dense grids or real-time updates [S1].
*   **When to use:** Small to medium datasets where smoothness is paramount and data is scattered [S1].
*   **When not to use:** Large-scale volume rendering with dense grids or real-time applications requiring fast updates [S1].

## Background
Hardy's multiquadric method was introduced by Richard Hardy as a standard scattered data approximation scheme [S1]. It is used in cases where data sites are randomly distributed and no connectivity information is known [S1]. In volume rendering, it is employed for estimating function values at grid vertices when resampling from irregularly sampled data [S1]. The visual results are similar to tricubic spline approximations but with higher computational cost [S1].

## Sources
[S1] High-quality rendering of smooth isosurfaces, https://doi.org/10.1002/(sici)1099-1778(199904/06)10:2<79::aid-vis197>3.0.co;2-g, fetched 2026-10-26
[S2] jarusified/WebGL-Volume-rendering, https://github.com/jarusified/WebGL-Volume-rendering, fetched 2026-10-27 (unofficial)
