# Hardy Global Interpolation

Also called: Hardy Coefficient Calculation, Hardy's Multiquadric Interpolation, Hardy's method, Multiquadric interpolant

## Overview
Hardy Global Interpolation is a scattered data approximation scheme used to smoothly interpolate scalar values at randomly distributed data sites where no connectivity information is known [S1]. It constructs a global continuous function by solving a linear system for coefficients based on a multiquadric radial kernel, allowing the estimation of function values at arbitrary query points, such as grid vertices in volume rendering [S1]. As a global method, it depends on all sample points rather than a local neighborhood, which ensures smooth interpolation across the entire domain but incurs higher computational complexity [S1][G].

## How it works
**Inputs:**
- A set of $N = n+1$ scattered sample points $\mathbf{p}_i \in \mathbb{R}^3$ for $i = 0, \dots, n$ [S1].
- Associated scalar values $f_i$ for each sample point [S1].
- A shape parameter $R$, where $R^2$ is a positive constant [S1].
- A target query point $\mathbf{p}$ (e.g., a vertex in a regular grid $T$) [S1].

**Outputs:**
- The interpolated scalar value $f(\mathbf{p})$ at the query point [S1].
- (Pre-computation) The coefficient vector $\boldsymbol{\alpha}$ [S1].

**Data Structures:**
- Matrix $A$: An $(n+1) \times (n+1)$ dense matrix where $A_{ij} = \sqrt{\|\mathbf{p}_i - \mathbf{p}_j\|^2 + R^2}$ [S1].
- Vector $\mathbf{f}$: A column vector of size $n+1$ containing the sample values $f_0, \dots, f_n$ [S1].
- Vector $\boldsymbol{\alpha}$: A column vector of size $n+1$ containing the interpolation coefficients [S1].

**Parameters:**
- $R$: The shape parameter. $R^2 > 0$ [S1]. Typical values are not specified in the sources, but it controls the flatness of the multiquadric function [G].

**Steps:**

1.  **Construct the Kernel Matrix $A$:**
    For each pair of sample points $i, j \in \{0, \dots, n\}$, compute the Euclidean distance $\|\mathbf{p}_i - \mathbf{p}_j\|$ and set:
    $$ A_{ij} = \sqrt{\|\mathbf{p}_i - \mathbf{p}_j\|^2 + R^2} $$
    [S1]

2.  **Solve for Coefficients $\boldsymbol{\alpha}$:**
    Solve the linear system:
    $$ A \boldsymbol{\alpha} = \mathbf{f} $$
    This requires inverting the $(n+1) \times (n+1)$ matrix $A$ or using a linear solver [S1].

3.  **Evaluate at Query Point $\mathbf{p}$:**
    Compute the interpolated value using the coefficients and the query point:
    $$ f(\mathbf{p}) = \sum_{i=0}^n \alpha_i \sqrt{\|\mathbf{p} - \mathbf{p}_i\|^2 + R^2} $$
    [S1]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math

def hardy_global_interpolation(sample_points, sample_values, R, query_point):
    """
    Performs Hardy Global Interpolation.
    
    Args:
        sample_points: List of N 3D vectors (numpy arrays or lists).
        sample_values: List of N scalar values corresponding to sample_points.
        R: Shape parameter (positive constant).
        query_point: 3D vector (numpy array or list) to evaluate.
        
    Returns:
        The interpolated scalar value at query_point.
    """
    N = len(sample_points)
    if N == 0:
        return 0.0
    
    # Step 1: Construct the kernel matrix A
    # A is an N x N matrix
    A = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            # Calculate Euclidean distance squared
            diff = np.array(sample_points[i]) - np.array(sample_points[j])
            dist_sq = np.dot(diff, diff)
            # Multiquadric kernel: sqrt(||p_i - p_j||^2 + R^2)
            A[i, j] = math.sqrt(dist_sq + R**2)
            
    # Step 2: Solve for coefficients alpha
    # System: A * alpha = sample_values
    # Using numpy's linear solver [G]
    try:
        alpha = np.linalg.solve(A, sample_values)
    except np.linalg.LinAlgError:
        # Matrix is singular; fallback or error handling [G]
        return 0.0
        
    # Step 3: Evaluate at query point
    result = 0.0
    query_vec = np.array(query_point)
    for i in range(N):
        diff = query_vec - np.array(sample_points[i])
        dist_sq = np.dot(diff, diff)
        kernel_val = math.sqrt(dist_sq + R**2)
        result += alpha[i] * kernel_val
        
    return result
```

**Edge Cases and Pitfalls:**
- **Matrix Inversion Cost:** The computation requires inverting an $(n+1) \times (n+1)$ matrix, which is slow for large $N$ [S1].
- **Precision:** The calculation involves square roots, which can be computationally expensive compared to polynomial splines [S1].
- **Singular Matrix:** If sample points are coincident or poorly distributed, $A$ may be singular [G].

## Subtopics

### [Shepard Local Interpolation](19992-shepard-local-interpolation.md)
A local variant that uses only $k$ nearest neighbors, avoiding global matrix inversion [G]. Choose when $N$ is very large and global smoothness is less critical than performance [G].

## Operating characteristics
- **Time Complexity:** Pre-computation requires inverting an $(n+1) \times (n+1)$ matrix, yielding $O(N^3)$ complexity [S1][G]. Evaluation per query point is $O(N)$ [G].
- **Memory Complexity:** $O(N^2)$ to store the dense kernel matrix $A$ [S1][G].
- **Performance:** Considerably slower than tricubic spline approximation due to the computation of square roots and matrix inversion [S1].
- **Strengths:** Smoothly interpolates values at data sites; suitable for randomly distributed data with no connectivity [S1].
- **Limitations:** High computational cost for large datasets; requires solving a dense linear system [S1].
- **When to use:** When data sites are randomly distributed and no connectivity is known, and global smoothness is required [S1].
- **When not to use:** When performance is critical and data is regularly gridded (use splines) or when $N$ is very large (use local methods) [G].

## Background
Hardy's multiquadric method is a standard scattered data approximation scheme introduced by Richard Hardy [S1]. It is used in cases where data sites are randomly distributed and typically no connectivity information is known for the data sites [S1]. In volume rendering, it is used for estimating function values for vertices of a regular grid $T$ from scattered sample data [S1]. The method is noted for producing visual results similar to tricubic spline approximation but with higher computational cost [S1].

## Sources
[S1] High-quality rendering of smooth isosurfaces, https://doi.org/10.1002/(sici)1099-1778(199904/06)10:2<79::aid-vis197>3.0.co;2-g, fetched 2026-10-26
[S2] jarusified/WebGL-Volume-rendering, https://github.com/jarusified/WebGL-Volume-rendering, fetched 2026-10-27 (unofficial)
