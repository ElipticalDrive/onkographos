# Linear Function Integration over Polytopes

Also called: INTEGRATELINEAR

## Overview
Integrates linear functions over a clipped polytope by triangulating from the first vertex into $(d-1)$-simplices and summing weighted function values [S1, S2]. It differs from general polynomial integration by evaluating the linear field at the centroid of each sub-simplex, which yields the exact integral without higher-order moment computations [G].

## How it works
**Inputs:** $\mathbf{P} \in \mathbb{R}^{k \times d}$ (barycentric coordinates of $k$ vertices), $\mathbf{V} \in \mathbb{R}^{k \times n}$ (Cartesian coordinates of $k$ vertices), $\mathbf{F} \in \mathbb{R}^{d \times m}$ (coefficients for $m$ linear functions) [S1].
**Outputs:** $\mathbf{I} \in \mathbb{R}^m$ where $I_j = \int_{\mathbf{P}} f_j(\mathbf{x}) d\mu$ and $f_j(\mathbf{b}) = \mathbf{b}^\top \mathbf{F}_{:,j}$ [S1].
**Data Structures:** $\mathbf{I}$ accumulates the result vector; $\bar{\mathbf{b}}_i$ stores the average barycentric coordinates for the $i$-th sub-simplex; $a_i$ stores the $(d-1)$-dimensional measure of the $i$-th sub-simplex [S1].
**Steps:**
1. Initialize $\mathbf{I} \leftarrow \mathbf{0} \in \mathbb{R}^m$ [S1].
2. Triangulate the polytope from the first vertex into $(d-1)$-simplices by iterating $i$ from $1$ to $|\mathbf{P}| - (d-1)$ [S1].
3. For each $i$, compute the sub-simplex measure $a_i = \text{MEASURE}_{d-1}(\mathbf{V}_0, \mathbf{V}_i, \dots, \mathbf{V}_{i+d-2})$ [S1].
4. Compute the average barycentric coordinates over the sub-simplex: $\bar{\mathbf{b}}_i \leftarrow (\mathbf{P}_0 + \mathbf{P}_i + \dots + \mathbf{P}_{i+d-2})/d$ [S1].
5. Accumulate the weighted function values: $\mathbf{I} \leftarrow \mathbf{I} + a_i \cdot \bar{\mathbf{b}}_i^\top \mathbf{F}$ [S1].
6. Return $\mathbf{I}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def integrate_linear(P, V, F):
    # P: list of k vertices, each a list of d barycentric coordinates
    # V: list of k vertices, each a list of n Cartesian coordinates
    # F: list of d lists, each of length m, function coefficients
    k = len(P)
    d = len(P[0])
    m = len(F[0])
    I = [0.0] * m

    # Triangulate from first vertex into (d-1)-simplices
    for i in range(1, k - d + 2):
        # Indices of the current (d-1)-simplex vertices: 0, i, i+1, ..., i+d-2
        indices = [0, i] + list(range(i + 1, i + d - 1))

        # Extract Cartesian coordinates for the simplex
        V_simp = [V[idx] for idx in indices]

        # Compute sub-simplex measure (length for d=2, area for d=3, etc.)
        # Standard (d-1)-simplex measure via Gram determinant [G]
        edges = [[V_simp[r+1][j] - V_simp[0][j] for j in range(len(V_simp[0]))] for r in range(d-1)]
        gram = [[sum(edges[r][c] * edges[s][c] for c in range(len(edges[0]))) for s in range(d-1)] for r in range(d-1)]
        det_val = determinant(gram)
        a_i = (det_val ** 0.5) / factorial(d - 1)

        # Compute average barycentric coordinates over the sub-simplex
        b_bar = [sum(P[idx][j] for idx in indices) / d for j in range(d)]

        # Accumulate weighted function values: I += a_i * (b_bar^T F)
        for j in range(m):
            dot_prod = sum(b_bar[r] * F[r][j] for r in range(d))
            I[j] += a_i * dot_prod

    return I

def determinant(M):
    # Standard recursive determinant calculation for square matrix M [G]
    n = len(M)
    if n == 1: return M[0][0]
    if n == 2: return M[0][0]*M[1][1] - M[0][1]*M[1][0]
    det = 0
    for c in range(n):
        minor = [[M[r][cc] for cc in range(n) if cc != c] for r in range(1, n)]
        det += ((-1) ** c) * M[0][c] * determinant(minor)
    return det

def factorial(n):
    res = 1
    for i in range(2, n + 1): res *= i
    return res
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Operating characteristics
- **Time Complexity:** $O(k \cdot d \cdot m)$, where $k$ is the number of vertices, $d$ is the dimension, and $m$ is the number of functions [G].
- **Memory Complexity:** $O(k \cdot d + d \cdot m)$ for storing the polytope and function coefficients [G].
- **Strengths:** Exact integration for linear fields; efficient triangulation from a single vertex; avoids higher-order moment calculations [G].
- **Limitations:** Only applicable to linear functions; requires the polytope to be triangulable from a single vertex (star-shaped with respect to the first vertex) [G].

## Background
Not given in the sources.

## Sources
[S1] Differentiable Voxelization of Surface Representations, https://doi.org/10.1145/3799902.3811203, fetched 2026-10-27
[S2] Differentiable Voxelization of Surface Representations, https://www.semanticscholar.org/paper/Differentiable-Voxelization-of-Surface-Djuren-Finnendahl/27e8eb592ed043ace6d507afd6f23390b2ec7b8a, fetched 2026-11-06
