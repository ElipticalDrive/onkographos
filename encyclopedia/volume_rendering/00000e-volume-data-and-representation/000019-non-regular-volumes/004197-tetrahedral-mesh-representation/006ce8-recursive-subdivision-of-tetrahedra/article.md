# Recursive Subdivision of Tetrahedra

Also called: Hierarchical Tetrahedral Meshing, Implicit Subdivision

## Overview
Recursive Subdivision of Tetrahedra is a technique for generating high-resolution tetrahedral meshes from a coarse base mesh without explicitly storing the refined geometry [S1]. It solves the memory and complexity constraints of storing dense unstructured meshes by implicitly defining the mesh hierarchy through a fixed subdivision pattern [S1]. Unlike explicit mesh representations, this method allows for efficient multi-resolution feature encoding and on-the-fly sampling, making it suitable for deformation and animation tasks where memory usage must be minimized [S1].

## How it works
**Inputs:**
*   A coarse tetrahedral mesh defined by vertices $\mathbf{v}_i^\ell$ at level $\ell$ [S1].
*   A sampling point $\mathbf{p}$ in 3D space [G].
*   The total number of subdivision levels $L$ [S1].

**Outputs:**
*   The barycentric coordinates $\boldsymbol{\alpha}^{\ell+1}$ of the point $\mathbf{p}$ within the specific child tetrahedron at level $\ell+1$ [S1].
*   The vertex positions of the finest-level child tetrahedron containing $\mathbf{p}$ [S1].

**Data Structures:**
*   **Coarse Mesh:** Stores vertex positions $\mathbf{v}_i^\ell \in \mathbb{R}^3$ for the base level $\ell=0$ [S1].
*   **Subdivision Pattern:** A fixed, uniform pattern for connecting edge midpoints that is applied identically to all tetrahedra [S1].
*   **Coefficient Matrices ($C_k$):** Eight $4 \times 4$ constant matrices, one for each child configuration $k \in \{0, \dots, 7\}$, mapping parent barycentric coordinates to child barycentric coordinates [S1].

**Algorithm Steps:**

1.  **Initialization:** Start with the coarse mesh at level $\ell=0$ [S1]. For a query point $\mathbf{p}$, determine its initial barycentric coordinates $\boldsymbol{\alpha}^0 = (\alpha_0^0, \alpha_1^0, \alpha_2^0, \alpha_3^0)$ relative to the containing tetrahedron in the coarse mesh [G]. If $\mathbf{p}$ is not in the coarse mesh, the method is undefined for that point [S1].
2.  **Recursive Subdivision Loop:** For each level $\ell$ from $0$ to $L-2$ (performing $L-1$ subdivision steps):
    a.  **Identify Child Configuration:** Determine which of the eight child tetrahedra contains $\mathbf{p}$ based on the current barycentric coordinates $\boldsymbol{\alpha}^\ell$ [S1].
        *   **Corner Check:** If any $\alpha_i^\ell > 0.5$, the point is located at one of the four corners of the parent tetrahedron [S1].
        *   **Boundary Check:** If any $\alpha_i^\ell = 0.5$, the point lies on a shared face between two adjacent child tetrahedra [S1]. Assign the point to either adjacent tetrahedron; the final feature interpolation result is unaffected [S1].
        *   **Central Check:** If all $\alpha_i^\ell < 0.5$, the point is positioned within one of the four central child tetrahedra [S1]. Determine the specific child by evaluating the sums $\alpha_1^\ell + \alpha_2^\ell$ and $\alpha_2^\ell + \alpha_3^\ell$ against $0.5$ [S1].
    b.  **Update Coordinates:** Once the child index $k$ is identified, compute the barycentric coordinates for the next level using the pre-determined constant coefficient matrix $C_k$:
        $$ \boldsymbol{\alpha}^{\ell+1} = C_k \boldsymbol{\alpha}^\ell $$
        where $\boldsymbol{\alpha}^{\ell+1} = (\alpha_0^{\ell+1}, \alpha_1^{\ell+1}, \alpha_2^{\ell+1}, \alpha_3^{\ell+1})$ [S1].
3.  **Feature Sampling:** After $L-1$ subdivisions, the final barycentric coordinates $\boldsymbol{\alpha}^{L-1}$ and the vertex positions of the finest-level child tetrahedron are used to interpolate features [S1]. The position $\mathbf{p}$ remains consistent with the representation:
    $$ \mathbf{p} = \sum_{i=0}^{3} \alpha_i^\ell \mathbf{v}_i^\ell $$
    This holds for any level $\ell$ if the vertices $\mathbf{v}_i^\ell$ are the vertices of the tetrahedron at that level containing $\mathbf{p}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def point_in_tetrahedron_and_barycentrics(p, v0, v1, v2, v3):
    """
    Computes barycentric coordinates of point p relative to tetrahedron (v0, v1, v2, v3).
    Returns (alpha0, alpha1, alpha2, alpha3). Standard linear algebra solution [G].
    """
    import numpy as np
    # Form matrix of edge vectors from v0
    M = np.column_stack((v1 - v0, v2 - v0, v3 - v0))
    # Solve M * [a1, a2, a3]^T = (p - v0)
    a1, a2, a3 = np.linalg.solve(M, p - v0)
    a0 = 1.0 - a1 - a2 - a3
    return (a0, a1, a2, a3)

def get_child_index(alpha):
    """
    Determines the index k in {0..7} of the child tetrahedron containing the point.
    The exact mapping to k depends on the specific uniform subdivision pattern [S1].
    This implementation provides a deterministic mapping for the conditions.
    """
    a0, a1, a2, a3 = alpha
    # Boundary check (alpha == 0.5)
    if abs(a0 - 0.5) < 1e-9 or abs(a1 - 0.5) < 1e-9 or abs(a2 - 0.5) < 1e-9 or abs(a3 - 0.5) < 1e-9:
        return 0 # Deterministic assignment; result invariant [S1]
    # Corner checks
    if a0 > 0.5: return 0
    if a1 > 0.5: return 1
    if a2 > 0.5: return 2
    if a3 > 0.5: return 3
    # Central checks
    s12 = a1 + a2
    s23 = a2 + a3
    if s12 > 0.5 and s23 > 0.5: return 4
    if s12 <= 0.5 and s23 <= 0.5: return 5
    if s12 > 0.5 and s23 <= 0.5: return 6
    return 7 # s12 <= 0.5 and s23 > 0.5

def recursive_subdivision_step(alpha, C_matrices):
    """
    Performs one level of recursive subdivision.
    alpha: current barycentric coordinates (tuple/list of 4 floats)
    C_matrices: list of 8 matrices (4x4) for each child k
    """
    k = get_child_index(alpha)
    C_k = C_matrices[k]
    # Matrix multiplication: alpha_new = C_k * alpha
    alpha_new = [sum(C_k[i][j] * alpha[j] for j in range(4)) for i in range(4)]
    return alpha_new, k

def sample_point(p, coarse_mesh_vertices, L, C_matrices):
    """
    Samples features at point p using recursive subdivision.
    p: 3D point
    coarse_mesh_vertices: list of vertices for the coarse mesh
    L: total number of levels
    C_matrices: list of 8 coefficient matrices
    """
    # 1. Find containing tetrahedron in coarse mesh and compute initial alpha [G]
    # Assumes coarse_mesh_vertices is structured as list of tetrahedra, each with 4 vertices.
    tet_idx, alpha = point_in_tetrahedron_and_barycentrics(p, *coarse_mesh_vertices[tet_idx])
    
    # 2. Recursively subdivide for L-1 steps (L includes initial level)
    current_alpha = alpha
    for _ in range(L - 1):
        current_alpha, child_k = recursive_subdivision_step(current_alpha, C_matrices)
        
    # 3. The final alpha corresponds to the position within the finest-level child tetrahedron.
    # Vertex positions for the finest tetrahedron are computed implicitly from coarse vertices
    # and the subdivision path, or retrieved from a feature hash table [S1].
    return current_alpha, child_k
```

**Parameters:**
*   $L$: Total number of levels in the subdivision hierarchy, including the initial coarse mesh level and the total number of subdivision levels [S1].

**Edge Cases and Pitfalls:**
*   **Boundary Points:** If a sampling point lies exactly on a shared face between two child tetrahedra (i.e., some $\alpha_i^\ell = 0.5$), it can be assigned to either adjacent tetrahedron without affecting the final feature interpolation result [S1].
*   **Precision:** Floating-point precision issues may arise when checking $\alpha_i^\ell = 0.5$ or $\alpha_i^\ell > 0.5$. A small epsilon should be used for comparisons [G].
*   **Subdivision Pattern:** The method relies on a specific, uniform subdivision pattern [S1]. The exact mapping of barycentric conditions to child indices $k$ depends on this pattern [S1].

## Operating characteristics
*   **Memory:** Significantly reduces memory usage compared to storing explicit high-resolution meshes, as only the coarse mesh and hash tables for features are stored [S1].
*   **Time Complexity:** Sampling a point requires $O(L)$ operations, where $L$ is the number of subdivision levels [S1]. Each level involves a constant number of arithmetic operations to determine the child index and update barycentric coordinates [S1].
*   **Scalability:** Enables high-resolution representation by increasing $L$ without increasing storage costs linearly with resolution [S1].
*   **Strengths:** Efficient multi-resolution feature encoding, seamless integration with neural representations (e.g., Instant-NGP hash tables), and support for deformation and animation [S1].
*   **Limitations:** Requires a specific uniform subdivision pattern; the mapping of conditions to child indices is non-trivial and pattern-dependent [S1].

## Background
The method was introduced in the context of DeformRF, a framework that combines the manipulability of tetrahedral meshes with the high-quality rendering capabilities of feature grid representations [S1]. It was designed to bypass complex and resource-intensive tetrahedralization processes while maintaining high-fidelity rendering [S1]. The approach is inspired by the efficient encoding strategy of Instant-NGP, adapting it to multi-resolution tetrahedral meshes [S1].

## Sources
[S1] Deformable NeRF using Recursively Subdivided Tetrahedra, https://doi.org/10.1145/3664647.3681019, fetched 2026-10-26
