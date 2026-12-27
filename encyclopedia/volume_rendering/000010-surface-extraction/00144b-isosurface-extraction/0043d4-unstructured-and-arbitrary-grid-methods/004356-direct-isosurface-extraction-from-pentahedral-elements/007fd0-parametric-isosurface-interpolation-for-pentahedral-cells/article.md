# Parametric Isosurface Interpolation for Pentahedral Cells

Also called: Pentahedral interpolation, Square pyramid and triangular prism interpolation

## Overview
Parametric isosurface interpolation extracts isosurfaces of scalar fields defined on hybrid unstructured grids containing pentahedral elements (square pyramids and right triangular prisms) directly, avoiding subdivision into tetrahedra or indirect triangulation [S1]. It sets itself apart from sibling methods by defining a continuous parametric representation using barycentric coordinates and an axial parameter, ensuring continuity across element boundaries without intermediate mesh conversion [S1].

## How it works
**Inputs:**
*   Scalar field values $F_v$ at the vertices of a pentahedral cell [S1].
*   Geometric coordinates $P_v$ of the vertices of the cell [S1].
*   Target isosurface value $F_{iso}$ [S1].

**Outputs:**
*   Interpolated point $P(x, y, z)$ on the isosurface within the cell [S1].
*   Normal vector at $P$, computed via the gradient of the interpolation function [G].

**Data Structures:**
*   **Cell Vertices & Indexing:** For a $k$-node cell, there are $2^k$ topological cases [S1]. Each bit in a case string corresponds to a specific vertex, set to 1 if the vertex value is $\ge F_{iso}$, and 0 otherwise [S1]. A 5-node square pyramid yields 32 cases, reduced to 6 unique configurations via mirroring, rotation, and complementation [S1]. A 6-node right triangular prism yields 64 cases, reduced to 8 unique configurations [S1].
*   **Lookup Table (LUT):** Maps the case bit-string to a topological configuration and edge-intersection pattern [S1].

**Parameters:**
*   $u$: Axial parameter along edges connecting corresponding base and top vertices, $0.0 \le u \le 1.0$ [S1].
*   $\alpha, \beta, \gamma$: Barycentric coordinates within a triangular slice, $0.0 \le \alpha, \beta, \gamma \le 1.0$ and $\alpha + \beta + \gamma = 1$ [S1].

**Steps:**
1.  **Determine parameter $u$:** The parameter $u$ defines the triangular slice containing the query point $P$. The slice vertices are interpolated linearly along axial edges:
    $$
    \begin{aligned}
    P'_{1000} &= P_{1000} + u(P_{1001} - P_{1000}) \\
    P'_{0100} &= P_{0100} + u(P_{0101} - P_{0100}) \\
    P'_{0010} &= P_{0010} + u(P_{0011} - P_{0010})
    \end{aligned}
    $$
    [S1]
    *For right triangular prisms:* Compute the normal $\hat{n} = \{A, B, C\}^T$ to the base triangle $P_{1000}P_{0100}P_{0010}$ and form the plane equation $Ax + By + Cz + D_0 = 0$ [S1]. Compute $D_1$ for the opposite face using one of its vertices: $D_1 = -(Ax + By + Cz)$ [S1]. Solve for $u$:
    $$
    u = \frac{-(Ax + By + Cz + D_0)}{D_1 - D_0}
    $$
    [S1]
    More generally, $u$ is the real root of the cubic equation enforcing coplanarity:
    $$
    (P'_{1000} - P) \cdot ((P'_{0100} - P) \times (P'_{0010} - P)) = 0
    $$
    [S1]
    For right triangular prisms, a unique real root satisfying $0.0 \le u \le 1.0$ exists [S1]. For square pyramids, $u$ is obtained via equivalent plane-intersection logic when bases are parallel [S1].

2.  **Determine barycentric coordinates $(\alpha, \beta, \gamma)$:** Compute the area ratios of the triangle formed by $P$ and the slice vertices relative to the total slice area: $\alpha = \text{Area}(P, P'_{0100}, P'_{0010}) / \text{Area}(P'_{1000}, P'_{0100}, P'_{0010})$, and similarly for $\beta, \gamma$ [S1].

3.  **Interpolate scalar value:** Evaluate the field at $P$ using the parametric interpolation function:
    $$
    F(x, y, z) = (1 - u)(F_{1000}\alpha + F_{0100}\beta + F_{0010}\gamma) + u(F_{1001}\alpha + F_{0101}\beta + F_{0011}\gamma)
    $$
    [S1]

4.  **Solve for isosurface point:** Find $P$ such that $F(x, y, z) = F_{iso}$ [S1]. This is typically solved by iterating on $u$ or solving the resulting polynomial, as $\alpha, \beta, \gamma$ depend on the slice position which depends on $u$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interpolate_pentahedral(P_base, P_top, F_base, F_top, P_target, F_iso):
    # P_base: 3 vertices of bottom triangle [P1000, P0100, P0010]
    # P_top: 3 vertices of top triangle [P1001, P0101, P0011]
    # F_base, F_top: scalar values at corresponding vertices
    # P_target: query point on isosurface
    
    # 1. Solve for u using plane intersection or cubic root
    # Compute normal to base triangle
    n = cross(P_base[1] - P_base[0], P_base[2] - P_base[0])
    A, B, C = n
    D0 = -dot(n, P_base[0])
    
    # Compute D1 from opposite face vertex
    D1 = -dot(n, P_top[0])
    
    # Solve linear u (or use cubic solver for general case)
    denom = D1 - D0
    if abs(denom) < 1e-9:
        return None  # Degenerate cell
    u = -(dot(n, P_target) + D0) / denom
    u = max(0.0, min(1.0, u))  # Clamp to valid range
    
    # 2. Interpolate slice vertices
    P_prime = [P_base[i] + u * (P_top[i] - P_base[i]) for i in range(3)]
    
    # 3. Compute barycentric coordinates
    area_total = 0.5 * norm(cross(P_prime[1] - P_prime[0], P_prime[2] - P_prime[0]))
    if area_total < 1e-9:
        return None  # Degenerate slice
    alpha = 0.5 * norm(cross(P_prime[1] - P_target, P_prime[2] - P_target)) / area_total
    beta = 0.5 * norm(cross(P_prime[2] - P_target, P_prime[0] - P_target)) / area_total
    gamma = 1.0 - alpha - beta
    
    # 4. Interpolate scalar field
    F_val = (1 - u) * (F_base[0]*alpha + F_base[1]*beta + F_base[2]*gamma) + \
            u * (F_top[0]*alpha + F_top[1]*beta + F_top[2]*gamma)
            
    # 5. Compute normal via gradient of F (symbolic or finite difference)
    normal = compute_gradient(P_target, P_base, P_top, F_base, F_top, u, alpha, beta, gamma)
    
    return P_target, F_val, normal
```

**Ambiguity Resolution:**
Quadrilateral faces in pentahedral cells can lead to topological ambiguities [S1]. These are resolved using the asymptotic decider [S1, Nielson and Hamann, 1991]. Configuration 4 contains a single ambiguous face, ABCD; subconfigurations 4.0 and 4.1 occur when ABCD is "separated" and "connected", respectively [S1]. Configuration 5 contains two ambiguous faces, ABCD and CDFE. Subconfigurations 5.0 and 5.3 have both faces separated and connected, respectively. Subconfigurations 5.1 and 5.2 are complementary: in 5.1, ABCD is separated and CDFE is connected; in 5.2, vice versa [S1].

**Pitfalls:**
*   Configurations 5.1 and 5.2 of right triangular prisms require additional vertices (tangent points) to obtain accurate topological representation, as the isosurface assumes a specific topological type [S1].
*   Precision issues may arise when solving the cubic equation for $u$ or when vertices are nearly coplanar [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Scaling:** Not given in the sources. [G]
*   **Strengths:** Ensures continuity across element boundaries; reduces lookup table size via symmetry (32 to 6 for pyramids, 64 to 8 for prisms) [S1].
*   **Limitations:** Requires handling of ambiguous configurations (5.1, 5.2) with tangent points; degenerate cells (coplanar vertices) require guards [S1, G].
*   **When to use:** When working with hybrid unstructured grids containing pentahedral elements and direct extraction is required [S1].

## Background
The method was developed to handle isosurface extraction from hybrid unstructured grids containing pentahedral elements without tetrahedral subdivision [S1]. It builds on parametric interpolation and barycentric coordinate theory [S1]. The asymptotic decider for resolving quadrilateral face ambiguities was adapted from Nielson and Hamann (1991) [S1]. The specific case reduction and parametric formulation for pentahedral cells are detailed in the source [S1].

## Sources
[S1] Isosurface Extraction from Hybrid Unstructured Grids Containing ..., https://pdfs.semanticscholar.org/3542/f572e227aa27b53bb9cef80b3569f53a2654.pdf, fetched 2026-12-26
