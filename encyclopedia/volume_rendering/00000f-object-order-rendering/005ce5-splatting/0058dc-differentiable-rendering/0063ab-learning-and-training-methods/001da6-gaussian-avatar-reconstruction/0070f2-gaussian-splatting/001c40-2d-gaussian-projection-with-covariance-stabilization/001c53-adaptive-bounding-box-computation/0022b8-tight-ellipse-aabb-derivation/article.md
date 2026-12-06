# Tight Ellipse AABB Derivation

Also called: Ellipse AABB Computation, Tight AABB Ellipse Culling, Tight Elliptical Bounding Box, Tight bounding box for ellipse

## Overview
An algorithm to compute the axis-aligned tight bounding box (AABB) of a projected 2D Gaussian ellipse in constant time, used to determine the rectangular tile extent for rasterization [S1, S2]. It replaces the loose circular bounding box of standard 3D Gaussian Splatting (3DGS) with a tight fit around the ellipse defined by an opacity threshold, significantly reducing false-positive tile intersections [S1, S2]. Unlike [AccuTile](3037-accutile.md), which iterates to find exact intersections, this method provides a static geometric bound suitable for initial culling and spatial indexing [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Two 2D basis vectors $\mathbf{a}, \mathbf{b} \in \mathbb{R}^2$ defining the orientation and scale of the projected 2D Gaussian ellipse [S2].
*   **Output:** The minimum and maximum coordinates $(x_{min}, y_{min})$ and $(x_{max}, y_{max})$ of the axis-aligned bounding box enclosing the ellipse [S2].

**Data Structures:**
*   $\mathbf{a} = [a_x, a_y]^T$ [S2].
*   $\mathbf{b} = [b_x, b_y]^T$ [S2].
*   Matrix $D \in \mathbb{R}^{2 \times 2}$ [S2].
*   Matrix $C \in \mathbb{R}^{2 \times 2}$ [S2].

**Steps:**
1.  **Construct Matrix D:** Compute the symmetric $2 \times 2$ matrix $D$ using the outer products of the basis vectors:
    $$ D \coloneqq \mathbf{a}\mathbf{a}^T + \mathbf{b}\mathbf{b}^T $$
    Explicitly:
    $$ D = \begin{bmatrix} a_x^2 + b_x^2 & a_x a_y + b_x b_y \\ a_x a_y + b_x b_y & a_y^2 + b_y^2 \end{bmatrix} $$ [S2].
2.  **Compute Inverse Matrix C:** Calculate the inverse of $D$:
    $$ C \coloneqq D^{-1} $$ [S2].
    Let $C = \begin{bmatrix} c_{00} & c_{01} \\ c_{10} & c_{11} \end{bmatrix}$ [S2]. Since $D$ is symmetric, $C$ is also symmetric ($c_{01} = c_{10}$) [G].
3.  **Define Implicit Equation:** The ellipse is defined by the implicit equation $f(x, y) = 0$ derived from $C$ [S2].
4.  **Compute Vertical Extents:** Find the points on the ellipse where the gradient $\nabla f$ is horizontal (i.e., the tangent is vertical) [S2]. This corresponds to the left and right edges of the AABB [S2]. Mathematically, for an ellipse $\mathbf{x}^T C \mathbf{x} = 1$, the vertical tangents occur where $\frac{\partial f}{\partial y} = 0$ [G]. This leads to $x = \pm \sqrt{\frac{c_{11}}{c_{00}c_{11} - c_{01}^2}}$ if normalized, or derived directly from the basis vectors [G]. The source references a simplified formula that saves arithmetic instructions compared to Hanson et al. [HTL*25] [S2].
5.  **Compute Horizontal Extents:** Apply the same derivation swapping $x$ and $y$ (and indices 0 and 1) to find the top and bottom edges of the AABB [S2].
6.  **Combine Bounds:** The final AABB bounds are determined by the computed extents [S2]. In the context of rasterization, these coordinates are divided by tile size, rounded, and clipped to the image boundary to obtain the rectangular tile extent [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_tight_ellipse_aabb(a_x: float, a_y: float, b_x: float, b_y: float) -> tuple[float, float, float, float]:
    d00 = a_x * a_x + b_x * b_x
    d01 = a_x * a_y + b_x * b_y
    d11 = a_y * a_y + b_y * b_y
    
    det_D = d00 * d11 - d01 * d01
    if det_D == 0.0:
        return (0.0, 0.0, 0.0, 0.0)
        
    c00 = d11 / det_D
    c01 = -d01 / det_D
    c11 = d00 / det_D
    
    det_C = c00 * c11 - c01 * c01
    
    x_extent = (c11 / det_C) ** 0.5
    y_extent = (c00 / det_C) ** 0.5
    
    return (-x_extent, -y_extent, x_extent, y_extent)
```

**Parameters:**
*   Opacity threshold $\sigma_i$: Determines the exact pixel extent of the Gaussian as an ellipse [S1].

**Edge Cases and Pitfalls:**
*   **False Negatives:** Using an approximate tile-ellipse intersection test may produce occasional false-negatives [S2]. This is acceptable for editors operating on fully-trained models but would negatively influence convergence in gradient descent-based optimization [S2].
*   **Precision:** The method relies on constant-time arithmetic. Numerical stability of the matrix inversion $D^{-1}$ should be considered if $D$ is near-singular (degenerate ellipse) [G].

## Subtopics

### [AccuTile](3037-accutile.md)
Identifies exact tile intersections by iterating over the shorter SnugBox side, reducing tile count further than SnugBox. Choose when exact rasterization bounds are needed over initial culling.

### [Three-Sigma AABB Blended Radius](20577-three-sigma-aabb-blended-radius.md)
Blends volume-equivalent and RMS radii with an aspect penalty to create a conservative scalar radius for spatial indexing. Choose when a single bounding radius is preferred over a full AABB.

## Operating characteristics
*   **Time Complexity:** Constant time $O(1)$ per splat for the bounding box computation [S1].
*   **Memory Complexity:** Minimal additional memory; only requires storing the basis vectors and the resulting 4 scalar bounds [S1, S2].
*   **Performance:** Significantly improves performance by removing the majority of false-positives compared to 3DGS's bounding circle approach [S2]. The simplified formula saves arithmetic instructions compared to Hanson et al. [HTL*25] [S2].
*   **Strengths:** Tight fit reduces redundant rasterization; constant time computation; simple implementation [S1, S2].
*   **Limitations:** Approximate tests may cause false-negatives, which are detrimental to optimization convergence [S2].

## Background
The method originates from the SnugBox algorithm, introduced to address the inefficiency of 3D Gaussian Splatting's circular bounding boxes [S1]. It was concurrently developed with similar work by Hanson et al. [HTL*25] [S2]. The derivation is detailed in Appendix A of the Splatshop paper [S2].

## Sources
[S1] Speedy-Splat: Fast 3D Gaussian Splatting with Sparse Pixels and Sparse ..., https://speedysplat.github.io/, fetched 2026-10-28
[S2] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
