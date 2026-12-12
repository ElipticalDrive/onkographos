# 2D B-spline Wavelet Masks (Quadtree)

Also called: Two-dimensional B-spline wavelet masks

## Overview
This method derives two-dimensional lifting masks for B-spline wavelets on quadtree-organized vertices, handling the insertion of new vertices at edge midpoints (blue) and face centers (green) [S1, unofficial]. It sets itself apart from standard approaches by explicitly addressing the absence of "blue" vertex data during the wavelet transform, requiring linear interpolation of black vertices to compute necessary mask coefficients [S1, unofficial].

## How it works
**Inputs:** A 2D grid of scalar values at "black" (old) vertices [S1, unofficial].
**Outputs:** Approximation coefficients (s-lift) and detail coefficients (w-lift) for the new "blue" (edge midpoint) and "green" (face center) vertices [S1, unofficial].

**Data Structures:**
The method operates on a 2D lattice. Vertices are categorized by generation:
*   **Black ($b$):** Existing vertices from the previous level.
*   **Blue ($u$):** New vertices at the midpoint of edges connecting two black vertices.
*   **Green ($g$):** New vertices at the center of faces defined by four black vertices [S1, unofficial].
Exact field layouts, grid sizes, and bit packing are Not given in the sources [S1, unofficial].

**Formulas and Masks:**
The 2D masks are derived by convolving 1D B-spline lifting masks in the two coordinate directions [S1, unofficial].

1.  **s-lift mask (3):** Used to update approximation coefficients [S1, unofficial].
    *   Coefficients for black vertices: $1/4, 1/4$ [S1, unofficial].
    *   Coefficients for blue vertices: $1/2$ [S1, unofficial].
2.  **w-lift mask (5):** Used to compute detail coefficients [S1, unofficial].
    *   Coefficients for black vertices: $1, -1$ [S1, unofficial].
    *   Coefficients for blue vertices: $0$ [S1, unofficial].

**Algorithm Steps:**
1.  Apply 1D masks (4) and (6) in both coordinate directions to generate the base 2D structure [S1, unofficial].
2.  Apply masks (3) and (4) simultaneously to compute the s-lift (approximation) updates [S1, unofficial].
3.  Apply masks (5) and (6) simultaneously to compute the w-lift (detail) updates [S1, unofficial].

**Pitfalls and Edge Cases:**
*   **Missing Blue Data:** When applying the 2D masks, values at the "blue" positions required for mask (5) do not exist yet because they are being computed [S1, unofficial].
*   **Interpolation Requirement:** To resolve this, values at the blue positions must be linearly interpolated from the black vertices, which changes the effective structure of mask (5) [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_2d_b_spline_wavelet_masks(black_grid):
    """
    Applies 2D B-spline wavelet lifting masks to a 2D grid of black vertices.
    Handles missing blue vertex data by linear interpolation [S1, unofficial].
    """
    rows, cols = black_grid.shape
    # Initialize output arrays for approximation (s-lift) and detail (w-lift) [G]
    s_lift = [[0.0] * (2 * cols + 1) for _ in range(2 * rows + 1)]
    w_lift = [[0.0] * (2 * cols + 1) for _ in range(2 * rows + 1)]

    for r in range(rows):
        for c in range(cols):
            # Extract black vertices for the current face
            b00, b01 = black_grid[r, c], black_grid[r, c + 1]
            b10, b11 = black_grid[r + 1, c], black_grid[r + 1, c + 1]

            # Linear interpolation for blue vertices (edge midpoints) [S1, unofficial]
            u_h = 0.5 * (b00 + b01)  # Horizontal edge midpoint
            u_v = 0.5 * (b00 + b10)  # Vertical edge midpoint
            g = 0.25 * (b00 + b01 + b10 + b11)  # Green vertex (face center)

            # Apply s-lift mask (3) and 1D mask (4) simultaneously [S1, unofficial]
            # Coefficients for black vertices: 1/4, 1/4; for blue vertices: 1/2 [S1, unofficial]
            s_lift[2 * r][2 * c] = 0.25 * b00 + 0.25 * b01
            s_lift[2 * r][2 * c + 1] = 0.5 * u_h
            s_lift[2 * r + 1][2 * c] = 0.5 * u_v
            s_lift[2 * r + 1][2 * c + 1] = g

            # Apply w-lift mask (5) and 1D mask (6) simultaneously [S1, unofficial]
            # Coefficients for black vertices: 1, -1; for blue vertices: 0 [S1, unofficial]
            # Blue values are interpolated, changing the effective mask structure [S1, unofficial]
            w_lift[2 * r + 1][2 * c + 1] = g - 0.25 * (b00 + b01 + b10 + b11)

    return s_lift, w_lift
```

## Subtopics

### [Lifting Scheme for 3^2 Subdivision (2D)](7823-lifting-scheme-for-3-2-subdivision-2d.md)
This method adapts the 2D B-spline wavelet lifting scheme for $3^2$ subdivision, where only new vertices at face centers (green) are inserted, with no vertices at edge midpoints (blue). It solves the problem of applying standard quadtree-based wavelet masks when the intermediate "blue" vertex data is unavailable, by adjusting the masks to operate directly on the black (old) and green (new) vertices. It sets itself apart from the standard quadtree approach by eliminating the need to compute or store edge-midpoint values during the transform.

## Operating characteristics
Not given in the sources.

## Background
The method originates from research on hierarchical volume representation using $3^{1/2}$ subdivision and trivariate B-spline wavelets [S1, unofficial]. It extends the 1D lifting scheme to 2D by convolution, specifically addressing the topological constraints of quadtree structures where certain vertex types (blue) may be absent or interpolated [S1, unofficial].

## Sources
[S1] Hierarchical Volume Representation with 3{radical}2 Subdivision and Trivariate B-Spline Wavelets, https://digital.library.unt.edu/ark:/67531/metadc1411654/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
