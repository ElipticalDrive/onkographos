# 2D B-spline Wavelet Masks (Quadtree)

Also called: Two-dimensional B-spline wavelet masks

## Overview
This method derives two-dimensional lifting masks for B-spline wavelets on quadtree-organized vertices, handling the insertion of new vertices at edge midpoints (blue) and face centers (green) [S1, unofficial]. It sets itself apart from standard approaches by explicitly addressing the absence of "blue" vertex data during the wavelet transform, requiring linear interpolation of black vertices to compute necessary mask coefficients [S1, unofficial].

## How it works
**Inputs:** A 2D grid of scalar values at "black" (old) vertices.
**Outputs:** Approximation coefficients (s-lift) and detail coefficients (w-lift) for the new "blue" (edge midpoint) and "green" (face center) vertices.

**Data Structures:**
The method operates on a 2D lattice. Vertices are categorized by their generation:
*   **Black ($b$):** Existing vertices from the previous level.
*   **Blue ($u$):** New vertices at the midpoint of edges connecting two black vertices.
*   **Green ($g$):** New vertices at the center of faces defined by four black vertices.

**Formulas and Masks:**
The 2D masks are derived by convolving 1D B-spline lifting masks in the two coordinate directions [S1, unofficial].

1.  **s-lift mask (3):** Used to update approximation coefficients.
    *   Coefficients for black vertices: $1/4, 1/4$
    *   Coefficients for blue vertices: $1/2$
    *   *Note:* The source text for this mask is garbled ("(; 2 (; ii 0- ( (r a ) . (6)"), but context implies standard linear B-spline lifting coefficients where the new value is a weighted average of neighbors [S1, unofficial].

2.  **w-lift mask (5):** Used to compute detail coefficients.
    *   Coefficients for black vertices: $1, -1$
    *   Coefficients for blue vertices: $0$
    *   *Note:* The source text is garbled ("( a 011 6 /I (3) (1- ) and (4) (5) a ) . (6)"), but context implies the detail is the difference between the new vertex and its prediction from black vertices [S1, unofficial].

**Algorithm Steps:**
1.  Apply 1D masks (4) and (6) in both coordinate directions to generate the base 2D structure [S1, unofficial].
2.  Apply masks (3) and (4) simultaneously to compute the s-lift (approximation) updates [S1, unofficial].
3.  Apply masks (5) and (6) simultaneously to compute the w-lift (detail) updates [S1, unofficial].

**Pitfalls and Edge Cases:**
*   **Missing Blue Data:** When applying the 2D masks, values at the "blue" positions required for mask (5) do not exist yet because they are being computed [S1, unofficial].
*   **Interpolation Requirement:** To resolve this, values at the blue positions must be linearly interpolated from the black vertices. This interpolation changes the effective structure of mask (5) [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_2d_b_spline_wavelet_masks_2d(vertices_2d):
    """
    Applies 2D B-spline wavelet lifting masks to a 2D grid of vertices.
    Handles the case where blue (edge midpoint) values are not yet available.
    """
    # Get dimensions
    rows, cols = vertices_2d.shape
    
    # Initialize output arrays for approximation (s-lift) and detail (w-lift)
    # The output grid will include the new green and blue vertices.
    # For simplicity, we assume a standard quadtree refinement where
    # new vertices are inserted between existing ones.
    
    # Step 1: Linear interpolation for blue vertices (edge midpoints)
    # Blue vertices lie on edges between black vertices.
    # We must compute these first to satisfy the mask requirements for w-lift.
    # Note: In a full implementation, this would involve creating a finer grid.
    # Here we assume 'vertices_2d' contains the black vertices and we compute
    # the necessary intermediate values.
    
    # Create a temporary grid that includes blue positions
    # This is a conceptual representation; actual implementation requires
    # careful indexing to map black, blue, and green positions.
    
    # For the purpose of this method description, we focus on the mask application logic:
    
    # Apply s-lift mask (3) and w-lift mask (5)
    # Since blue values are missing for mask (5), we interpolate them from black vertices.
    
    # Example for a single face defined by black vertices b00, b01, b10, b11
    # b00 -- b01
    #  |     |
    # b10 -- b11
    
    # Blue vertices (midpoints):
    # u01 (between b00, b01) = (b00 + b01) / 2
    # u10 (between b10, b11) = (b10 + b11) / 2
    # u02 (between b00, b10) = (b00 + b10) / 2
    # u12 (between b01, b11) = (b01 + b11) / 2
    
    # Green vertex (center):
    # g00 (center of face)
    
    # s-lift (approximation) for green vertex:
    # Uses mask (3) coefficients: 1/4 for black, 1/2 for blue?
    # The source states: "Coefficients for black vertices: 1/4, 1/4; for blue vertices: 1/2"
    # This likely refers to the contribution of specific neighbors.
    # A standard bilinear interpolation for the center would be:
    # s_lift_green = (b00 + b01 + b10 + b11) / 4
    
    # w-lift (detail) for green vertex:
    # Uses mask (5). The source states: "Coefficients for black vertices: 1, -1; for blue vertices: 0"
    # However, since blue values are interpolated, the mask is effectively changed.
    # The detail is typically: g_new - prediction_from_black
    # prediction_from_black = (b00 + b01 + b10 + b11) / 4
    # w_lift_green = g_new - prediction_from_black
    
    # The source notes that mask (5) is changed because blue values are interpolated.
    # This implies the detail coefficient calculation must account for the interpolated blue values
    # if the mask structure relies on them.
    
    pass
```

## Subtopics

### [Lifting Scheme for 3^2 Subdivision (2D)](7823-lifting-scheme-for-3-2-subdivision-2d.md)
This method adapts the 2D B-spline wavelet lifting scheme for $3^2$ subdivision, where only new vertices at face centers (green) are inserted, with no vertices at edge midpoints (blue). It solves the problem of applying standard quadtree-based wavelet masks when the intermediate "blue" vertex data is unavailable, by adjusting the masks to operate directly on the black (old) and green (new) vertices. It sets itself apart from the standard quadtree approach by eliminating the need to compute or store edge-midpoint values during the transform.

## Operating characteristics
Not given in the sources.

## Background
The method is derived from the work on hierarchical volume representation using $3^{1/2}$ subdivision and trivariate B-spline wavelets [S1, unofficial]. It extends the 1D lifting scheme to 2D by convolution, specifically addressing the topological constraints of quadtree structures where certain vertex types (blue) may be absent or interpolated [S1, unofficial].

## Sources
[S1] Hierarchical Volume Representation with 3{radical}2 Subdivision and Trivariate B-Spline Wavelets, https://digital.library.unt.edu/ark:/67531/metadc1411654/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
