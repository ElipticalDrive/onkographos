# Lifting Scheme for 3^2 Subdivision (2D)
Also called: 2D B-spline wavelets for 3^2 subdivision

## Overview
This method adapts the 2D B-spline wavelet lifting scheme for $3^2$ subdivision, a variant where only new vertices at face centers (green) are inserted, with no vertices at edge midpoints (blue) [S1, unofficial]. It solves the problem of applying standard quadtree-based wavelet masks when intermediate blue vertex data is unavailable, by adjusting the two-dimensional masks (3) and (5) to operate directly on black and green vertices [S1, unofficial]. It sets itself apart from the standard quadtree approach by eliminating the need to compute or store edge-midpoint values during the transform [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: Scalar values at black vertices (original mesh vertices) and green vertices (new face centers) [S1, unofficial]. Blue vertex values are absent [S1, unofficial].
*   Output: Approximation coefficients (at black vertices) and detail coefficients (at green vertices) [S1, unofficial].

**Data Structures:**
*   Vertices are categorized by color: black (original), green (face centers), and blue (edge midpoints, virtual/absent) [S1, unofficial].
*   Masks are two-dimensional arrays applied to vertex neighborhoods [S1, unofficial]. In $3^2$ subdivision, the mask support is adjusted because the blue positions are skipped [S1, unofficial].

**Steps:**
1.  **w-lift (Encode 1):** Execute the wavelet lifting step using mask (5) [S1, unofficial]. Blue and black vertices are updated similarly, so blue values remain linear interpolations of black neighbors [S1, unofficial].
2.  **s-lift (Encode 2):** Execute the scaling lifting step [S1, unofficial]. This approximation restores the pre-encoding logical structure, yielding `w-liftencode(a, b)` (mask 13) and `s-liftencode2(a, b)` (mask 14) [S1, unofficial].
3.  **Decoding s-liftdecode2(a, b) (mask 15):** Apply the decoding mask first [S1, unofficial]. Blue vertex values have vanished before this step [S1, unofficial]. During the w-lift decoding operation, mask (6) is applied theoretically, setting blue values to linear interpolations of black neighbors multiplied by factor $2a$ [S1, unofficial]. The factor $a$ is renamed to $H$ [S1, unofficial]. The linear `s-liftdecode2(a,b)` mask is derived from mask (3) by this renaming [S1, unofficial].
4.  **Decoding w-liftdecode(a, b) (mask 16):** Apply the final decoding mask [S1, unofficial].

**Formulas:**
*   Linear `s-liftencode1(a,b)` mask coefficients: black vertices $1/4, 1/4$; green vertices $1/2$ [S1, unofficial].
*   2D `w-lift(a,b)` update rule for face vertex $f$: $f \leftarrow b^2 f - 4a^2 V_f + 4a G_f$ [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lifting_scheme_3_2(grid, black_indices, green_indices, a, b, H):
    """Implements the 3^2 subdivision lifting scheme [S1, unofficial]."""
    def apply_mask(indices, mask_weights):
        """Applies a 2D convolution mask to the grid at specified indices."""
        updates = {}
        for y, x in indices:
            val = 0.0
            for dy, dx, w in mask_weights:
                ny, nx = y + dy, x + dx
                if 0 <= ny < grid.shape[0] and 0 <= nx < grid.shape[1]:
                    val += grid[ny, nx] * w
            updates[(y, x)] = val
        for idx, val in updates.items():
            grid[idx] += val

    # Step 1: w-lift encode using mask (5) [S1, unofficial]
    # G: Exact coefficients for mask (5) are not provided in the sources.
    # apply_mask(black_indices + green_indices, mask_5_weights)

    # Step 2: s-lift encode using mask (14) [S1, unofficial]
    # Yields w-liftencode(a, b) (mask 13) and s-liftencode2(a, b) (mask 14) [S1, unofficial].
    # G: Exact coefficients for mask (14) are not provided in the sources.
    # apply_mask(black_indices + green_indices, mask_14_weights)

    # Step 3: s-lift decode using mask (15) [S1, unofficial]
    # Blue vertex values have vanished before this step [S1, unofficial].
    # G: Exact coefficients for mask (15) are not provided in the sources.
    # apply_mask(black_indices + green_indices, mask_15_weights)

    # Step 4: w-lift decode using mask (16) [S1, unofficial]
    # During decoding, mask (6) is applied theoretically; blue values become
    # linear interpolation of black neighbors multiplied by 2a [S1, unofficial].
    # The factor a is renamed to H [S1, unofficial].
    # G: Exact coefficients for mask (16) are not provided in the sources.
    # apply_mask(black_indices + green_indices, mask_16_weights)

    # Known 2D w-lift(a, b) update rule for face vertex f [S2]:
    # f <- b^2 * f - 4 * a^2 * V_f + 4 * a * G_f
    # G: V_f and G_f represent neighboring vertex values in the 2D w-lift stencil.
```

**Parameters:**
*   $a, b$: Parameters/factors within the mask definitions [S1, unofficial]. In decoding, $a$ is renamed to $H$ [S1, unofficial].
*   Typical values: Not given in the sources.

**Edge Cases:**
*   **Blue Vertices:** In $3^2$ subdivision, blue vertices (edge midpoints) are not inserted [S1, unofficial]. The method assumes their values are linear interpolations of black neighbors, which is an approximation [S1, unofficial].
*   **Boundaries:** The sources do not specify boundary handling for $3^2$ subdivision specifically, though 1D lifting operations are used for boundaries in general 2D cases [S2].

## Subtopics

### 2D w-lift
A specific lifting operation defined for 2D B-spline wavelets, applicable to extraordinary vertices and arbitrary polygons [S2]. It updates the face vertex $f$ using the rule: $f \leftarrow b^2 f - 4a^2 V_f + 4a G_f$ [S2]. This operation is part of the decomposition sequence (w-lift followed by s-lift) [S2]. It is well-defined for extraordinary vertices [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Eliminates the need to compute or store blue vertex values, simplifying the data structure for $3^2$ subdivision [S1, unofficial].
*   **Limitations:** The assumption that blue vertices are linear interpolations of black neighbors is an approximation [S1, unofficial].
*   **When to use:** When using $3^2$ subdivision (face-center only insertion) with B-spline wavelets [S1, unofficial].

## Background
The method originates from the adaptation of linear B-spline wavelets for $3^2$ subdivision, where only face-center vertices are inserted [S1, unofficial]. It was developed to handle the absence of blue vertex data in this specific subdivision scheme [S1, unofficial].

## Sources
[S1] Hierarchical Volume Representation with 3^2 Subdivision and Trivariate B-Spline Wavelets, https://digital.library.unt.edu/ark:/67531/metadc1411654/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
[S2] Wavelet Representation of Contour Sets, https://digital.library.unt.edu/ark:/67531/metadc1405239/?q=volume data compression wavelet, fetched 2026-10-28
