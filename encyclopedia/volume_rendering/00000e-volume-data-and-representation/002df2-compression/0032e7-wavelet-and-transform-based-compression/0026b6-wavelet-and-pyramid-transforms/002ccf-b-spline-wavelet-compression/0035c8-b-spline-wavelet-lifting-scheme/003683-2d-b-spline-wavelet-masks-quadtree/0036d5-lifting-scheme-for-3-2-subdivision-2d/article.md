# Lifting Scheme for 3^2 Subdivision (2D)
Also called: 2D B-spline wavelets for 3^2 subdivision

## Overview
This method adapts the 2D B-spline wavelet lifting scheme for $3^2$ subdivision, a variant where only new vertices at face centers (green) are inserted, with no vertices at edge midpoints (blue) [S1, unofficial]. It solves the problem of applying standard quadtree-based wavelet masks when the intermediate "blue" vertex data is unavailable, by adjusting the masks to operate directly on the black (old) and green (new) vertices [S1, unofficial]. It sets itself apart from the standard quadtree approach by eliminating the need to compute or store edge-midpoint values during the transform [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: Scalar values at black vertices (original mesh vertices) and green vertices (new face centers) [S1, unofficial]. Blue vertex values are not available [S1, unofficial].
*   Output: Approximation coefficients (at black vertices) and detail coefficients (at green vertices) [S1, unofficial].

**Data Structures:**
*   Vertices are categorized by color: Black (original), Green (face centers), Blue (edge midpoints, virtual/absent) [S1, unofficial].
*   Masks are 2D convolution kernels [S1, unofficial]. In $3^2$ subdivision, the mask support is adjusted because the blue positions are skipped [S1, unofficial].

**Steps:**
1.  **Linear s-lift (Encode 1):** Apply a linear lifting step to update black vertices using green neighbors [S1, unofficial]. The mask coefficients for black vertices are $1/4$ and $1/4$; for green vertices, the coefficient is $1/2$ [S1, unofficial].
2.  **w-lift (Encode 2):** Execute the wavelet lifting step using the adjusted mask (5) [S1, unofficial]. Since blue vertices were not inserted, their values are assumed to be linear interpolations of black neighbors [S1, unofficial]. This approximation allows the use of the same logical structure as the linear case, leading to the masks `w-liftencode(a, b)` (mask 13) and `s-liftencode2(a, b)` (mask 14) [S1, unofficial].
3.  **Decoding:**
    *   First, apply `s-liftdecode2(a, b)` (mask 15) [S1, unofficial]. Before this step, blue vertex values are considered vanished [S1, unofficial]. During this step, mask (6) is applied theoretically, setting blue vertex values to linear interpolations of black neighbors multiplied by factor $2a$ [S1, unofficial]. The factor $a$ is renamed to $H$ [S1, unofficial].
    *   Second, apply `w-liftdecode(a, b)` (mask 16) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_convolution(grid, indices, mask_weights):
    """Applies a 2D convolution mask to the grid at specified indices."""
    new_values = {}
    for y, x in indices:
        val = 0.0
        for dy, dx, w in mask_weights:
            ny, nx = y + dy, x + dx
            if 0 <= ny < grid.shape[0] and 0 <= nx < grid.shape[1]:
                val += grid[ny, nx] * w
        new_values[(y, x)] = val
    return new_values

def lifting_scheme_3_2(grid, black_indices, green_indices, a, b, H):
    """Implements the 3^2 subdivision lifting scheme [S1, unofficial]."""
    # Step 1: Linear s-lift (Encode 1)
    # Updates black vertices using green neighbors [S1, unofficial]
    # Coefficients: Black=1/4, 1/4; Green=1/2 [S1, unofficial]
    mask_s1 = [(0, 0, 0.25), (0, 1, 0.25), (1, 0, 0.5)] # G: Layout inferred from coefficients
    updates = apply_convolution(grid, black_indices, mask_s1)
    for idx, val in updates.items():
        grid[idx] += val

    # Step 2: w-lift (Encode 2)
    # Executes wavelet lifting using adjusted mask (5) [S1, unofficial]
    # Assumes blue vertices are linear interpolations of black neighbors [S1, unofficial]
    # Leads to masks w-liftencode(a, b) (mask 13) and s-liftencode2(a, b) (mask 14) [S1, unofficial]
    # G: Exact coefficients for mask 13 are not provided in the sources
    pass # G: Apply mask 13 convolution to black and green indices

    # Step 3: Decoding
    # First, apply s-liftdecode2(a, b) (mask 15) [S1, unofficial]
    # Before this step, blue vertex values are considered vanished [S1, unofficial]
    # During this step, mask (6) is applied theoretically, setting blue vertex values to linear interpolations of black neighbors multiplied by factor 2a [S1, unofficial]
    # The factor a is renamed to H [S1, unofficial]
    # G: Exact coefficients for mask 15 are not provided in the sources
    pass # G: Apply mask 15 convolution to black and green indices

    # Second, apply w-liftdecode(a, b) (mask 16) [S1, unofficial]
    # G: Exact coefficients for mask 16 are not provided in the sources
    pass # G: Apply mask 16 convolution to black and green indices

    return grid
```

**Parameters:**
*   $a, b$: Mask coefficients [S1, unofficial]. In decoding, $a$ is renamed to $H$ [S1, unofficial].
*   Typical values: Not given in the sources.

**Edge Cases:**
*   **Blue Vertices:** In $3^2$ subdivision, blue vertices (edge midpoints) are not inserted [S1, unofficial]. The method assumes their values are linear interpolations of black neighbors, which is an "approximation" [S1, unofficial].
*   **Boundaries:** The sources do not specify boundary handling for $3^2$ subdivision specifically, though [S2] mentions 1D lifting for boundaries in general 2D cases.

## Subtopics

### 2D w-lift
A specific lifting operation defined for 2D B-spline wavelets, applicable to extraordinary vertices and arbitrary polygons [S2]. It updates the face vertex $f$ using the rule: $f = b^2 f - 4a^2 V_f + 4a G_f$ [S2]. This operation is part of the decomposition sequence (w-lift followed by s-lift) [S2]. It is well-defined for extraordinary vertices [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Eliminates the need to compute or store blue vertex values, simplifying the data structure for $3^2$ subdivision [S1, unofficial].
*   **Limitations:** The assumption that blue vertices are linear interpolations of black neighbors is an approximation [S1, unofficial].
*   **When to use:** When using $3^2$ subdivision (face-center only insertion) with B-spline wavelets [S1, unofficial].
*   **When not to use:** When standard quadtree subdivision (with edge midpoints) is required [S1, unofficial].

## Background
The method originates from the adaptation of linear B-spline wavelets for $3^2$ subdivision, where only face-center vertices are inserted [S1, unofficial]. It was developed to handle the absence of blue vertex data in this specific subdivision scheme [S1, unofficial].

## Sources
[S1] Hierarchical Volume Representation with 3^2 Subdivision and Trivariate B-Spline Wavelets, https://digital.library.unt.edu/ark:/67531/metadc1411654/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
[S2] Wavelet Representation of Contour Sets, https://digital.library.unt.edu/ark:/67531/metadc1405239/?q=volume data compression wavelet, fetched 2026-10-28
