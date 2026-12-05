# Volume Fairing via Signed Distance Functions

Also called: ESDF interpolation, linear combination of SDFs

## Overview
Volume Fairing via Signed Distance Functions is a preprocessing technique that smooths material boundaries in segmented volumetric data, addressing artifacts caused by slice gaps, misalignment, or temporal inconsistencies (e.g., different heart cycles) [S1]. It differs from sibling methods by computing Euclidean Signed Distance Functions (ESDFs) on individual 2D slices rather than a full 3D volume, enabling efficient interpolation and fairing of multiple material boundaries through convex combinations of these 2D fields [S1].

## How it works
**Inputs:** A stack of 2D binary or multi-material segmentation slices $I_i$ [S1].
**Outputs:** A smoothed (fairing) or interpolated stack of slices with continuous material boundaries [S1].

**Data Structures:**
*   **ESDF Map ($s$):** A 2D grid of floating-point values, same dimensions as the input slice [S1].
    *   $s(x, y) < 0$: Interior of material [S1].
    *   $s(x, y) > 0$: Exterior of material [S1].
    *   $s(x, y) = 0$: Boundary [S1].
    *   Values are bounded within $[-d_{max}, d_{max}]$ [S1].

**Parameters:**
*   $\alpha$: Fairing constant, controlling the trade-off between smoothness and accuracy. Typical value: $0.1$. Range: $[0, 1/3]$ [S1].
*   $d_{max}$: Maximum expected distance of features between adjacent slices. Used to bound ESDF values to prevent infinity for materials not present in all slices [S1].

**Algorithm Steps:**

1.  **ESDF Computation (Per Slice, Per Material):** For each slice $i$ and each material $m$:
    a. Initialize boundary pixels (where material $m$ transitions to non-$m$) with distance $0$ [S1].
    b. Propagate the distance front iteratively from the boundary into the interior and exterior regions [S1].
    c. Fill distance values using Euclidean distances: $1, \sqrt{2}, 2, \sqrt{5}, \dots$ [S1].
    d. Flip the sign for pixels inside the feature domain to create a signed map (negative inside, positive outside) [S1].
    e. Clamp values to $[-d_{max}, d_{max}]$ [S1].
    Let $s_{m,i}$ denote the ESDF for material $m$ in slice $i$ [S1].

2.  **Interpolation (Between Two Slices):** To generate an intermediate slice between slice $0$ and slice $1$ with parameter $t \in [0, 1]$:
    a. Compute the linear combination for each material $m$:
        $$s_{m,t}(x, y) = (1 - t) s_{m,0}(x, y) + t s_{m,1}(x, y)$$
    b. Assign the material $m^*$ to pixel $(x, y)$ such that $s_{m^*,t}(x, y)$ is negative and minimal among all materials [S1].
    *Note: If a material is not present in a participating slice, its ESDF contribution is bounded by $d_{max}$ to avoid infinite values [S1].*

3.  **Fairing (Smoothing a Middle Slice):** To smooth slice $i$ using adjacent slices $i-1$ and $i+1$:
    a. For each material $m$, compute the faired ESDF:
        $$s_{m,i} = (1 - 2\alpha) s_{m,i} + \alpha (s_{m,i-1} + s_{m,i+1})$$
    b. Reconstruct the slice by assigning the material with the minimal negative distance at each pixel [S1].
    *Note: This process shifts the material boundary by at most one slice distance $\epsilon_s$ [S1].*

4.  **Topological Handling (Optional):** If topological information indicates connected components composed of multiple materials (e.g., joining vessels):
    a. First pass: Treat the entire connected component as a single "dummy" material to eliminate internal feature lines [S1].
    b. Second pass: Separate the participating materials within the component [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_esdf_2d(slice_data, material_id, d_max):
    """
    Computes the Euclidean Signed Distance Function for a specific material in a 2D slice.
    Returns a 2D list of floats.
    """
    rows, cols = len(slice_data), len(slice_data[0])
    esdf = [[float('inf')] * cols for _ in range(rows)]
    
    # Initialize boundary pixels with 0
    for r in range(rows):
        for c in range(cols):
            if slice_data[r][c] == material_id:
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < rows and 0 <= nc < cols and slice_data[nr][nc] != material_id:
                        esdf[r][c] = 0.0
                        break
                        
    # Iterative propagation to fill distances (1, sqrt(2), 2, sqrt(5), ...) [G]
    changed = True
    while changed:
        changed = False
        for r in range(rows):
            for c in range(cols):
                if esdf[r][c] == 0.0: continue
                min_d = esdf[r][c]
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        d = esdf[nr][nc]
                        if dr != 0 and dc != 0: d += 1.41421356
                        else: d += 1.0
                        if d < min_d: min_d = d
                if min_d < esdf[r][c]:
                    esdf[r][c] = min_d
                    changed = True
                    
    # Sign flip: negative inside, positive outside [G]
    # Flood fill exterior from image borders
    exterior = [[False]*cols for _ in range(rows)]
    q = [(0,0)]
    exterior[0][0] = True
    head = 0
    while head < len(q):
        r, c = q[head]; head += 1
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols and not exterior[nr][nc] and slice_data[nr][nc] != material_id:
                exterior[nr][nc] = True
                q.append((nr, nc))
    for r in range(rows):
        for c in range(cols):
            if not exterior[r][c]:
                esdf[r][c] = -esdf[r][c]
                
    # Clamp to [-d_max, d_max]
    for r in range(rows):
        for c in range(cols):
            esdf[r][c] = max(-d_max, min(d_max, esdf[r][c]))
    return esdf

def interpolate_slices(esdf_0, esdf_1, t):
    """
    Interpolates between two ESDF maps for a single material.
    Returns the interpolated ESDF map.
    """
    rows, cols = len(esdf_0), len(esdf_0[0])
    esdf_t = [[0.0]*cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            esdf_t[r][c] = (1 - t) * esdf_0[r][c] + t * esdf_1[r][c]
    return esdf_t

def fair_slice(esdf_prev, esdf_curr, esdf_next, alpha):
    """
    Fairing a middle slice using adjacent slices.
    """
    rows, cols = len(esdf_curr), len(esdf_curr[0])
    esdf_fair = [[0.0]*cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            esdf_fair[r][c] = (1 - 2 * alpha) * esdf_curr[r][c] + alpha * (esdf_prev[r][c] + esdf_next[r][c])
    return esdf_fair
```

## Operating characteristics
*   **Complexity:** Time complexity is dominated by the 2D ESDF propagation per slice, which is linear in the number of pixels per slice [S1]. Fairing and interpolation are linear in the number of pixels and materials [S1].
*   **Memory:** Requires storing ESDF maps for the current slice and its neighbors (or all slices if batch processing) [S1]. Bounded by $d_{max}$ prevents overflow issues but requires careful initialization for missing materials [S1].
*   **Strengths:** Efficient compared to full 3D SDF computation; handles multiple materials; reduces artifacts from slice misalignment and gaps [S1].
*   **Limitations:** Boundary shifts are limited to one slice distance $\epsilon_s$; topological ambiguities may require manual intervention or a two-pass dummy material strategy [S1].
*   **When to use:** When dealing with segmented volumes where slices are not simultaneous or have misalignment, and smooth transitions between materials are required [S1].

## Background
This method was introduced by Bertram et al. in 2005 as part of a pipeline for non-manifold mesh extraction from time-varying segmented volumes used for modeling a human heart [S1]. It builds on the concept of using SDFs for boundary reconstruction, as previously used by Jones/Chen [JC94] for 3D SDF zero-surface extraction, but adapts it for 2D slices to gain efficiency and handle multiple materials [S1].

## Sources
[S1] Non-manifold Mesh Extraction from Time-varying Segmented Volumes used for Modeling a Human Heart, https://doi.org/10.2312/vissym/eurovis05/199-206, fetched 2026-10-26
