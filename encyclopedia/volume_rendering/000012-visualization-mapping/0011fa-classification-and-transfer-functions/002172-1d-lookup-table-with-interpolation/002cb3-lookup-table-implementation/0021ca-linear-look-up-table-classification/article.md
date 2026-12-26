# Linear Look-up Table Classification

Also called: Histogram-based classification, Nearest neighbor classification, VolPack Lookup Table Classification, vpRamp, vpSetClassifierTable

## Overview
Linear look-up table (LUT) classification maps a single scalar input (voxel intensity) to material percentage values using a pre-calculated table indexed by the input value [S1, unofficial]. It solves the problem of assigning material proportions to volume data by converting raw density values into classification weights [S1, unofficial]. Unlike on-the-fly computation, this method relies on a pre-calculated array [S1, unofficial]. It is distinct from multi-variable methods by restricting decision-making to a single dimension [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset where each voxel has a scalar intensity value $x$.
*   **Output:** Material percentage values (typically opacity $\alpha$) for each voxel [S1, unofficial].

**Data Structures:**
The LUT is a 1D array of floating-point values in the range $[0.0, 1.0]$ [S2]. In the VolPack implementation, the table is an array of `float` values where each entry corresponds to an index derived directly from the voxel field value [S2]. The table size is specified in bytes [S2].

**Algorithm Steps:**
1. **Histogram Analysis:** Analyze the image histogram to identify peaks, which serve as the centers of the density regions for the materials [S1, unofficial].
2. **Table Initialization:** Create a piecewise linear ramp to define the table values [S2]. Define control points $(x_i, y_i)$ where $x_i$ are the table indices (input values) and $y_i$ are the desired output values [S2]. Fill the table by linearly interpolating between these points [S2].
3. **Indexing:** For each voxel with intensity $x$, determine the table index by using the voxel field value directly [S2].
4. **Classification:** Retrieve the value from the LUT at the computed index [S2]. If multiple fields are used, multiply the table values to obtain the final opacity [S2]. Discard voxels below a minimum opacity threshold [S2].

**Formulas:**
Piecewise linear interpolation between breakpoints is computed as:
$$ y = y_0 + \frac{x - x_0}{x_1 - x_0}(y_1 - y_0) $$
where $x_0, x_1$ are adjacent breakpoints in `ramp_x`, $y_0, y_1$ are corresponding values in `ramp_y`, and $x$ is the current table index [S2].

**Parameters:**
*   `ramp_x`: Array of input values (indices) defining the breakpoints.
*   `ramp_y`: Array of output values (opacity/color) corresponding to `ramp_x`.
*   `stride`: Byte offset between array elements (typically `sizeof(float)` in VolPack) [S2].
*   `min_opacity`: Minimum opacity threshold to discard transparent voxels (e.g., `VP_MIN_VOXEL_OPACITY` in VolPack) [S2].

**Edge Cases and Pitfalls:**
*   **Non-adjacent Densities:** The method fails if materials do not follow linear ordering in density [S1, unofficial]. For example, at an air-bone interface, soft tissue may appear between air and bone in the histogram, violating the adjacency criteria [S1, unofficial]. This results in thin layers of mistaken tissue appearing at interfaces [S1, unofficial].
*   **Multi-material Voxels:** If a voxel contains more than two materials, the binary assumption breaks down [S1, unofficial].
*   **Memory Management:** In VolPack, the lookup table memory is never deallocated, even if the rendering context is destroyed [S2].
*   **Boundary Access:** Values outside the table bounds are clamped to $[0, N-1]$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vp_ramp(table: list, num_points: int, ramp_x: list, ramp_y: list) -> None:
    """Initializes a lookup table using piecewise linear interpolation [S2]."""
    n = len(table)
    for i in range(n):
        j = 0
        while j < num_points - 2 and ramp_x[j + 1] <= i:
            j += 1
        if i >= ramp_x[-1]:
            j = num_points - 2
        x0, x1 = ramp_x[j], ramp_x[j + 1]
        y0, y1 = ramp_y[j], ramp_y[j + 1]
        if x1 == x0:
            table[i] = y0
        else:
            table[i] = y0 + (i - x0) * (y1 - y0) / (x1 - x0)

def classify_voxel(volume_data: list, lut: list, min_opacity: float = 0.0) -> list:
    """Classifies voxels using the LUT and applies a minimum opacity threshold [S2]."""
    classified = []
    lut_size = len(lut)
    for x in volume_data:
        idx = int(x)
        if idx < 0:
            idx = 0
        elif idx >= lut_size:
            idx = lut_size - 1
        opacity = lut[idx]
        if opacity >= min_opacity:
            classified.append(opacity)
        else:
            classified.append(0.0)
    return classified
```

## Subtopics

### Multi-variable Scatter-plot Classification
Uses multiple image parameters (e.g., T1 and T2 weighted MRI densities) as decision variables, locating clusters in a 2D space [S1, unofficial]. It employs a scatter-plot (histogram of two inputs) to locate region centers and applies nearest-neighbor classification where the distance is the chord length between the region center and the 2D voxel point [S1, unofficial]. This addresses the limitations of single-variable classification by improving decision function strength [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** $O(1)$ per voxel for classification after table initialization, as it involves a single array lookup [S1, unofficial].
*   **Memory:** Proportional to the table size in bytes [S2].

**Strengths and Limitations:**
*   **Strengths:** Simple to implement, appropriate for neurological CT data where materials have distinct density peaks [S1, unofficial].
*   **Limitations:** Cannot handle complex material mixtures or non-adjacent density distributions without manual intervention [S1, unofficial]. Requires prior knowledge of material densities [S1, unofficial].

**When to Use:**
*   Suitable for neurological CT data where materials have distinct and adjacent density values [S1, unofficial].
*   Not suitable for general soft-tissue visualization without manual carving [S1, unofficial].

## Background
Applied to volumetric rendering of medical data, including stereotactic neurosurgery planning [S1, unofficial]. Leverages histogram-based peak detection for material separation [S1, unofficial]. It is implemented in libraries such as VolPack, which provides utilities like `vpRamp` and `vpSetClassifierTable` for this purpose [S2].

## Sources
[S1] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S2] VolPack User's Guide, http://www-graphics.stanford.edu/software/volpack/vp_userguide.html, fetched 2026-10-28
