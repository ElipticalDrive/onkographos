# Extended Marching Cubes with Error Information

Also called: Extended Marching Cubes Algorithm with Error Information, Marching Cubes with Uncertainty, Uncertainty Representation using Hue

## Overview
This method extends the standard [Marching Cubes](23845-marching-cubes.md) algorithm to visualize data uncertainty by incorporating local error metrics into the generated isosurface mesh [S2]. It solves the problem of distinguishing reliable data regions from noisy or approximated areas in volumetric datasets, such as those derived from multi-resolution transformations [S2]. Unlike standard Marching Cubes, which produces a uniform surface, this method assigns a color to each triangle vertex based on its associated error value, typically mapping the error to the hue component of the vertex color while keeping saturation and brightness constant to preserve shape perception via lighting [S1].

## How it works

### Inputs and Outputs
*   **Input:** A 3D scalar field defined on a regular grid, where each grid vertex $v_i$ has an associated scalar value $val_i$ and an error value $error_i$ [S2]. The error values are typically derived from a multi-resolution analysis (e.g., wavelet transformation) or a statistical model (e.g., Standard Deviation Model) [S2].
*   **Output:** A triangular mesh representing the isosurface at a specified isolevel, where each vertex carries an interpolated error value used for coloring [S2].

### Data Structures
The algorithm processes cubes and generates triangular facets [S2]. The source defines two specific structures:

**CUBE Structure**
Represents a single voxel in the grid.
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```c
typedef struct {
    XYZ p[8];       // Coordinates of the 8 vertices (x, y, z)
    double val[8];  // Scalar attribute values at the 8 vertices
    double errorInfo[8]; // Error values associated with the 8 vertices
} CUBE;
```
*   `p[8]`: Stores the spatial coordinates of the eight sampling vertices of the cube [S2].
*   `val[8]`: Stores the scalar field values at these vertices [S2].
*   `errorInfo[8]`: Stores the pre-computed error information for these vertices [S2].

**TRIANGLE Structure**
Represents a single triangular facet generated within a cube [S2].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```c
typedef struct {
    XYZ p[3];       // Coordinates of the 3 vertices of the triangle
    double errorInfo[3]; // Interpolated error values for each vertex
    XYZ n;          // Normal vector of the triangle
} TRIANGLE;
```
*   `p[3]`: The three vertices of the triangle, located at the intersections of the isosurface with the cube edges [S2].
*   `errorInfo[3]`: The error values interpolated for each of the three vertices [S2].
*   `n`: The geometric normal vector [S2].

### Algorithm Steps

1.  **Initialization:** Define the isolevel $L$ for surface extraction [G]. Initialize the hue range $[H_{min}, H_{max}]$ for error visualization [S1]. The user selects this range to avoid mapping the maximum and minimum error values to the same hue, preventing the full 0–360° range [S1]. Saturation ($S$) and Brightness ($B$) are held constant [S1].
2.  **Cube Traversal:** Iterate through every cube in the regular grid [S2]. For each cube, load the `CUBE` structure containing vertex positions, scalar values, and error values [S2]. Determine the topology of the isosurface intersection with the cube using the standard Marching Cubes logic based on `val[8]` and $L$ [S2]. Identify the edges intersected by the isosurface [S2].
3.  **Vertex Error Interpolation:** For each vertex of the generated triangular facets, calculate the interpolated error value [S2]. A triangle vertex lies on an edge connecting two cube vertices $v_1$ and $v_2$ [G]. Let $valp_1, valp_2$ be the scalar values at $v_1, v_2$, and $e_1, e_2$ be the error values at $v_1, v_2$ [S2]. Compute the interpolation factor $\mu = \frac{L - valp_1}{valp_2 - valp_1}$ and the interpolated error $e = e_1 + \mu \cdot (e_2 - e_1)$ [S2]. Handle edge cases where the denominator is near zero or the vertex is exactly on the isolevel to ensure numerical stability (see Pitfalls) [S2].
4.  **Triangle Construction:** Construct the `TRIANGLE` structure for each facet (up to 5 per cube) [S2]. Assign the interpolated error values to `errorInfo[3]` corresponding to the geometric positions in `p[3]` [S2].
5.  **Color Mapping:** For each triangle vertex with interpolated error $e$, map $e$ to a hue angle $H$ within the user-defined range $[H_{min}, H_{max}]$ using linear scaling [S1]. Convert $(H, S, B)$ to RGB for rendering [G]. The source specifies using Gouraud shading with an external light source, where brightness is reserved for lighting effects, and hue represents uncertainty [S1].
6.  **Output:** Collect all triangles and render the mesh [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extended_marching_cubes_with_error(grid_vals, grid_errs, dims, isolevel, hue_range, sat, bright):
    """
    grid_vals: 3D array of scalar values.
    grid_errs: 3D array of error values.
    dims: (nx, ny, nz) dimensions of the grid.
    isolevel: float, threshold for surface extraction.
    hue_range: tuple (h_min, h_max), user-defined hue interval.
    sat: float, constant saturation.
    bright: float, constant brightness.
    """
    triangles = []
    # [G] Standard MC edge-to-vertex mapping for a cube (indices 0-11)
    EDGE_MAP = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    # [G] Standard MC triangle lookup table mapping vertex mask to intersected edge indices (0-11); see Marching Cubes article.
    MC_TRI_TABLE = {0: [], 1: [0], 2: [1], 3: [0,1], 4: [2], 5: [0,2], 6: [1,2], 7: [0,1,2], ...}
    # Note: Full table omitted per rule; implementation uses standard MC configuration [G].

    for i in range(dims[0] - 1):
        for j in range(dims[1] - 1):
            for k in range(dims[2] - 1):
                verts = [(i,j,k), (i+1,j,k), (i+1,j+1,k), (i,j+1,k), (i,j,k+1), (i+1,j,k+1), (i+1,j+1,k+1), (i,j+1,k+1)]
                vals = [grid_vals[v] for v in verts]
                errs = [grid_errs[v] for v in verts]

                mask = 0
                for idx, val in enumerate(vals):
                    if val >= isolevel:
                        mask |= (1 << idx)
                edges = MC_TRI_TABLE.get(mask, [])
                tri_indices = MC_TRI_TABLE.get(mask, []) # Simplified: edges and tri_indices share lookup in standard impl

                tri_verts = []
                for edge_idx in edges:
                    v1_idx, v2_idx = EDGE_MAP[edge_idx]
                    val1, val2 = vals[v1_idx], vals[v2_idx]
                    err1, err2 = errs[v1_idx], errs[v2_idx]
                    pos, err = interpolate_vertex(isolevel, val1, val2, err1, err2, verts[v1_idx], verts[v2_idx])
                    tri_verts.append((pos, err))

                # Standard MC triangle indices reference edge indices directly
                for tri_edge_indices in MC_TRI_TABLE.get(mask, []):
                    p_coords = []
                    e_values = []
                    for e_idx in tri_edge_indices:
                        p_coords.append(tri_verts[e_idx][0])
                        e_values.append(tri_verts[e_idx][1])
                    n = calculate_normal(p_coords)
                    triangles.append({'p': p_coords, 'errorInfo': e_values, 'n': n})

    for tri in triangles:
        for i in range(3):
            err = tri['errorInfo'][i]
            h = map_error_to_hue(err, hue_range)
            rgb = hsv_to_rgb(h, sat, bright)
            tri['colors'] = tri.get('colors', [])
            tri['colors'].append(rgb)
    return triangles

def interpolate_vertex(isolevel, val1, val2, err1, err2, pos1, pos2):
    if abs(isolevel - val1) < 0.00001: return (pos1, err1)
    if abs(isolevel - val2) < 0.00001: return (pos2, err2)
    if abs(val1 - val2) < 0.00001: return (pos1, err1)
    mu = (isolevel - val1) / (val2 - val1)
    err = err1 + mu * (err2 - err1)
    pos = [pos1[d] + mu * (pos2[d] - pos1[d]) for d in range(3)]
    return (pos, err)

def map_error_to_hue(err, hue_range):
    h_min, h_max = hue_range
    # [G] Global min/max error bounds must be computed from the dataset prior to rendering.
    e_min, e_max = compute_global_error_bounds(grid_errs) 
    normalized_err = max(0.0, min(1.0, (err - e_min) / (e_max - e_min)))
    return h_min + normalized_err * (h_max - h_min)

def compute_global_error_bounds(grid_errs):
    # [G] Standard reduction to find min/max over the grid
    flat = [v for row in grid_errs for col in row for v in col]
    return min(flat), max(flat)

def calculate_normal(p_coords):
    v0, v1, v2 = p_coords
    e1 = [v1[d] - v0[d] for d in range(3)]
    e2 = [v2[d] - v0[d] for d in range(3)]
    n = [e1[1]*e2[2] - e1[2]*e2[1], e1[2]*e2[0] - e1[0]*e2[2], e1[0]*e2[1] - e1[1]*e2[0]]
    mag = (n[0]**2 + n[1]**2 + n[2]**2)**0.5
    return [x/mag for x in n] if mag > 0 else [0, 0, 1]

def hsv_to_rgb(h, s, brightness):
    h = h / 360.0
    c = brightness * s
    x = c * (1 - abs((h * 6) % 2 - 1))
    m = brightness - c
    if h < 1/6: r,g,bv = c, x, 0
    elif h < 2/6: r,g,bv = x, c, 0
    elif h < 3/6: r,g,bv = 0, c, x
    elif h < 4/6: r,g,bv = 0, x, c
    elif h < 5/6: r,g,bv = x, 0, c
    else: r,g,bv = c, 0, x
    return ((r+m)*255, (g+m)*255, (bv+m)*255)
```

### Parameters
*   **Isolevel:** The scalar value threshold for surface extraction.
*   **Hue Range:** A user-defined interval $[H_{min}, H_{max}]$ within $[0, 360)$ [S1]. The full range is avoided to prevent the largest and smallest error values from mapping to the same hue, which would create ambiguity [S1].
*   **Saturation and Brightness:** Constant values selected by the user [S1]. Brightness is kept constant to allow lighting to define shape, and saturation is kept constant to prioritize hue changes for error perception [S1].

### Edge Cases and Pitfalls
*   **Hue Wrapping:** Using the full 0–360° range for hue mapping causes the maximum and minimum error values to have the same color, leading to visual ambiguity [S1].
*   **Numerical Stability:** When calculating the interpolation factor $\mu$, if $val_1 \approx val_2$ (denominator near zero) or if the isolevel is very close to a vertex value, division by zero or instability can occur [S2].
    *   If $|isolevel - valp_1| < 0.00001$, return $e_1$ [S2].
    *   If $|isolevel - valp_2| < 0.00001$, return $e_2$ [S2].
    *   If $|valp_1 - valp_2| < 0.00001$, return $e_1$ [S2].

## Operating characteristics

*   **Time Complexity:** $O(N)$, where $N$ is the number of voxels/cubes in the grid [G]. The algorithm processes each cube independently and performs a constant amount of work per cube (interpolation and triangle generation) [S2].
*   **Memory Complexity:** $O(N)$ for storing the grid data (values and errors) and $O(M)$ for the output mesh, where $M$ is the number of triangles (proportional to the surface area) [S2].
*   **Strengths:**
    *   Provides immediate visual feedback on data reliability [S2].
    *   Integrates seamlessly with standard Marching Cubes implementations [S2].
    *   Hue mapping is perceptually effective for distinguishing uncertainty levels, as humans are more sensitive to hue changes than saturation changes [S1].
*   **Limitations:**
    *   Requires pre-computed error values for each grid vertex [S2].
    *   The choice of hue range and constant saturation/brightness is subjective and requires user interaction for optimal visualization [S1].
    *   Does not inherently improve the geometric accuracy of the surface, only its visual representation of uncertainty [S2].

## Background

*   **Origin:** The method was introduced in the context of visualizing multi-resolution volumetric data, specifically Magnetic Resonance (MR) data [S2]. It extends the standard Marching Cubes algorithm to incorporate error information derived from wavelet transformations or statistical models [S2].
*   **Key Papers:**
    *   [S1] "Uncertainty Visualization Methods in Isosurface Rendering" discusses the general approach of mapping uncertainty to color parameters (hue, saturation, brightness) and justifies the use of hue for isosurface rendering.
    *   [S2] "Visualizing uncertainty in multi-resolution volumetric data using marching cubes" provides the specific implementation details, including the CUBE and TRIANGLE data structures, the interpolation formula, and the handling of numerical edge cases. It applies the method to MR data using Haar wavelet transformations [S2].
*   **Usage:** Primarily used in medical imaging and scientific visualization where data reliability is critical. It allows users to identify regions where the coarse representation (e.g., from multi-resolution compression) deviates significantly from the original data [S1, S2].

## Sources

[S1] Uncertainty Visualization Methods in Isosurface Rendering, https://doi.org/10.2312/egs.20031054, fetched 2026-10-26
[S2] Visualizing uncertainty in multi-resolution volumetric data using marching cubes, https://doi.org/10.1145/2254556.2254649, fetched 2026-11-05
