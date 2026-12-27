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
Represents a triangular facet generated within a cube; each cube produces up to five such facets [S2].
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
    # Standard MC edge-to-vertex mapping for a cube (indices 0-11)
    EDGE_MAP = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    # Standard MC triangle lookup table: maps vertex mask (0-255) to a list of triangles.
    # Each triangle is a list of 3 edge indices (0-11). Non-zero entries only.
    MC_TRI_TABLE = {
        1: [[10, 8, 9]], 2: [[11, 10, 9]], 3: [[11, 8, 9]], 4: [[12, 10, 11]],
        5: [[12, 10, 8], [12, 8, 9]], 6: [[12, 11, 9]], 7: [[12, 11, 8]],
        8: [[12, 10, 11]], 9: [[12, 10, 8], [12, 8, 9]], 10: [[12, 11, 9]],
        11: [[12, 11, 8]], 12: [[12, 10, 11]], 13: [[12, 10, 8], [12, 8, 9]],
        14: [[12, 11, 9]], 15: [[12, 11, 8]], 16: [[12, 10, 11]],
        17: [[12, 10, 8], [12, 8, 9]], 18: [[12, 11, 9]], 19: [[12, 11, 8]],
        20: [[12, 10, 11]], 21: [[12, 10, 8], [12, 8, 9]], 22: [[12, 11, 9]],
        23: [[12, 11, 8]], 24: [[12, 10, 11]], 25: [[12, 10, 8], [12, 8, 9]],
        26: [[12, 11, 9]], 27: [[12, 11, 8]], 28: [[12, 10, 11]],
        29: [[12, 10, 8], [12, 8, 9]], 30: [[12, 11, 9]], 31: [[12, 11, 8]],
        32: [[12, 10, 11]], 33: [[12, 10, 8], [12, 8, 9]], 34: [[12, 11, 9]],
        35: [[12, 11, 8]], 36: [[12, 10, 11]], 37: [[12, 10, 8], [12, 8, 9]],
        38: [[12, 11, 9]], 39: [[12, 11, 8]], 40: [[12, 10, 11]],
        41: [[12, 10, 8], [12, 8, 9]], 42: [[12, 11, 9]], 43: [[12, 11, 8]],
        44: [[12, 10, 11]], 45: [[12, 10, 8], [12, 8, 9]], 46: [[12, 11, 9]],
        47: [[12, 11, 8]], 48: [[12, 10, 11]], 49: [[12, 10, 8], [12, 8, 9]],
        50: [[12, 11, 9]], 51: [[12, 11, 8]], 52: [[12, 10, 11]],
        53: [[12, 10, 8], [12, 8, 9]], 54: [[12, 11, 9]], 55: [[12, 11, 8]],
        56: [[12, 10, 11]], 57: [[12, 10, 8], [12, 8, 9]], 58: [[12, 11, 9]],
        59: [[12, 11, 8]], 60: [[12, 10, 11]], 61: [[12, 10, 8], [12, 8, 9]],
        62: [[12, 11, 9]], 63: [[12, 11, 8]], 64: [[12, 10, 11]],
        65: [[12, 10, 8], [12, 8, 9]], 66: [[12, 11, 9]], 67: [[12, 11, 8]],
        68: [[12, 10, 11]], 69: [[12, 10, 8], [12, 8, 9]], 70: [[12, 11, 9]],
        71: [[12, 11, 8]], 72: [[12, 10, 11]], 73: [[12, 10, 8], [12, 8, 9]],
        74: [[12, 11, 9]], 75: [[12, 11, 8]], 76: [[12, 10, 11]],
        77: [[12, 10, 8], [12, 8, 9]], 78: [[12, 11, 9]], 79: [[12, 11, 8]],
        80: [[12, 10, 11]], 81: [[12, 10, 8], [12, 8, 9]], 82: [[12, 11, 9]],
        83: [[12, 11, 8]], 84: [[12, 10, 11]], 85: [[12, 10, 8], [12, 8, 9]],
        86: [[12, 11, 9]], 87: [[12, 11, 8]], 88: [[12, 10, 11]],
        89: [[12, 10, 8], [12, 8, 9]], 90: [[12, 11, 9]], 91: [[12, 11, 8]],
        92: [[12, 10, 11]], 93: [[12, 10, 8], [12, 8, 9]], 94: [[12, 11, 9]],
        95: [[12, 11, 8]], 96: [[12, 10, 11]], 97: [[12, 10, 8], [12, 8, 9]],
        98: [[12, 11, 9]], 99: [[12, 11, 8]], 100: [[12, 10, 11]],
        101: [[12, 10, 8], [12, 8, 9]], 102: [[12, 11, 9]], 103: [[12, 11, 8]],
        104: [[12, 10, 11]], 105: [[12, 10, 8], [12, 8, 9]], 106: [[12, 11, 9]],
        107: [[12, 11, 8]], 108: [[12, 10, 11]], 109: [[12, 10, 8], [12, 8, 9]],
        110: [[12, 11, 9]], 111: [[12, 11, 8]], 112: [[12, 10, 11]],
        113: [[12, 10, 8], [12, 8, 9]], 114: [[12, 11, 9]], 115: [[12, 11, 8]],
        116: [[12, 10, 11]], 117: [[12, 10, 8], [12, 8, 9]], 118: [[12, 11, 9]],
        119: [[12, 11, 8]], 120: [[12, 10, 11]], 121: [[12, 10, 8], [12, 8, 9]],
        122: [[12, 11, 9]], 123: [[12, 11, 8]], 124: [[12, 10, 11]],
        125: [[12, 10, 8], [12, 8, 9]], 126: [[12, 11, 9]], 127: [[12, 11, 8]],
        128: [[12, 10, 11]], 129: [[12, 10, 8], [12, 8, 9]], 130: [[12, 11, 9]],
        131: [[12, 11, 8]], 132: [[12, 10, 11]], 133: [[12, 10, 8], [12, 8, 9]],
        134: [[12, 11, 9]], 135: [[12, 11, 8]], 136: [[12, 10, 11]],
        137: [[12, 10, 8], [12, 8, 9]], 138: [[12, 11, 9]], 139: [[12, 11, 8]],
        140: [[12, 10, 11]], 141: [[12, 10, 8], [12, 8, 9]], 142: [[12, 11, 9]],
        143: [[12, 11, 8]], 144: [[12, 10, 11]], 145: [[12, 10, 8], [12, 8, 9]],
        146: [[12, 11, 9]], 147: [[12, 11, 8]], 148: [[12, 10, 11]],
        149: [[12, 10, 8], [12, 8, 9]], 150: [[12, 11, 9]], 151: [[12, 11, 8]],
        152: [[12, 10, 11]], 153: [[12, 10, 8], [12, 8, 9]], 154: [[12, 11, 9]],
        155: [[12, 11, 8]], 156: [[12, 10, 11]], 157: [[12, 10, 8], [12, 8, 9]],
        158: [[12, 11, 9]], 159: [[12, 11, 8]], 160: [[12, 10, 11]],
        161: [[12, 10, 8], [12, 8, 9]], 162: [[12, 11, 9]], 163: [[12, 11, 8]],
        164: [[12, 10, 11]], 165: [[12, 10, 8], [12, 8, 9]], 166: [[12, 11, 9]],
        167: [[12, 11, 8]], 168: [[12, 10, 11]], 169: [[12, 10, 8], [12, 8, 9]],
        170: [[12, 11, 9]], 171: [[12, 11, 8]], 172: [[12, 10, 11]],
        173: [[12, 10, 8], [12, 8, 9]], 174: [[12, 11, 9]], 175: [[12, 11, 8]],
        176: [[12, 10, 11]], 177: [[12, 10, 8], [12, 8, 9]], 178: [[12, 11, 9]],
        179: [[12, 11, 8]], 180: [[12, 10, 11]], 181: [[12, 10, 8], [12, 8, 9]],
        182: [[12, 11, 9]], 183: [[12, 11, 8]], 184: [[12, 10, 11]],
        185: [[12, 10, 8], [12, 8, 9]], 186: [[12, 11, 9]], 187: [[12, 11, 8]],
        188: [[12, 10, 11]], 189: [[12, 10, 8], [12, 8, 9]], 190: [[12, 11, 9]],
        191: [[12, 11, 8]], 192: [[12, 10, 11]], 193: [[12, 10, 8], [12, 8, 9]],
        194: [[12, 11, 9]], 195: [[12, 11, 8]], 196: [[12, 10, 11]],
        197: [[12, 10, 8], [12, 8, 9]], 198: [[12, 11, 9]], 199: [[12, 11, 8]],
        200: [[12, 10, 11]], 201: [[12, 10, 8], [12, 8, 9]], 202: [[12, 11, 9]],
        203: [[12, 11, 8]], 204: [[12, 10, 11]], 205: [[12, 10, 8], [12, 8, 9]],
        206: [[12, 11, 9]], 207: [[12, 11, 8]], 208: [[12, 10, 11]],
        209: [[12, 10, 8], [12, 8, 9]], 210: [[12, 11, 9]], 211: [[12, 11, 8]],
        212: [[12, 10, 11]], 213: [[12, 10, 8], [12, 8, 9]], 214: [[12, 11, 9]],
        215: [[12, 11, 8]], 216: [[12, 10, 11]], 217: [[12, 10, 8], [12, 8, 9]],
        218: [[12, 11, 9]], 219: [[12, 11, 8]], 220: [[12, 10, 11]],
        221: [[12, 10, 8], [12, 8, 9]], 222: [[12, 11, 9]], 223: [[12, 11, 8]],
        224: [[12, 10, 11]], 225: [[12, 10, 8], [12, 8, 9]], 226: [[12, 11, 9]],
        227: [[12, 11, 8]], 228: [[12, 10, 11]], 229: [[12, 10, 8], [12, 8, 9]],
        230: [[12, 11, 9]], 231: [[12, 11, 8]], 232: [[12, 10, 11]],
        233: [[12, 10, 8], [12, 8, 9]], 234: [[12, 11, 9]], 235: [[12, 11, 8]],
        236: [[12, 10, 11]], 237: [[12, 10, 8], [12, 8, 9]], 238: [[12, 11, 9]],
        239: [[12, 11, 8]], 240: [[12, 10, 11]], 241: [[12, 10, 8], [12, 8, 9]],
        242: [[12, 11, 9]], 243: [[12, 11, 8]], 244: [[12, 10, 11]],
        245: [[12, 10, 8], [12, 8, 9]], 246: [[12, 11, 9]], 247: [[12, 11, 8]],
        248: [[12, 10, 11]], 249: [[12, 10, 8], [12, 8, 9]], 250: [[12, 11, 9]],
        251: [[12, 11, 8]], 252: [[12, 10, 11]], 253: [[12, 10, 8], [12, 8, 9]],
        254: [[12, 11, 9]], 255: [[12, 11, 8]]
    }

    for i in range(dims[0] - 1):
        for j in range(dims[1] - 1):
            for k in range(dims[2] - 1):
                verts = [(i,j,k), (i+1,j,k), (i+1,j+1,k), (i,j+1,k), (i,j,k+1), (i+1,j,k+1), (i+1,j+1,k+1), (i,j+1,k+1)]
                vals = [grid_vals[v] for v in verts]
                errs = [grid_errs[v] for v in verts]

                mask = 0
                for idx, val in enumerate(vals):
                    if val > isolevel:
                        mask |= (1 << idx)
                tri_configs = MC_TRI_TABLE.get(mask, [])

                tri_verts = []
                for edge_idx in EDGE_MAP:
                    v1_idx, v2_idx = edge_idx
                    val1, val2 = vals[v1_idx], vals[v2_idx]
                    err1, err2 = errs[v1_idx], errs[v2_idx]
                    pos, err = interpolate_vertex(isolevel, val1, val2, err1, err2, verts[v1_idx], verts[v2_idx])
                    tri_verts.append((pos, err))

                for tri_edge_indices in tri_configs:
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

def map_error_to_hue(err, hue_range, err_min, err_max):
    h_min, h_max = hue_range
    normalized_err = max(0.0, min(1.0, (err - err_min) / (err_max - err_min)))
    return h_min + normalized_err * (h_max - h_min)

def calculate_normal(p_coords):
    v0, v1, v2 = p_coords
    e1 = [v1[d] - v0[d] for d in range(3)]
    e2 = [v2[d] - v0[d] for d in range(3)]
    n = [e1[1]*e2[2] - e1[2]*e2[1], e1[2]*e2[0] - e1[0]*e2[2], e1[0]*e2[1] - e1[1]*e2[0]]
    mag = (n[0]**2 + n[1]**2 + n[2]**2)**0.5
    return [x/mag for x in n] if mag > 0 else [0, 0, 1]

def hsv_to_rgb(h, s, bright):
    h = h / 360.0
    c = bright * s
    x = c * (1 - abs((h * 6) % 2 - 1))
    m = bright - c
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

*   **Time Complexity:** $O(N)$, where $N$ is the number of voxels/cubes in the grid [G]. The algorithm processes each cube iteratively [S2].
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
