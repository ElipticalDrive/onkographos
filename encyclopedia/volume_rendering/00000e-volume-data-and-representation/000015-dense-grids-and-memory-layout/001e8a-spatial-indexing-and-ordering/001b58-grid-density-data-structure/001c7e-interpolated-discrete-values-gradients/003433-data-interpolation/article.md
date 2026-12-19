# Data Interpolation

Also called: Grid Mapping with Filtering, Irregular to Regular Grid Conversion, Preprocessing Interpolation, Scattered Data to Rectangular Grid Conversion, Resampling to Regular Grid

## Overview
Data Interpolation is a preprocessing technique that maps arbitrarily shaped or scattered 3D data grids into rectangular grids suitable for visualization software [S1, unofficial]. It solves the problem of rendering irregular or non-uniform grid data by converting it into a regular structure, enabling the use of standard volume texture generation and shader programming [S4, unofficial]. This method is distinct from its siblings because it acts as a front-end resampling step rather than a direct rendering primitive; it transforms the data topology before the rendering pipeline begins [S2, unofficial]. Unlike [Nearest Voxel Lookup with Periodic Boundary](1573-nearest-voxel-lookup-with-periodic-boundary.md) which queries existing regular grids, or [Backprojection via Shepard's Interpolation](5864-backprojection-via-shepard-s-interpolation.md) which may be used within iterative reconstruction, Data Interpolation explicitly constructs a new regular grid from scattered inputs using configurable filtering [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Scattered 3D data points $(x_i, y_i, z_i)$ with associated scalar values $v_i$ [S1, unofficial].
*   **Output:** A regular 3D rectangular grid containing interpolated values $V_{ijk}$ at each voxel [S1, unofficial].

**Data Structures:**
The implementation requires a parameter file (e.g., `map.ini.c`) to configure the mapping [S1, unofficial]. The structure is:
*   Each line contains a numbered parameter, followed by whitespace, then the value [S1, unofficial].
*   Comments start with an asterisk (`*`) as the first non-whitespace character [S1, unofficial].
*   Everything after a parameter value on the same line is ignored [S1, unofficial].
*   Paths for grid index files, grid data files, and output disk files are supported [S1, unofficial].

**Numbered Steps:**

1.  **Grid Construction:** Define the target rectangular grid [S1, unofficial]. The user selects one of two methods [S1, unofficial]:
    *   **Constant Interval:** Space planes at constant intervals along each axis direction between the grid extremes [S1, unofficial].
    *   **Concentration-Based:** Place planes where data points are concentrated to preserve detail in high-density regions [S1, unofficial].
    *   Users may specify bounding $i, j, k$ values to carve out sections for zooming, which are treated as complete data grids for the mapping process [S1, unofficial].

2.  **Coordinate Normalization (Optional):** If the input data uses a non-Cartesian system (e.g., spherical), convert coordinates to Cartesian $(X, Y, Z)$ [S5, unofficial]. For spherical data, $X$ and $Y$ are generated using $\phi$ and $\theta$ as the basis, and $Z$ (radius) is generated using the strength of the return signal [S5, unofficial]. Translate all coordinates to the positive axis if required by the target system [S5, unofficial].

3.  **Interpolation and Filtering:** For each voxel $(i, j, k)$ in the target grid, compute the value $V_{ijk}$ by aggregating nearby input points $(x_m, y_m, z_m)$ with values $v_m$ using a selected filter function $W$ [S1, unofficial]. The general form is:
    $$ V_{ijk} = \frac{\sum_{m \in \mathcal{N}} v_m \cdot W(\mathbf{p}_m, \mathbf{p}_{ijk})}{\sum_{m \in \mathcal{N}} W(\mathbf{p}_m, \mathbf{p}_{ijk})} $$
    where $\mathbf{p}_m = (x_m, y_m, z_m)$, $\mathbf{p}_{ijk}$ is the voxel center, and $\mathcal{N}$ is the set of input points within the search radius [S1, unofficial].

    **Filter Types:**
    *   **Density Weighting:** Based on distance [S1, unofficial]. The search radius $R$ is controlled by a user-specified multiplier [S1, unofficial].
    *   **Gaussian:** Uses a Gaussian kernel [S1, unofficial]. The radius is defined by a user-specified number of standard deviations $\sigma$ [S1, unofficial].
    *   **Z-buffer Type:** Selects the value from the point with the smallest depth or highest priority along the viewing axis [S1, unofficial].

4.  **Post-Processing (Variant Specific):** For specific datasets (e.g., Radar Cross Section), apply high-pass and low-pass filters to the raw data before or after grid mapping to manage noise and scale [S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def data_interpolation(scattered_points, target_grid_params, filter_type, filter_params):
    """
    scattered_points: List of tuples (x, y, z, value)
    target_grid_params: Dict with keys 'nx', 'ny', 'nz', 'min_x', 'max_x', 'min_y', 'max_y', 'min_z', 'max_z'
    filter_type: String ('density', 'gaussian', 'zbuffer')
    filter_params: Dict with keys 'radius_multiplier' (for density), 'std_devs' (for gaussian)
    """
    nx, ny, nz = target_grid_params['nx'], target_grid_params['ny'], target_grid_params['nz']
    min_x, max_x = target_grid_params['min_x'], target_grid_params['max_x']
    min_y, max_y = target_grid_params['min_y'], target_grid_params['max_y']
    min_z, max_z = target_grid_params['min_z'], target_grid_params['max_z']
    
    dx = (max_x - min_x) / nx
    dy = (max_y - min_y) / ny
    dz = (max_z - min_z) / nz
    
    grid = [[[0.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
    
    if filter_type == 'density':
        search_radius = filter_params.get('radius_multiplier', 1.0)
    elif filter_type == 'gaussian':
        sigma = filter_params.get('std_devs', 2.0)
        search_radius = sigma * max(dx, dy, dz)
    else:
        search_radius = float('inf')

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                cx = min_x + (i + 0.5) * dx
                cy = min_y + (j + 0.5) * dy
                cz = min_z + (k + 0.5) * dz
                
                numerator = 0.0
                denominator = 0.0
                best_z = float('inf')
                best_val = 0.0
                
                for (x, y, z, val) in scattered_points:
                    dist_sq = (x - cx)**2 + (y - cy)**2 + (z - cz)**2
                    
                    if filter_type != 'zbuffer' and dist_sq > search_radius**2:
                        continue
                    
                    if filter_type == 'density':
                        dist = math.sqrt(dist_sq)
                        weight = 1e9 if dist < 1e-9 else 1.0 / dist
                    elif filter_type == 'gaussian':
                        dist = math.sqrt(dist_sq)
                        sigma_eff = search_radius / 3.0
                        weight = math.exp(-0.5 * (dist / sigma_eff)**2)
                    elif filter_type == 'zbuffer':
                        weight = 1.0
                        if z < best_z:
                            best_z = z
                            best_val = val
                    
                    numerator += val * weight
                    denominator += weight
                
                if filter_type == 'zbuffer':
                    grid[i][j][k] = best_val
                else:
                    grid[i][j][k] = numerator / denominator if denominator > 1e-9 else 0.0
                    
    return grid
```

**Parameters:**
*   **Search Filter Radius Multiplier:** User-specified factor controlling the search radius for the density weighting filter [S1, unofficial].
*   **Gaussian Filter Standard Deviations:** User-specified number of standard deviations defining the filter radius for the Gaussian filter [S1, unofficial].
*   **Grid Resolution:** Determined by the user or defaults (e.g., 100 planes per axis in MAP) [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **High Sampling Rates:** Achieving accuracy often requires high sampling rates, resulting in regular grids that are too large for storage and rendering [S2, unofficial][S3, book].
*   **Resampling Time:** The conversion process can be computationally expensive [S2, unofficial].
*   **Boundary Conditions:** Points outside the convex hull of the scattered data may result in undefined values if not handled by the filter's fallback logic [G].

## Subtopics

### MAP Preprocessor
A front-end processor for VIPER designed to compute regularly spaced values for irregularly spaced CFD data [S5, unofficial]. It reads input coordinates into separate lists, searches for min/max values, normalizes using user-specified planes (defaulting to 100 planes per axis), interpolates grid coordinates, and filters data [S5, unofficial]. For RCS data, it accepts X, Y, Z, Value format, converts spherical to Cartesian, translates to positive axes, applies high/low pass filters, and stores coordinates and values in separate binary files [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Performance degrades significantly as grid resolution increases due to the "high sampling rate" requirement for accuracy [S2, unofficial][S3, book].
*   **Strengths:** Simple to implement; compatible with standard volume rendering pipelines that require regular grids [S4, unofficial].
*   **Limitations:** Inefficient for large datasets; requires high sampling rates for accuracy, resulting in volumes too large for storage/rendering [S2, unofficial][S3, book].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
Data Interpolation as a preprocessing step for volume visualization was developed in the context of mapping scattered data onto rectangular grids for visualization software [S1, unofficial]. The MAP (Mapping) preprocessor was developed by Lentz [Len 89] as a front-end for the VIPER visualization system to handle irregularly spaced CFD data [S5, unofficial]. It was later adapted for Radar Cross Section (RCS) data visualization [S5, unofficial]. The method is cited in overviews of volume rendering as the simplest, though most inefficient, approach to handling irregular grids [S2, unofficial][S3, book].

## Sources
[S1] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
[S2] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S4] The Implementation of a WebGPU-Based Volume Rendering Framework ... - MDPI, https://www.mdpi.com/2076-3417/15/5/2782, fetched 2026-10-29 (unofficial)
[S5] DTIC ADA258905: Methods for Viewing Radar Cross Section Data in Three Dimensions, https://archive.org/details/DTIC_ADA258905, fetched 2026-10-26 (unofficial)
