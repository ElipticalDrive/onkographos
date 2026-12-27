# Interpolated Discrete Values & Gradients

Also called: Cubic Spline Interpolation, CubicSpline, Discrete Field Interpolation, Interpolated Grid Fields

## Overview
Interpolated Discrete Values & Gradients computes a continuous scalar field and its spatial gradient at arbitrary 3D query points by performing tri-cubic interpolation over a discrete grid of voxel values [S1, unofficial][S2]. It solves the problem of sampling continuous fields from discrete, vertex-sampled data for isosurfacing and volume rendering [S2]. Unlike [Nearest Voxel Lookup with Periodic Boundary](1573-nearest-voxel-lookup-with-periodic-boundary.md), which produces a piecewise-constant field, this method blends 64 neighboring voxels to ensure $C^0$ continuity in value and $C^0$ continuity in gradient (smooth derivatives) [S1, unofficial][S2]. It differs from [Gradient Computation via Finite Differences](1077-gradient-computation-via-finite-differences.md) by deriving gradients analytically from the interpolation basis functions rather than approximating them via finite differences of the scalar values [S2].

## How it works
**Inputs:**
- A query point $\mathbf{p} = (x, y, z)$ in continuous space [S1, unofficial].
- A structured 3D grid defining the spatial domain, with dimensions $N_x \times N_y \times N_z$ and uniform voxel dimensions $\Delta x, \Delta y, \Delta z$ [S2].
- A discrete scalar field $V$ stored at grid vertices, where $V_{i,j,k}$ is the value at integer indices $(i,j,k)$ [S2].
- Optional: Pre-computed gradients at vertices, or a method to compute them [S2].

**Outputs:**
- A scalar value $f(\mathbf{p})$ [S1, unofficial].
- A gradient vector $\nabla f(\mathbf{p}) = (\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z})$ [S2].

**Data Structures:**
- **Grid:** Defined by a bounding box (min corner $\mathbf{b}_{min}$, max corner $\mathbf{b}_{max}$) and spacing (voxel dimensions $\mathbf{d} = (\Delta x, \Delta y, \Delta z)$) [S2].
- **Values Field:** A container holding the discrete scalar data [S2].
- **Gradients Field:** A container holding the interpolated gradient data [S2].

**Algorithm Steps:**

1.  **Voxel Indexing:** Determine the integer coordinates of the voxel containing the query point $\mathbf{p}$ [S1, unofficial].
    $$ v_i[axis] = \lfloor \frac{p_{axis} - b_{min, axis}}{\Delta_{axis}} \rfloor $$
    where $axis \in \{x, y, z\}$ [S1, unofficial].

2.  **Local Offset Calculation:** Compute the fractional offset $\mathbf{t} = (t_x, t_y, t_z)$ of the point within the voxel, normalized to $[0, 1]$ [S1, unofficial].
    $$ \mathbf{v}_{min} = \mathbf{b}_{min} + \mathbf{v}_i \cdot \mathbf{d} $$
    $$ t_{axis} = \frac{p_{axis} - v_{min, axis}}{\Delta_{axis}} $$
    [S1, unofficial].

3.  **1D Cubic Spline Basis:** Define the cubic Hermite spline basis functions for an interval $[x_k, x_{k+1}]$ with length $\delta = x_{k+1} - x_k$, given values $p_k, p_{k+1}$ and derivatives $m_k, m_{k+1}$ at the endpoints [S1, unofficial]. The normalized parameter is $t = \max(x - x_k, 0) / \delta$ [S1, unofficial].
    Compute powers:
    $$ t_2 = t^2, \quad t_3 = t^3 $$
    Compute basis functions:
    $$ h_{00} = 2t^3 - 3t^2 + 1 $$
    $$ h_{10} = t^3 - 2t^2 + t $$
    $$ h_{01} = -2t^3 + 3t^2 $$
    $$ h_{11} = t^3 - t^2 $$
    The interpolated value is:
    $$ \text{result} = h_{00} p_k + h_{10} \delta m_k + h_{01} p_{k+1} + h_{11} \delta m_{k+1} $$
    [S1, unofficial].

4.  **Tri-Cubic Interpolation (Scalar Value):** Perform 1D cubic interpolation along each axis sequentially using a 4x4x4 neighborhood of voxels [S1, unofficial].
    -   **Z-interpolation:** For each $j \in [-1, 2]$ and $i \in [-1, 2]$, interpolate along the Z-axis using 4 voxels: $V_{v_i[0]+i, v_i[1]+j, v_i[2]-1}$ to $V_{v_i[0]+i, v_i[1]+j, v_i[2]+2}$ [S1, unofficial].
        $$ z\_interp[j+1][i+1] = \text{CINT\_CR}(t_z, V_{v_i[0]+i, v_i[1]+j, v_i[2]-1}, V_{v_i[0]+i, v_i[1]+j, v_i[2]}, V_{v_i[0]+i, v_i[1]+j, v_i[2]+1}, V_{v_i[0]+i, v_i[1]+j, v_i[2]+2}) $$
        [S1, unofficial].
    -   **Y-interpolation:** For each $i \in [0, 3]$, interpolate the Z-interpolated values along the Y-axis [S1, unofficial].
        $$ y\_interp[i] = \text{CINT\_CR}(t_y, z\_interp[0][i], z\_interp[1][i], z\_interp[2][i], z\_interp[3][i]) $$
        [S1, unofficial].
    -   **X-interpolation:** Interpolate the Y-interpolated values along the X-axis to get the final scalar value [S1, unofficial].
        $$ f(\mathbf{p}) = \text{CINT\_CR}(t_x, y\_interp[0], y\_interp[1], y\_interp[2], y\_interp[3]) $$
        [S1, unofficial].

5.  **Gradient Computation:**
    -   **Analytical:** If vertex gradients are known, the gradient $\nabla f(\mathbf{p})$ is computed by applying the same tri-cubic interpolation logic to the gradient components $(\frac{\partial V}{\partial x}, \frac{\partial V}{\partial y}, \frac{\partial V}{\partial z})$ at the 64 neighboring vertices [S2].
    -   **Discrete Approximation:** If vertex gradients are not available, they can be computed using finite differences on the discrete values field before interpolation [S2]. In CGAL, this is done via `gradients.compute_discrete_gradients(values)` [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cubic_hermite(t, p0, p1, m0, m1, delta):
    """Cubic Hermite interpolation for value and derivative w.r.t t."""
    t2 = t * t
    t3 = t2 * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    val = h00 * p0 + h10 * delta * m0 + h01 * p1 + h11 * delta * m1
    dh00 = 6 * t2 - 6 * t
    dh10 = 3 * t2 - 4 * t + 1
    dh01 = -6 * t2 + 6 * t
    dh11 = 3 * t2 - 2 * t
    deriv_t = dh00 * p0 + dh10 * delta * m0 + dh01 * p1 + dh11 * delta * m1
    return val, deriv_t

def tri_cubic_interpolate(p, grid, values, vertex_gradients=None):
    # 1. Voxel Indexing
    v_i = [int((p[axis] - grid.bbox_min[axis]) / grid.spacing[axis]) for axis in range(3)]
    
    # 2. Local Offset
    v_min = [grid.bbox_min[axis] + v_i[axis] * grid.spacing[axis] for axis in range(3)]
    t = [(p[axis] - v_min[axis]) / grid.spacing[axis] for axis in range(3)]
    
    # 3. Z-interpolation (along axis 2)
    z_interp = [[None for _ in range(4)] for _ in range(4)]
    for i in range(4):
        for j in range(4):
            vals_z = [values[v_i[0] + i - 1, v_i[1] + j - 1, v_i[2] - 1 + k] for k in range(4)]
            if vertex_gradients is not None:
                m_vals_z = [vertex_gradients[v_i[0] + i - 1, v_i[1] + j - 1, v_i[2] - 1 + k][2] for k in range(4)]
            else:
                # Approximate derivatives using central differences if not provided
                m_vals_z = [0.0] * 4
                for k in range(4):
                    idx_prev = max(0, v_i[2] - 2 + k)
                    idx_next = min(values.shape[2] - 1, v_i[2] + k)
                    m_vals_z[k] = (values[v_i[0] + i - 1, v_i[1] + j - 1, idx_next] - values[v_i[0] + i - 1, v_i[1] + j - 1, idx_prev]) / grid.spacing[2]
            z_interp[j][i] = cubic_hermite(t[2], vals_z[0], vals_z[1], m_vals_z[0], m_vals_z[1], grid.spacing[2])
            
    # 4. Y-interpolation (along axis 1)
    y_interp = [None for _ in range(4)]
    for i in range(4):
        vals_y = [z_interp[j][i][0] for j in range(4)]
        y_interp[i] = cubic_hermite(t[1], vals_y[0], vals_y[1], 0.0, 0.0, grid.spacing[1])[0]
        
    # 5. X-interpolation (along axis 0)
    vals_x = [y_interp[i] for i in range(4)]
    result = cubic_hermite(t[0], vals_x[0], vals_x[1], 0.0, 0.0, grid.spacing[0])[0]
    
    return result
```
*Note: Gradient computation for the full vector follows the same interpolation tree applied to the gradient components at each vertex, as implemented in CGAL's `Interpolated_discrete_gradients_3` [S2].*

**Parameters:**
- **Boundary Conditions:** The method assumes the query point is within the grid bounds [S1, unofficial].
- **Boundary Access:** Accessing neighbors outside the grid bounds (e.g., $v_i-1$) requires handling [S1, unofficial].
- **Degenerate Input:** If the grid spacing is zero or non-uniform, the normalization $t = (p - v_{min}) / \Delta$ fails [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Cubic interpolation involves higher-order polynomial evaluations, which can suffer from floating-point precision issues if coordinates are large or voxel sizes are very small [G].
- **Boundary Access:** Accessing neighbors outside the grid bounds (e.g., $v_i-1$) requires handling. Common strategies include clamping to the edge voxel, mirroring, or periodic wrapping [S1, unofficial].
- **Degenerate Input:** If the grid spacing is zero or non-uniform, the normalization $t = (p - v_{min}) / \Delta$ fails. Uniform spacing is assumed [S1, unofficial].

## Subtopics

### [Nearest Voxel Lookup with Periodic Boundary](1573-nearest-voxel-lookup-with-periodic-boundary.md)
Nearest Voxel Lookup with Periodic Boundary retrieves the scalar density value of the single voxel containing a continuous 3D sample point, without interpolating neighboring values. It solves the problem of sampling arbitrary locations within a dense grid by mapping the point to integer grid indices using a floor-based nearest neighbor approach. Unlike [Interpolated Discrete Values & Gradients](1268-interpolated-discrete-values-gradients.md), which blends eight neighboring voxels to produce smooth fields, this method produces a constant field with faster computation but larger interpolation error margins. It differs from [Boundary-Safe Voxel Access](19620-boundary-safe-voxel-access.md) by wrapping indices using modulo arithmetic (periodic boundary conditions) instead of clamping or returning sentinel values for out-of-bounds access.

### [Dense Copy Extraction](3215-dense-copy-extraction.md)
Dense Copy Extraction extracts a spatial region defined by a bounding box from a sparse grid into a contiguous dense 3D array. It converts sparse, hierarchical data structures into fixed-resolution dense volumes. It differs from sibling methods by explicitly filling the entire output volume with sampled values from the source grid, rather than querying individual points or building hierarchical mipmaps.

### [Mipmap Grid Query](4154-mipmap-grid-query.md)
Mipmap Grid Query determines the appropriate mipmap level for querying grid values based on the normalized distance from the center of the base Axis-Aligned Bounding Box (AABB). It builds on [Interpolated Discrete Values & Gradients](1268-interpolated-discrete-values-gradients.md) by providing the mechanism to select the correct resolution level before interpolation [G].

### [Cylindrical Coordinate Interpolation](4282-cylindrical-coordinate-interpolation.md)
Cylindrical Coordinate Interpolation reconstructs volumetric data by mapping Cartesian query points into cylindrical coordinates before sampling. It differs from its sibling, [Spherical Coordinate Interpolation](6278-spherical-coordinate-interpolation.md), by utilizing radial, angular, and vertical dimensions for cylindrical data layouts.

### [Backprojection via Shepard's Interpolation](5864-backprojection-via-shepard-s-interpolation.md)
This method constructs a continuous scale field $S(\mathbf{x})$ from a discrete set of Laplacian of Gaussian (LoG) extrema by interpolating representative scales using basis functions, enabling smooth size-based transfer functions in volume rendering. It distinguishes itself from local descriptors that decrease away from extrema by providing a continuous representation, and from simple maximum blending by allowing weighted averaging, though it requires a visibility test to prevent scale bleeding from large features into small embedded ones.

### [Data Interpolation](7180-data-interpolation.md)
Data Interpolation is a preprocessing technique that maps arbitrarily shaped or scattered 3D data grids into rectangular grids suitable for visualization software. It solves the problem of rendering irregular or non-uniform grid data by converting it into a regular structure, enabling the use of standard volume texture generation and shader programming. This method is distinct from its siblings because it acts as a front-end resampling step rather than a direct rendering primitive; it transforms the data topology before the rendering pipeline begins. Unlike [Nearest Voxel Lookup with Periodic Boundary](1573-nearest-voxel-lookup-with-periodic-boundary.md) which queries existing regular grids, or [Backprojection via Shepard's Interpolation](5864-backprojection-via-shepard-s-interpolation.md) which may be used within iterative reconstruction, Data Interpolation explicitly constructs a new regular grid from scattered inputs using configurable filtering.

### [Polynomial and Spline Interpolation](11104-polynomial-and-spline-interpolation.md)
Polynomial and Spline Interpolation estimates volume values at arbitrary 3D locations where no discrete data was captured, creating smooth and continuous representations of the 3D volume from discrete acquired data [Interpolation](21959-interpolation.md). It differs from its siblings by offering higher-order continuity ($C^1$ or higher) and smoother gradients than linear methods, while providing explicit geometric control via knot vectors and weights unlike implicit neural representations [G].

### [Zero Set Initialization of Isosurfaces](11846-zero-set-initialization-of-isosurfaces.md)
This method initializes signed-distance volumes for isosurfaces defined on regularly sampled scalar fields by computing closest points based on local gradient estimates rather than formal trilinear interpolation definitions.

### [Inverse Isoparametric Mapping (2D)](19418-inverse-isoparametric-mapping-2d.md)
Inverse Isoparametric Mapping computes the natural coordinates $(\xi, \eta)$ of a point $(x, y)$ from known vector grid coordinates for a 2D quadrilateral element to enable velocity field sampling. This method provides exact geometric inversion for non-rectilinear elements, distinguishing it from sibling methods like [Nearest Voxel Lookup with Periodic Boundary](1573-nearest-voxel-lookup-with-periodic-boundary.md) by avoiding linear interpolation errors in distorted meshes.

### [Gradient Reconstruction and Estimation](22163-gradient-reconstruction-and-estimation.md)
Gradient reconstruction computes the first-order spatial derivatives of a scalar field $f(\mathbf{v})$ at continuous positions from discrete voxel data, producing a vector field $\nabla f(\mathbf{v}) = (\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z})^T$ that indicates the direction and magnitude of the steepest ascent. This family handles the reconstruction of the gradient field from an uncertain scalar field, resulting in a trivariate random vector representing the uncertainties of partial derivatives.

### Kriging Interpolation
Kriging Interpolation is an interpolation algorithm used to construct a regular grid data model from limited and discrete 3D borehole data [S3]. It solves the problem of creating a continuous field from sparse, irregularly spaced samples by using a variogram-based weighting scheme [S3]. The algorithm involves:
1.  **Gridding:** Setting the grid range and size based on data position and user requirements [S3].
2.  **Estimation Point:** Calculating the coordinates $(x,y,z)$ of the estimated point $p_0$ [S3].
3.  **Reference Points:** Selecting reference points $p_i$ using a search strategy (e.g., nearest distance) [S3].
4.  **Coefficients:** Calculating coefficients $K, \lambda, D$ of the equation set based on the variogram [S3].
5.  **Solving:** Solving the equation set using LU decomposition to obtain weight coefficients $\lambda_i$ [S3].
6.  **Interpolation:** Computing the property value $R'(p_0) = \sum_{i=1}^n \lambda_i R(p_i)$, where $n$ is the number of interpolation points, and rounding $R'$ to $R$ [S3].
7.  **Iteration:** Repeating steps 2-6 for all grid points [S3].
This method is particularly suited for geostatistical data where spatial correlation is modeled via variograms [S3].

### Constant Filter Radius Mapping
Constant Filter Radius Mapping maps curvilinear grid data to a rectangular grid using a user-set constant filter radius for spatial interpolation [S4, unofficial]. It is used when converting non-rectilinear data (e.g., from finite-element analysis) to a format suitable for volume rendering. A key pitfall is that it violates the Nyquist criteria when the input data has a wide range of scales and spatial densities; a single radius cannot adequately sample all parts of the input grid, leading to loss of accuracy in either dense or sparse regions [S4, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per query point, as it involves a fixed number of arithmetic operations (64 voxel accesses and cubic spline evaluations) regardless of grid size [S1, unofficial].
- **Memory Complexity:** $O(N_x N_y N_z)$ to store the discrete grid values and optionally the gradients [S2].
- **Measured Performance:** Cubic interpolation requires a 4x4x4 neighborhood of 64 voxels and multiple interpolation passes, implying higher computational overhead than linear or nearest-neighbor sampling [S1, unofficial].
- **Strengths:** Provides smooth, continuous fields with $C^0$ continuous gradients, reducing aliasing artifacts in isosurfaces and volume rendering [S1, unofficial][S2].
- **Limitations:** Requires 64 voxel accesses per query, which is more expensive than linear interpolation (8 accesses) or nearest-neighbor (1 access) [S1, unofficial].
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
The method originates from the use of cubic spline interpolation in computer graphics for smooth field evaluation. It is implemented in libraries such as CGAL's Isosurfacing module, specifically in `CGAL::Isosurfacing::Interpolated_discrete_values_3` and `CGAL::Isosurfacing::Interpolated_discrete_gradients_3`, for generating isosurfaces from discrete data [S2]. It is also used in CUDA-based volume rendering implementations to provide smooth scalar fields for transfer functions [S1, unofficial]. The technique is fundamental in geostatistics (Kriging) for interpolating sparse borehole data into regular grids for volume rendering [S3].

## Sources
[S1] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
[S2] 3D Isosurfacing, https://doc.cgal.org/latest/Isosurfacing_3/index.html, fetched 2026-10-29
[S3] Volume Rendering of 3D Borehole Data Based on GPU, https://doi.org/10.2991/icsem.2013.181, fetched 2026-10-26
[S4] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
