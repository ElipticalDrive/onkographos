# Interpolated Discrete Values & Gradients

Also called: Cubic Spline Interpolation, CubicSpline, Discrete Field Interpolation, Interpolated Grid Fields

## Overview
Interpolated Discrete Values & Gradients computes a continuous scalar field value and its spatial gradient at arbitrary 3D query points by performing tri-cubic interpolation over a discrete grid of vertex samples [S1, unofficial][S2]. It solves the problem of evaluating smooth density and gradient fields from voxelized or grid-based data for volume rendering and isosurfacing [S1, unofficial][S2]. Unlike [Nearest Voxel Lookup with Periodic Boundary](1573-nearest-voxel-lookup-with-periodic-boundary.md), which produces a piecewise-constant field with lower accuracy, this method blends 64 neighboring voxels to ensure smooth fields [S1, unofficial][S4, unofficial]. It differs from [Gradient Computation via Finite Differences](1077-gradient-computation-via-finite-differences.md) by deriving gradients analytically from the interpolation basis functions rather than approximating them via finite differences of discrete values [S2].

## How it works
**Inputs:**
- A query point $\mathbf{p} = (x, y, z)$ in continuous space [S1, unofficial].
- A structured 3D grid of discrete scalar values $V$ defined at integer vertex indices $(i, j, k)$ [S2].
- Grid metadata: bounding box bounds, voxel dimensions $\mathbf{d} = (d_x, d_y, d_z)$, and grid extents $(N_x, N_y, N_z)$ [S1, unofficial][S2].

**Outputs:**
- Scalar value $f(\mathbf{p})$.
- Gradient vector $\nabla f(\mathbf{p}) = (\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z})$ [S2].

**Data Structures:**
- `Grid`: A structured array or tensor storing scalar values at integer coordinates. Accessor `grid.point(i, j, k)` returns the value at vertex $(i, j, k)$ [S2].
- `Values`: A field object wrapping the grid, providing interpolation access [S2].
- `Gradients`: A field object computing gradients based on the `Values` field [S2].

**Algorithm Steps:**

1. **Voxel Coordinate Calculation:** Determine the integer voxel indices containing the query point [S1, unofficial].
   $$ v_i[axis] = \lfloor \frac{p_{axis} - bounds_{min, axis}}{d_{axis}} \rfloor $$
   where $axis \in \{x, y, z\}$ [S1, unofficial].

2. **Local Offset Calculation:** Compute the fractional position $\mathbf{t} = (t_x, t_y, t_z)$ within the voxel, normalized to $[0, 1]$ [S1, unofficial].
   $$ \mathbf{v}_{min} = \mathbf{bounds}_{min} + \mathbf{v}_i \odot \mathbf{d} $$
   $$ t_{axis} = \frac{p_{axis} - v_{min, axis}}{d_{axis}} $$
   where $\odot$ denotes element-wise multiplication [S1, unofficial].

3. **1D Cubic Interpolation Basis:** Define the cubic Hermite spline basis functions for an interval $[x_k, x_{k+1}]$ with length $\Delta x = x_{k+1} - x_k$, value $p_k$, derivative $m_k$, and normalized parameter $t \in [0, 1]$ [S1, unofficial]:
   $$ t_2 = t^2, \quad t_3 = t^3 $$
   $$ h_{00} = 2t_3 - 3t_2 + 1 $$
   $$ h_{10} = t_3 - 2t_2 + t $$
   $$ h_{01} = -2t_3 + 3t_2 $$
   $$ h_{11} = t_3 - t^2 $$
   The interpolated value $P$ at $t$ is:
   $$ P(t) = h_{00} p_k + h_{10} \Delta x m_k + h_{01} p_{k+1} + h_{11} \Delta x m_{k+1} $$
   [S1, unofficial].

4. **Tri-Cubic Interpolation (Value):** Perform 1D interpolation along each axis sequentially using a 4x4x4 neighborhood of values [S1, unofficial]. Let $V(i, j, k)$ be the value at grid vertex $(i, j, k)$.
   - **Z-axis:** For each $j \in [-1, 2]$ and $i \in [-1, 2]$, interpolate along Z using 4 points $V(v_i[0]+i, v_i[1]+j, v_i[2]+k)$ for $k \in \{-1, 0, 1, 2\}$:
     $$ Z_{interp}[j+1][i+1] = \text{CINT\_CR}(t_z, V(v_i[0]+i, v_i[1]+j, v_i[2]-1), V(v_i[0]+i, v_i[1]+j, v_i[2]), V(v_i[0]+i, v_i[1]+j, v_i[2]+1), V(v_i[0]+i, v_i[1]+j, v_i[2]+2)) $$
   - **Y-axis:** For each $i \in [-1, 2]$, interpolate along Y using the 4 Z-interpolated values:
     $$ Y_{interp}[i] = \text{CINT\_CR}(t_y, Z_{interp}[0][i], Z_{interp}[1][i], Z_{interp}[2][i], Z_{interp}[3][i]) $$
   - **X-axis:** Interpolate along X using the 4 Y-interpolated values:
     $$ result = \text{CINT\_CR}(t_x, Y_{interp}[0], Y_{interp}[1], Y_{interp}[2], Y_{interp}[3]) $$
   This requires 64 voxel lookups [S1, unofficial].

5. **Gradient Computation:** The gradient $\nabla f(\mathbf{p})$ is computed by applying the derivative basis functions along each axis [S2]. If analytical gradients are not available at grid vertices, they can be computed using finite differences on the `Values` field [S2].
   - If using the cubic spline derivative formula from Step 3, compute partial derivatives $\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z}$ by differentiating the interpolation chain [G].
   - Alternatively, use `gradients.compute_discrete_gradients(values)` which may employ finite difference schemes [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cubic_hermite(p0, m0, p1, m1, t, delta):
    """
    Cubic Hermite interpolation for value.
    p0, p1: values at endpoints
    m0, m1: derivatives at endpoints
    t: normalized parameter in [0, 1]
    delta: length of interval
    Returns: value
    """
    t2 = t * t
    t3 = t2 * t
    
    # Basis functions for value
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    
    value = h00 * p0 + h10 * delta * m0 + h01 * p1 + h11 * delta * m1
    return value

def interpolate_tricubic(grid, p, bounds_min, voxel_dim, get_val, get_deriv):
    """
    Interpolates scalar value at point p using tri-cubic interpolation.
    Assumes derivatives are provided by get_deriv or are zero.
    """
    # 1. Voxel coordinates
    v_i = floor((p - bounds_min) / voxel_dim)
    
    # 2. Local offset
    v_min = bounds_min + v_i * voxel_dim
    t = (p - v_min) / voxel_dim
    
    # 3. Tri-cubic interpolation
    # We need a 4x4x4 neighborhood. 
    # Indices relative to v_i: -1, 0, 1, 2
    
    # Z-interpolation: 4x4 grid of values
    z_interp = [[0.0]*4 for _ in range(4)]
    for j in range(-1, 3):
        for i in range(-1, 3):
            # Get 4 Z neighbors
            v0 = get_val(v_i[0] + i, v_i[1] + j, v_i[2] - 1)
            v1 = get_val(v_i[0] + i, v_i[1] + j, v_i[2])
            v2 = get_val(v_i[0] + i, v_i[1] + j, v_i[2] + 1)
            v3 = get_val(v_i[0] + i, v_i[1] + j, v_i[2] + 2)
            
            # Get derivatives at these points (or assume 0 if not provided)
            m0 = get_deriv(v_i[0] + i, v_i[1] + j, v_i[2] - 1)
            m1 = get_deriv(v_i[0] + i, v_i[1] + j, v_i[2])
            m2 = get_deriv(v_i[0] + i, v_i[1] + j, v_i[2] + 1)
            m3 = get_deriv(v_i[0] + i, v_i[1] + j, v_i[2] + 2)
            
            # Interpolate along Z using cubic_hermite
            # Note: CINT_CR in [S1, unofficial] uses 4 points, 
            # which implies a Catmull-Rom or cubic spline chain.
            # We chain two Hermite interpolations or use a 4-point kernel.
            # Standard approach: interpolate between (v0,v1) and (v2,v3), then between results.
            # For simplicity matching [S1, unofficial] CINT_CR signature with 4 values:
            # We assume m0..m3 are provided or zero.
            mid1 = cubic_hermite(v0, m0, v1, m1, t[2], voxel_dim[2])
            mid2 = cubic_hermite(v2, m2, v3, m3, t[2], voxel_dim[2])
            # Approximate derivatives for mid points if not stored
            dm1 = (v1 - v0) / voxel_dim[2]
            dm2 = (v3 - v2) / voxel_dim[2]
            z_interp[j+1][i+1] = cubic_hermite(mid1, dm1, mid2, dm2, t[2], voxel_dim[2])

    # Y-interpolation: 4 values
    y_interp = [0.0, 0.0, 0.0, 0.0]
    for i in range(-1, 3):
        v0 = z_interp[0][i+1]
        v1 = z_interp[1][i+1]
        v2 = z_interp[2][i+1]
        v3 = z_interp[3][i+1]
        
        dm1 = (z_interp[1][i+1] - z_interp[0][i+1]) / voxel_dim[1]
        dm2 = (z_interp[3][i+1] - z_interp[2][i+1]) / voxel_dim[1]
        mid1 = cubic_hermite(v0, dm1, v1, dm1, t[1], voxel_dim[1])
        mid2 = cubic_hermite(v2, dm2, v3, dm2, t[1], voxel_dim[1])
        y_interp[i+1] = cubic_hermite(mid1, (v1-v0)/voxel_dim[1], mid2, (v3-v2)/voxel_dim[1], t[1], voxel_dim[1])

    # X-interpolation: 1 value
    v0 = y_interp[0]
    v1 = y_interp[1]
    v2 = y_interp[2]
    v3 = y_interp[3]
    
    dm1 = (y_interp[1] - y_interp[0]) / voxel_dim[0]
    dm2 = (y_interp[3] - y_interp[2]) / voxel_dim[0]
    mid1 = cubic_hermite(v0, dm1, v1, dm1, t[0], voxel_dim[0])
    mid2 = cubic_hermite(v2, dm2, v3, dm2, t[0], voxel_dim[0])
    value = cubic_hermite(mid1, (v1-v0)/voxel_dim[0], mid2, (v3-v2)/voxel_dim[0], t[0], voxel_dim[0])
    
    return value

# Usage example based on [S2]
# grid = Cartesian_grid_3(bbox, spacing)
# values = Interpolated_discrete_values_3(grid)
# gradients = Interpolated_discrete_gradients_3(grid)
# # Populate values...
# # gradients.compute_discrete_gradients(values)
```

**Parameters:**
- `grid`: The structured grid object providing spatial indexing [S2].
- `isovalue`: Threshold for isosurfacing (used in downstream applications like Marching Cubes or Dual Contouring) [S2].
- `voxel_dim`: Physical size of each voxel [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Accessing voxels outside the grid bounds (indices $<0$ or $\ge N$) requires clamping, wrapping, or extrapolation. The source [S1, unofficial] does not specify boundary handling, so implementation must define it [G].
- **Precision:** Cubic interpolation involves higher-order polynomial evaluations, which may suffer from floating-point precision errors near grid boundaries or with large coordinate values [G].
- **Derivative Availability:** If analytical gradients are not provided at grid vertices, finite differences must be used, which may reduce gradient accuracy compared to the interpolation basis derivatives [S2].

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
Gradient reconstruction computes the first-order spatial derivatives of a scalar field $f(\mathbf{v})$ at continuous positions from discrete voxel data, producing a vector field $\nabla f(\mathbf{v}) = (\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z})^T$ that indicates the direction and magnitude of the steepest ascent. This family focuses on estimating the rate of change from discrete samples, which is critical for lighting calculations, normal estimation in ray casting, and uncertainty propagation in volume rendering.

### Kriging Interpolation
Kriging Interpolation is an interpolation algorithm used to construct a regular grid data model from limited and discrete 3D borehole data [S3]. It solves the problem of irregular sampling in geospatial data by using a variogram-based weighted average. The process involves:
1. **Gridding:** Setting the grid range and size based on data position and user requirements [S3].
2. **Point Estimation:** Calculating the estimated point coordinates $\mathbf{p}_0$ [S3].
3. **Reference Selection:** Selecting reference points $\mathbf{p}_i$ using a search strategy (e.g., nearest distance) [S3].
4. **Coefficient Calculation:** Computing coefficients $K, \lambda, D$ of the equation set based on the variogram model [S3].
5. **Solving:** Solving the linear equation set using LU decomposition to obtain weight coefficients $\lambda_i$ [S3].
6. **Interpolation:** Calculating the property value $R'(\mathbf{p}_0) = \sum_{i=1}^n \lambda_i R(\mathbf{p}_i)$, where $n$ is the number of interpolation points, and rounding the result [S3].
7. **Iteration:** Repeating steps 2-6 for all grid points [S3].
This method is distinct from local cubic splines as it is a global statistical estimator [S3].

### Constant Filter Radius Mapping
Constant Filter Radius Mapping maps curvilinear grid data to a rectangular grid using a user-set constant filter radius for spatial interpolation [S4, unofficial]. It is used for resampling scattered or curvilinear data into a regular structure. A key pitfall is that it violates the Nyquist criteria when input data has a wide range of scales and spatial densities; a single radius cannot adequately sample all parts of the input grid, leading to loss of accuracy in either sparse or dense regions [S4, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per query point, as it involves a fixed number of arithmetic operations and memory accesses (64 lookups for tri-cubic) [S1, unofficial].
- **Memory Complexity:** $O(N)$ for storing the grid, where $N$ is the number of voxels [S2].
- **Performance:** Tri-cubic interpolation is computationally more expensive than linear or nearest-neighbor interpolation due to the 64-neighbor requirement and polynomial evaluations [S1, unofficial]. However, it provides significantly higher visual quality for smooth fields [S1, unofficial].
- **Strengths:** Produces smooth, continuous fields with $C^0$ continuity in value and gradient, suitable for high-quality volume rendering and isosurfacing [S1, unofficial][S2].
- **Limitations:** High memory bandwidth usage due to 64 lookups; sensitive to boundary conditions; requires structured grid data [S1, unofficial][S2].
- **When to Use:** When smooth density and normal fields are required for rendering or geometric reconstruction from structured data [S1, unofficial][S2].
- **When Not to Use:** For sparse data, unstructured grids, or when performance is critical and visual smoothness is less important [S1, S4, unofficial].

## Background
The method originates from the use of cubic spline interpolation for scalar field evaluation in volume rendering and isosurfacing [S1, unofficial][S2]. It is implemented in libraries such as CGAL's Isosurfacing module (`CGAL::Isosurfacing::Interpolated_discrete_values_3` and `CGAL::Isosurfacing::Interpolated_discrete_gradients_3`) for contouring discrete data [S2]. The technique is also applied in geospatial volume rendering using Kriging interpolation for borehole data [S3].

## Sources
[S1] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
[S2] 3D Isosurfacing, https://doc.cgal.org/latest/Isosurfacing_3/index.html, fetched 2026-10-29
[S3] Volume Rendering of 3D Borehole Data Based on GPU, https://doi.org/10.2991/icsem.2013.181, fetched 2026-10-26
[S4] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
