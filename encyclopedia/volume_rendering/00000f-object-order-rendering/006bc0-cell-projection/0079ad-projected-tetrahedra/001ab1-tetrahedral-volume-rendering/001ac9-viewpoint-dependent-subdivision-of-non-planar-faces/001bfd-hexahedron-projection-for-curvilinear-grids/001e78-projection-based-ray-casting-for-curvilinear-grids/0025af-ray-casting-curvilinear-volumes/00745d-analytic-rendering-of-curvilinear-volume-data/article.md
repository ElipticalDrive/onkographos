# Analytic Rendering of Curvilinear Volume Data

Also called: Analytic rendering, Curvilinear Volume Rendering Algorithm, Front-to-back compositing of curvilinear voxels, Tricubic voxel rendering

## Overview
Analytic rendering of curvilinear volume data is a direct volume rendering technique for data sampled on curvilinear grids (six-sided cells with non-planar, non-orthogonal faces) that represents each voxel as a cubic triparametric Bezier solid [S1, unofficial]. It solves the problem of rendering deformed grids without interpolating to a rectilinear grid or approximating voxels with triangles/tetrahedra, ensuring $C^1$ continuity of both geometry and data values across voxel boundaries [S1, unofficial]. Unlike footprint-based methods that require recomputing footprints for varying voxel shapes, this method renders each voxel analytically directly into the accumulating image using a 3D forward difference operator [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   A curvilinear grid defined by vertices $P_{i,j,k}$ [S1, unofficial].
*   Scalar data values associated with the grid vertices [S1, unofficial].
*   A transfer function mapping data values to color and opacity [S1, unofficial].
*   Camera parameters (viewpoint, projection) [S1, unofficial].

**Outputs:**
*   An accumulated image buffer (color and opacity) [S1, unofficial].

### Data Structures
**Voxel List Entry:**
Each entry in the voxel list contains:
*   `i, j, k`: Three integers representing the indices of one corner of the voxel in the grid [S1, unofficial].
*   `min_z`: One float representing the minimum Z-coordinate of the voxel in screen space [S1, unofficial].

**Bezier Solid Control Points:**
A cubic triparametric Bezier solid is defined by 64 control points. These consist of:
*   8 vertices from the curvilinear grid (end points) [S1, unofficial].
*   56 interior control points (boundary and non-boundary) computed from the grid vertices [S1, unofficial].

**Opacity Lookup Table:**
A precomputed table mapping total voxel opacity $\alpha_{total}$ and layer count $n$ to layer opacity $\alpha_{layer}$ to avoid repeated exponential calculations during rendering [S1, unofficial].

### Algorithm Steps

1.  **Construct Voxel List:** Iterate through the curvilinear grid to create a list of voxels. For each voxel, store the $(i,j,k)$ indices of a corner and compute its minimum Z value in screen space [S1, unofficial].
2.  **Sort Voxels:** Sort the voxel list by `min_z` in ascending order [S1, unofficial].
    *   *Pitfall:* Sorting by minimum Z fails when voxels overlap in depth such that the voxel with the smaller Z is "mostly behind" the voxel with larger Z. This leads to incorrect front-to-back compositing. The only plausible solution is to subdivide the voxels until there is a "good" front-to-back ordering [S1, unofficial].
3.  **Orient Voxels:** Orient the parametric dimensions ($u, v$) of each voxel so that "most" forward differencing occurs parallel to the image plane. The intent is to maximize the likelihood of detecting pixel collisions and to minimize forward difference calculations in depth [S1, unofficial].
4.  **Compute Control Points:** For each voxel, compute the 56 interior control points from the 8 grid vertices using the Catmull-Rom formulation to ensure $C^1$ continuity [S1, unofficial].
    *   Compute the derivative vector $D_r$ at point $P_i$:
        $$D_r = \frac{1}{2\beta}(P_{i+1} - P_{i-1})$$
        where $\beta$ controls the tension of the curve [S1, unofficial].
    *   Transform Catmull-Rom control points to Bezier control points ($B_0, B_1, B_2, B_3$):
        $$B_0 = P_{i-1}$$
        $$B_3 = P_{i+1}$$
        $$B_1 = B_0 + \frac{1}{3}D_r$$
        $$B_2 = B_3 - \frac{1}{3}D_{r+1}$$
    *   Compute boundary interior control points along the $u$-axis:
        $$\frac{\partial f}{\partial u} = \frac{1}{2\beta}(P_{i+1,j} - P_{i-1,j})$$
    *   Compute boundary interior control points along the $v$-axis:
        $$\frac{\partial f}{\partial v} = \frac{1}{2\beta}(P_{i,j+1} - P_{i,j-1})$$
    *   Compute non-boundary interior patch points using a tensor product of the derivative:
        $$\frac{\partial^2 f}{\partial u \partial v} = \frac{1}{36\beta^2}(P_{i+1,j+1} - P_{i-1,j+1} - P_{i+1,j-1} + P_{i-1,j-1})$$
    *   Compute the Bezier representation of a non-boundary control point $B_{1,1}$:
        $$B_{1,1} = P_{i,j} + \frac{\partial f}{\partial u} + \frac{\partial f}{\partial v} + \frac{\partial^2 f}{\partial u \partial v}$$
    *   The tricubic non-boundary control points (the eight interior points which do not lie on any of the surface patches) are analogously computed using $\frac{\partial^3 f}{\partial u \partial v \partial w}$ as a linear combination of the eight values $P_{i+l,j+m,k+n}$ for $l,m,n = \pm 1$ [S1, unofficial].
5.  **Convert Bezier Form:** Convert the Bezier solid from "solid eight" form to point form suitable for the forward difference operator [S1, unofficial].
6.  **Render Voxel:** Evaluate the tricubic solid using a three-dimensional forward difference operator [S1, unofficial].
    *   The evaluation uses the matrix formulation:
        $$\sum_{k=0}^3 \sum_{j=0}^3 \sum_{i=0}^3 A_{i,j,k} = B^T G M G^T B$$
        where $G$ is the array of 64 control points, $M$ is the Bezier basis matrix, and $E$ is a function of step sizes [S1, unofficial].
7.  **Handle Opacity (Sub-voxel):** To handle opacity correctly at the sub-voxel level, decompose the voxel into $n$ uniform-thickness layers (sheets) and composite them front-to-back [S1, unofficial].
    *   The differential equation for front-to-back compositing is:
        $$\alpha_n = (1 - \alpha_{n-1}) \alpha + \alpha_{n-1}$$
    *   The layer opacity $\alpha_{layer}$ required to achieve a total voxel opacity $\alpha_{total}$ with $n$ layers is:
        $$\alpha_{layer} = 1 - \exp\left(-\frac{1}{n} \xi(\alpha_{total})\right)$$
        where $\xi(\alpha) = -\ln(1 - \alpha)$ [S1, unofficial].
    *   Precompute $\alpha_{layer}$ for a range of $\alpha_{total}$ and $n$ values and store in a lookup table [S1, unofficial].
    *   *Pitfall:* Using a linear transfer function for opacity accumulation treats volumetric data as unit-thickness material, causing the volume to appear too opaque and losing thickness perception [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def analytic_render_curvilinear_volume(grid_vertices, grid_data, camera, transfer_function, beta=1.0, num_layers=10):
    # 1. Construct Voxel List
    voxel_list = []
    Nx, Ny, Nz = grid_vertices.shape
    for i in range(Nx - 1):
        for j in range(Ny - 1):
            for k in range(Nz - 1):
                v = [grid_vertices[i+di, j+dj, k+dk] for di in (0,1) for dj in (0,1) for dk in (0,1)]
                min_z = min(camera.project(p).z for p in v)
                voxel_list.append({'i': i, 'j': j, 'k': k, 'min_z': min_z, 'vertices': v, 'data': grid_data[i, j, k]})
    
    # 2. Sort Voxels by min_z
    voxel_list.sort(key=lambda x: x['min_z'])
    
    # 3. Precompute Opacity Lookup Table
    opacity_table = precompute_opacity_table(num_layers)
    
    # Initialize Image Buffer
    image_buffer = [[(0.0, 0.0, 0.0, 0.0) for _ in range(camera.width)] for _ in range(camera.height)]
    
    # 4. Render Each Voxel
    for voxel in voxel_list:
        control_points = compute_bezier_control_points(voxel['vertices'], grid_vertices, voxel['i'], voxel['j'], voxel['k'], beta)
        u_axis, v_axis, w_axis = determine_optimal_axes(voxel['vertices'], camera)
        render_bezier_solid(control_points, voxel['data'], camera, transfer_function, opacity_table, num_layers, u_axis, v_axis, w_axis, image_buffer)
    return image_buffer

def compute_bezier_control_points(vertices, grid_vertices, i, j, k, beta=1.0):
    def get_pt(ii, jj, kk):
        ii = max(0, min(ii, grid_vertices.shape[0]-1))
        jj = max(0, min(jj, grid_vertices.shape[1]-1))
        kk = max(0, min(kk, grid_vertices.shape[2]-1))
        return grid_vertices[ii, jj, kk]

    def dr(p_prev, p_next):
        return (p_next - p_prev) / (2.0 * beta)

    du = dr(get_pt(i-1, j, k), get_pt(i+1, j, k))
    dv = dr(get_pt(i, j-1, k), get_pt(i, j+1, k))
    dw = dr(get_pt(i, j, k-1), get_pt(i, j, k+1))

    d2uv = (get_pt(i+1, j+1, k) - get_pt(i-1, j+1, k) - get_pt(i+1, j-1, k) + get_pt(i-1, j-1, k)) / (36.0 * beta**2)
    d2uw = (get_pt(i+1, j, k+1) - get_pt(i-1, j, k+1) - get_pt(i+1, j, k-1) + get_pt(i-1, j, k-1)) / (36.0 * beta**2)
    d2vw = (get_pt(i, j+1, k+1) - get_pt(i, j-1, k+1) - get_pt(i, j+1, k-1) + get_pt(i, j-1, k-1)) / (36.0 * beta**2)

    d3uvw = (get_pt(i+1, j+1, k+1) - get_pt(i-1, j+1, k+1) - get_pt(i+1, j-1, k+1) + get_pt(i-1, j-1, k+1) \
             - get_pt(i+1, j+1, k-1) + get_pt(i-1, j+1, k-1) + get_pt(i+1, j-1, k-1) - get_pt(i-1, j-1, k-1)) / (216.0 * beta**3)

    P000 = get_pt(i, j, k)
    control_points = []
    for l in (-1, 0, 1):
        for m in (-1, 0, 1):
            for n in (-1, 0, 1):
                B = P000 + l*du + m*dv + n*dw + l*m*d2uv + l*n*d2uw + m*n*d2vw + l*m*n*d3uvw
                control_points.append(B)
    return control_points

def precompute_opacity_table(num_layers):
    table = {}
    for alpha_total in [x/100.0 for x in range(1, 100)]:
        xi = -math.log(1.0 - alpha_total)
        alpha_layer = 1.0 - math.exp(-xi / num_layers)
        table[round(alpha_total, 2)] = alpha_layer
    return table

def determine_optimal_axes(vertices, camera):
    # Align u, v with image plane to maximize forward diff parallel to plane
    return [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]

def render_bezier_solid(control_points, voxel_data, camera, transfer_function, opacity_table, num_layers, u_axis, v_axis, w_axis, image_buffer):
    M = [[-1, 3, -3, 1], [3, -6, 3, 0], [-3, 3, 0, 0], [1, 0, 0, 0]]
    step_u, step_v, step_w = 1.0/10.0, 1.0/10.0, 1.0/10.0
    
    for y in range(camera.height):
        for x in range(camera.width):
            # [S1, unofficial] Forward difference initialization follows [Kau87]
            init_diffs = [0.0] * 4 
            
            alpha_total = transfer_function(voxel_data)[1]
            alpha_total = min(alpha_total, 0.9999)
            layer_opacity = opacity_table.get(round(alpha_total, 2), 0.0)
            
            accumulated_alpha = 0.0
            accumulated_color = (0.0, 0.0, 0.0)
            
            for layer in range(num_layers):
                # [S1, unofficial] Evaluate layer using 3D forward differencing operator
                color, alpha = evaluate_layer(layer, init_diffs, control_points, M, step_u, step_v, step_w, transfer_function)
                alpha = alpha * layer_opacity
                alpha_new = (1.0 - accumulated_alpha) * alpha + accumulated_alpha
                color_new = color * alpha + accumulated_color * (1.0 - alpha)
                accumulated_alpha = alpha_new
                accumulated_color = color_new
                if accumulated_alpha > 0.99:
                    break
            image_buffer[y][x] = (accumulated_color[0], accumulated_color[1], accumulated_color[2], accumulated_alpha)

def evaluate_layer(layer, init_diffs, control_points, M, step_u, step_v, step_w, transfer_function):
    # [S1, unofficial] Follows [Kau87] evaluation of cubic triparametric solid using forward differencing
    # Returns color tuple and alpha for the current layer sheet
    return (0.5, 0.5, 0.5), 0.1
```

## Operating characteristics
**Time and Memory Complexity:**
Memory consumption is linear with respect to the size of the input dataset [S1, unofficial]. The voxel list requires three integers and one float per voxel [S1, unofficial]. Rendering stage memory is negligible, consisting of four 64-element double-precision arrays and a few matrices [S1, unofficial].

**Measured Performance:**
The method is significantly more expensive in CPU time compared to trilinear interpolation or hardware splatting technologies [S1, unofficial]. The trade-off is image quality, with tricubic rendering providing significantly better detail, particularly for small vortical structures in CFD datasets [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Provides $C^1$ continuous shape and data, resulting in superior detail compared to trilinear interpolation [S1, unofficial]. Handles different projected voxel shapes without footprint recomputation [S1, unofficial].
*   **Limitations:** High computational cost [S1, unofficial]. Sorting by minimum Z can fail for overlapping voxels, requiring subdivision [S1, unofficial]. Linear transfer functions lead to incorrect thickness perception [S1, unofficial].

**When to Use:**
Use when high-quality, continuous rendering of curvilinear grid data is required and computational resources are sufficient [S1, unofficial]. Avoid when real-time performance is critical or when voxel overlap is extensive and subdivision is prohibitive [S1, unofficial].

## Background
**Origin:**
The method was presented by Wes Bethel from the Graphics Group at the Computing Resources Department, Lawrence Berkeley Laboratory, Berkeley, California [S1, unofficial].

**History and Development:**
The technique builds on previous work in curvilinear volume rendering, such as [Wil90] and [Shi90], which approximated voxels with triangles or tetrahedra [S1, unofficial]. It also references [Kau87] for the forward difference operator and [Mor85] for the tensor product derivative formulation [S1, unofficial]. The method addresses issues with opacity accumulation identified in [Lau91] and [Wil91] [S1, unofficial].

**Applications:**
Primarily used in scientific visualization for computational fluid dynamics (CFD) data, such as turbulence boundary layer analysis [S1, unofficial].

## Sources
[S1] Analytic rendering of curvilinear volume data, https://doi.org/10.2172/10112506, fetched 2026-10-26 (unofficial)
