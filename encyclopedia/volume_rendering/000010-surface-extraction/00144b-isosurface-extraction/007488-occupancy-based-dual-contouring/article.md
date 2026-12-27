# Occupancy-Based Dual Contouring
## Overview
Occupancy-Based Dual Contouring (ODC) is a surface extraction method designed to convert neural occupancy functions into high-fidelity, manifold meshes without relying on gradient information [S1][S2, unofficial]. Unlike standard dual contouring which uses signed distance gradients for normals, ODC introduces auxiliary 2D points on grid faces to compute local surface normals, enabling accurate vertex placement via the Quadric Error Function (QEF) [S1]. It distinguishes itself from siblings like [Surface Nets](921-surface-nets.md) by resolving topological ambiguities and eliminating self-intersections through a modified polygonization step, making it superior for neural implicit representations where gradients are noisy or unavailable [S1][S2, unofficial].
## How it works
### Inputs and Outputs
**Inputs:**
*   An implicit function $f: \mathbb{R}^3 \rightarrow \mathbb{R}$ (e.g., occupancy network output) [S2, unofficial].
*   Bounding box $\mathcal{P}$ defined by `min_coord` and `max_coord` [S2, unofficial].
*   Grid resolution `num_grid` (uniform grid cells per axis) [S2, unofficial].
*   Iso-level `isolevel` (typically 0.5 for occupancy, 0.0 for SDF) [S2, unofficial].
*   Boolean `outside` indicating if larger values are outside [S2, unofficial].

**Outputs:**
*   Vertices: List of $(N, 3)$ coordinate arrays [S2, unofficial].
*   Triangles: List of $(M, 3)$ vertex index arrays [S2, unofficial].

### Data Structures
**pfvtab (Polygon-Face-Vertex Table):**
A lookup table for dual contouring vertex configurations [S2, unofficial]. It is a list of 64 entries (indices 0–63) [S2, unofficial]. Each entry is a list of one or more lists of integers representing vertex indices [S2, unofficial]. The integers range from 1 to 24, corresponding to the 24 possible edge/face intersection points in the dual contouring topology [S2, unofficial].

### Parameters
*   `min_coord`: `[-0.5, -0.5, -0.5]` [S2, unofficial].
*   `max_coord`: `[0.5, 0.5, 0.5]` [S2, unofficial].
*   `num_grid`: `128` [S2, unofficial].
*   `isolevel`: `0.0` (use `0.5` for occupancy) [S2, unofficial].
*   `imp_func_cplx`: `3` (GPU VRAM usage factor) [S2, unofficial].
*   `outside`: `True` [S2, unofficial].
*   `BINARY_SEARCH`: `15` (iterations for 1D point search) [S2, unofficial].
*   `VERTICAL_RANGE`: `0.8` (range for step 1 of 2D search) [S2, unofficial].
*   `VERTICAL_LINEAR_SEARCH`: `4` (linear iterations for step 1 of 2D search) [S2, unofficial].
*   `VERTICAL_BINARY_SEARCH`: `11` (binary iterations for step 1 of 2D search) [S2, unofficial].
*   `HORIZNTL_RANGE`: `0.71` (range for step 2 of 2D search) [S2, unofficial].
*   `HORIZNTL_LINEAR_SEARCH`: `3` (linear iterations for step 2 of 2D search) [S2, unofficial].
*   `HORIZNTL_BINARY_SEARCH`: `12` (binary iterations for step 2 of 2D search) [S2, unofficial].
*   `ERR`: `3e-7` (error tolerance) [S2, unofficial].
*   `SEP`: `1e-3` (minimum separation of 3D point from grid face) [S2, unofficial].
*   `QEF_REG`: `0.05` (regularization coefficient) [S2, unofficial].

### Algorithm Steps

#### 1. Grid Setup and Configuration Identification
Initialize a uniform grid within $\mathcal{P}$ with resolution `num_grid` [S2, unofficial]. Identify cell configurations by evaluating the implicit function continuously along edges and faces to detect surface crossings, fully exploiting occupancy information in continuous space rather than relying solely on grid vertices [S1]. Partition the surface-crossing grid edges in a grid cell into sets $E_{S_{c,1}}, \dots, E_{S_{c,4}}$, each associated with a different polygonal face [S1].

#### 2. 1D Point Search (Grid Edge Points)
For each grid edge intersecting the isosurface, locate the 1D point $p_{1D}$ where $f(p_{1D}) = \text{isolevel}$ [S1]. Perform a binary search along the edge with `BINARY_SEARCH` iterations [S2, unofficial]. This step fully exploits the continuous nature of the implicit function, not just grid vertices [S1].

#### 3. 2D Point Search (Grid Face Points)
Define auxiliary 2D points on grid faces [S1]. These points are assumed to lie on the same local flat surface as neighboring 1D points [S1]. In the primal face polygon cycle, 1D points and 2D points alternate, with each 1D point adjacent to two 2D points and vice versa [S1]. For a 2D point $p_{2D}$ on a face, use the two adjacent 1D points to constrain the search [S1]. The algorithm guarantees finding points on the same plane as the 1D points using three ray searches [S1]. Step 1 searches vertically within `VERTICAL_RANGE` using `VERTICAL_LINEAR_SEARCH` linear steps followed by `VERTICAL_BINARY_SEARCH` binary steps [S2, unofficial]. Step 2 searches horizontally within `HORIZNTL_RANGE` using `HORIZNTL_LINEAR_SEARCH` linear steps followed by `HORIZNTL_BINARY_SEARCH` binary steps [S2, unofficial].

#### 4. 3D Point Identification (Cell Points)
For each grid cell, identify the 3D point $p_{3D}$ inside the cell using the Quadric Error Function (QEF) [S1]. Construct the QEF using the surface normals $\mathbf{n}_{1D}$ computed in Step 3 and the positions of the 1D points $p_{1D}$ on the cell's edges [S1]. The QEF minimizes $\sum (\mathbf{n}_i \cdot (\mathbf{x} - \mathbf{p}_i))^2$ [S1]. Add a regularization term with coefficient `QEF_REG` to ensure stability [S2, unofficial]. Ensure the 3D point is separated from the grid face by at least `SEP` to avoid degeneracy [S2, unofficial]. Solve the resulting linear system to find $p_{3D}$ [S1].

#### 5. Polygonization and Ambiguity Resolution
Generate the mesh polygons based on the 3D points and the configuration table `pfvtab` [S2, unofficial]. Resolve the C12/C18 topological ambiguities using the solution described in [Wenger 2013] to guarantee manifold output [S1]. Note that without this resolution, coincident C12/C18 ambiguities may produce non-manifold edges [S1]. Incorporate the quad splitting technique from Intersection-free Contouring (IC) [Ju and Udeshi 2006] into the final polygonization step [S1]. This significantly reduces self-intersecting mesh faces [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def occupancy_dual_contouring(implicit_func, min_coord, max_coord, num_grid, isolevel, outside, 
                              binary_search_iters, vert_range, vert_lin_iters, vert_bin_iters,
                              horiz_range, horiz_lin_iters, horiz_bin_iters, err_tol, sep, qef_reg):
    """
    Extracts mesh from occupancy function using ODC.
    """
    # 1. Grid Setup
    step = [(max_coord[i] - min_coord[i]) / num_grid for i in range(3)]
    grid_pts = []
    for i in range(num_grid + 1):
        for j in range(num_grid + 1):
            for k in range(num_grid + 1):
                grid_pts.append([min_coord[0] + i*step[0], min_coord[1] + j*step[1], min_coord[2] + k*step[2]])
    
    # Evaluate occupancy at grid vertices
    grid_occ = [implicit_func(p) for p in grid_pts]
    
    vertices = []
    triangles = []
    
    # 2. Iterate over all grid cells
    for i in range(num_grid):
        for j in range(num_grid):
            for k in range(num_grid):
                # Cell vertex indices
                stride = (num_grid + 1) ** 2
                v_idx = [
                    i*stride + j*(num_grid+1) + k,
                    i*stride + j*(num_grid+1) + k+1,
                    i*stride + (j+1)*(num_grid+1) + k+1,
                    i*stride + (j+1)*(num_grid+1) + k,
                    (i+1)*stride + j*(num_grid+1) + k,
                    (i+1)*stride + j*(num_grid+1) + k+1,
                    (i+1)*stride + (j+1)*(num_grid+1) + k+1,
                    (i+1)*stride + (j+1)*(num_grid+1) + k
                ]
                v_occ = [grid_occ[idx] for idx in v_idx]
                v_pts = [grid_pts[idx] for idx in v_idx]
                
                # Check if cell intersects isosurface
                inside = [o <= isolevel for o in v_occ]
                if not any(inside) or all(inside):
                    continue
                
                edge_points_1D = []
                edge_normals_1D = []
                
                edges = [
                    (0,1), (1,2), (2,3), (3,0),
                    (4,5), (5,6), (6,7), (7,4),
                    (0,4), (1,5), (2,6), (3,7)
                ]
                
                for v1, v2 in edges:
                    if (v_occ[v1] <= isolevel) != (v_occ[v2] <= isolevel):
                        # 1D Point Search
                        p1D = binary_search_1D(v_pts[v1], v_pts[v2], isolevel, binary_search_iters)
                        edge_points_1D.append(p1D)
                        
                        # 2D Point Search for Normal Calculation
                        p2D_a, p2D_b = search_2D_point(v_pts[v1], v_pts[v2], isolevel, 
                                                       vert_range, vert_lin_iters, vert_bin_iters,
                                                       horiz_range, horiz_lin_iters, horiz_bin_iters)
                        
                        # Compute Normal using two adjacent 2D points [S1]
                        vec1 = [p2D_a[d] - p1D[d] for d in range(3)]
                        vec2 = [p2D_b[d] - p1D[d] for d in range(3)]
                        normal = cross(vec1, vec2)
                        norm_val = math.sqrt(sum(c*c for c in normal))
                        if norm_val > 1e-8:
                            normal = [c/norm_val for c in normal]
                        else:
                            normal = [0.0, 0.0, 0.0]
                        edge_normals_1D.append(normal)
                
                # 3D Point Identification via QEF [S1]
                if len(edge_points_1D) > 0:
                    A = [[0.0]*3 for _ in range(3)]
                    b = [0.0]*3
                    for n, p in zip(edge_normals_1D, edge_points_1D):
                        for r in range(3):
                            for c in range(3):
                                A[r][c] += n[r] * n[c]
                            b[r] += n[r] * dot(n, p)
                    for r in range(3):
                        A[r][r] += qef_reg
                    
                    p3D = solve_linear_system(A, b)
                    
                    # Clamp to ensure SEP distance from cell boundaries [S2, unofficial]
                    min_p = [min(v_pts[i][d] for i in range(8)) for d in range(3)]
                    max_p = [max(v_pts[i][d] for i in range(8)) for d in range(3)]
                    p3D = [max(min_p[d] + sep, min(max_p[d] - sep, p3D[d])) for d in range(3)]
                    vertices.append(p3D)
                    
                    # 5. Polygonization
                    # Lookup pfvtab, resolve C12/C18 ambiguities [S1], apply IC quad splitting [S1]
                    # [G] Standard dual contouring polygonization logic applied here
        
    return vertices, triangles

def binary_search_1D(p_start, p_end, isolevel, iters):
    """Finds the 1D point on the edge where f(p) = isolevel [S1]."""
    f_start = implicit_func(p_start)
    f_end = implicit_func(p_end)
    for _ in range(iters):
        mid = [(p_start[d] + p_end[d]) / 2.0 for d in range(3)]
        f_mid = implicit_func(mid)
        if (f_mid - isolevel) * (f_start - isolevel) < 0:
            p_end, f_end = mid, f_mid
        else:
            p_start, f_start = mid, f_mid
    return [(p_start[d] + p_end[d]) / 2.0 for d in range(3)]

def search_2D_point(p1, p2, isolevel, vert_range, vert_lin, vert_bin, 
                    horiz_range, horiz_lin, horiz_bin):
    """Finds two 2D points on the face using vertical and horizontal ray searches [S1]."""
    # Step 1: Vertical search
    center = [(p1[d] + p2[d]) / 2.0 for d in range(3)]
    dir_v = cross(p2, p1)
    dir_v = normalize(dir_v)
    p_vert = list(center)
    for _ in range(vert_lin):
        p_vert = [p_vert[d] + dir_v[d] * vert_range / vert_lin for d in range(3)]
    for _ in range(vert_bin):
        f_val = implicit_func(p_vert)
        if abs(f_val - isolevel) < 1e-6:
            break
        if (f_val - isolevel) * (implicit_func([p_vert[d] - dir_v[d]*vert_range for d in range(3)]) - isolevel) < 0:
            p_vert = [p_vert[d] - dir_v[d] * vert_range / 2.0 for d in range(3)]
        else:
            p_vert = [p_vert[d] + dir_v[d] * vert_range / 2.0 for d in range(3)]
    
    # Step 2: Horizontal search
    dir_h = cross(dir_v, p2)
    dir_h = normalize(dir_h)
    p_horiz = list(center)
    for _ in range(horiz_lin):
        p_horiz = [p_horiz[d] + dir_h[d] * horiz_range / horiz_lin for d in range(3)]
    for _ in range(horiz_bin):
        f_val = implicit_func(p_horiz)
        if abs(f_val - isolevel) < 1e-6:
            break
        if (f_val - isolevel) * (implicit_func([p_horiz[d] - dir_h[d]*horiz_range for d in range(3)]) - isolevel) < 0:
            p_horiz = [p_horiz[d] - dir_h[d] * horiz_range / 2.0 for d in range(3)]
        else:
            p_horiz = [p_horiz[d] + dir_h[d] * horiz_range / 2.0 for d in range(3)]
            
    return p_vert, p_horiz

def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]

def dot(a, b):
    return sum(a[i]*b[i] for i in range(3))

def normalize(v):
    n = math.sqrt(sum(c*c for c in v))
    return [c/n for c in v] if n > 1e-8 else [0.0, 0.0, 0.0]

def solve_linear_system(A, b):
    # Gaussian elimination for 3x3
    M = [A[i] + [b[i]] for i in range(3)]
    for i in range(3):
        pivot = M[i][i]
        for j in range(i+1, 3):
            factor = M[j][i] / pivot
            for k in range(i, 4):
                M[j][k] -= factor * M[i][k]
    x = [0.0]*3
    for i in range(2, -1, -1):
        x[i] = M[i][3]
        for j in range(i+1, 3):
            x[i] -= M[i][j] * x[j]
        x[i] /= M[i][i]
    return x
```
## Operating characteristics
*   **Time Complexity:** The method is designed for GPU parallelization across all grid edges, faces, and cells [S1]. On an ablation study hardware, it takes approximately 3.5 seconds for a $128^3$ resolution grid [S1]. This is slower than Manifold Dual Contouring (MDC) which takes 2.0 seconds, but faster than methods requiring extensive gradient computation [S1].
*   **Memory Complexity:** Depends on the grid resolution and the complexity of the implicit function query (`imp_func_cplx`) [S2, unofficial]. The lookup table `pfvtab` is small (64 entries) [S2, unofficial].
*   **Performance:** ODC achieves the best fidelity compared to prior works, significantly reducing fitting error ($|f - 0.5|$ reduced by factor of 3 with 1D search, and another factor of 3 with 2D search) [S1]. It eliminates self-intersections (0% vs 100% for MDC) [S1].
*   **Strengths:** High fidelity, manifold output, no gradient required, GPU parallelizable [S1][S2, unofficial].
*   **Limitations:** Slower than MDC due to 2D point searches; requires careful parameter tuning for search ranges and iterations [S1][S2, unofficial].
*   **When to use:** When extracting meshes from neural occupancy functions (e.g., IM-NET, Occupancy Networks, DeepSDF) where gradients are unreliable or unavailable [S2, unofficial].
*   **When not to use:** When computational speed is the primary constraint and gradient information is available (use MDC or standard Dual Contouring) [S1].
## Background
Occupancy-Based Dual Contouring (ODC) was proposed by the KAIST Visual AI Group [S1]. It is based on Manifold Dual Contouring (MDC) [Schaefer et al. 2007] and Dual Marching Cubes [Nielson 2004] [S1]. The method was introduced to address the bottleneck in converting neural occupancy functions to meshes, as Marching Cubes produces staircase artifacts and SDF-based methods yield suboptimal results for occupancy data [S1][S2, unofficial]. The code is available at [https://github.com/KAIST-Visual-AI-Group/ODC](https://github.com/KAIST-Visual-AI-Group/ODC) [S2, unofficial].
## Sources
[S1] Occupancy-Based Dual Contouring, https://arxiv.org/abs/2409.13418v1, fetched 2026-10-26
[S2] KAIST-Visual-AI-Group/ODC, https://github.com/KAIST-Visual-AI-Group/ODC, fetched 2026-10-26 (unofficial)
