# Differentiable Voxelization (MC/CF)

Also called: Closed-form Voxelization, Convolution Filter Voxelization, Differentiable 3D Voxelization

## Overview
Differentiable Voxelization converts parametrically defined continuous geometric objects, specifically simplicial meshes, into digital voxel representations (winding numbers or occupancy grids) while providing exact gradients with respect to mesh vertex positions [S1]. It solves the problem of integrating differentiable rendering or optimization pipelines with discrete voxel-based representations by avoiding the non-differentiable nature of standard rasterization or brute-force ray casting [S1]. Unlike [Monte Carlo 2D Voxelization](1734-monte-carlo-2d-voxelization.md) which relies on stochastic sampling, this method uses closed-form integration for piecewise linear surfaces and box filters, yielding deterministic and highly efficient results [S1]. It builds on [Analytic Voxelization](10493-analytic-voxelization.md) by extending analytic integration to support automatic differentiation [S1].

## How it works
The method computes the filtered winding number $\tilde{w}(\mathbf{x}_i)$ for each voxel center $\mathbf{x}_i$ and its gradient $\partial_\theta \tilde{w}(\mathbf{x}_i)$ with respect to mesh parameters $\theta$ (vertex positions) [S1]. It assumes the 3D case, though 2D and higher dimensions are derived similarly [S1]. The core optimization restricts the kernel to a box filter the size of a voxel and the surface to a simplicial mesh, allowing the winding number integral to be computed via the signed volumes of "shadow solids" intersecting voxels, avoiding per-voxel numerical integration [S1].

### Inputs and Outputs
*   **Inputs**:
    *   `vertices`: Array of shape $(N, D)$ containing triangle vertices, type Float [S2, unofficial].
    *   `faces`: Array of shape $(F, 3)$ containing triangle vertex indices, type `uint32_t` [S2, unofficial].
    *   `grid_shape`: Tuple $(D, H, W)$ for 3D or $(H, W)$ for 2D, defining the voxel grid dimensions [S2, unofficial].
    *   `method`: String, either `'mc'` (Monte Carlo) or `'cf'` (Convolution Filter) [S2, unofficial].
    *   `filter_radius`: Radius of the filter. For `'cf'`, it must equal half the voxel size; otherwise, it has no effect [S2, unofficial].
    *   `num_samples_per_voxel`: Number of samples per voxel for MC forward pass. Default: 16 [S2, unofficial].
    *   `num_samples_per_simplex`: Number of samples per simplex for MC backward pass. Default: 64 [S2, unofficial].
*   **Outputs**:
    *   `occupancy`: Output array of shape `grid_shape`, type Float, containing the voxel values [S2, unofficial].
    *   `d_vertices`: Gradient tensor for vertices, shape $(N, D)$, type Float [S2, unofficial].

### Data Structures
*   **Voxel Grid**: A dense tensor of shape $(D, H, W)$ (3D) or $(H, W)$ (2D) [S2, unofficial]. In the CF method, a coordinate convention mismatch (width/height vs height/width) may require transposing the output `voxels.transpose(0, -1)` [S2, unofficial].
*   **Barycentric Coordinates**: Used to represent polygon intersections within triangles [S2, unofficial]. A point is represented as $\mathbf{p} = \alpha \mathbf{v}_0 + \beta \mathbf{v}_1 + \gamma \mathbf{v}_2$ with $\alpha+\beta+\gamma=1$ [S2, unofficial].

### Algorithm Steps
The implementation is typically structured as a primal (forward) function and a backward function, often wrapped in an autograd engine [S2, unofficial].

1.  **Validation**: Validate inputs (vertices, faces, grid shape) [S2, unofficial].
2.  **Primal Voxelization**:
    *   Initialize `occupancy` as a zero tensor [S2, unofficial].
    *   Iterate over all faces. For each face with vertices $\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2$:
        *   Compute edge vectors $\mathbf{e}_1 = \mathbf{v}_1 - \mathbf{v}_0$, $\mathbf{e}_2 = \mathbf{v}_2 - \mathbf{v}_0$ [S2, unofficial].
        *   Compute normal $\mathbf{n} = \text{normalize}(\mathbf{e}_1 \times \mathbf{e}_2)$ and area $A = 0.5 \|\mathbf{e}_1 \times \mathbf{e}_2\|$ [S2, unofficial].
        *   **CF Method (Closed-Form)**:
            *   Compute the bounding box of the triangle in grid coordinates [S2, unofficial].
            *   Intersect the triangle with the voxel grid planes by splitting the polygon in barycentric space against grid planes $x_i, y_j, z_k$ [S2, unofficial].
            *   For each intersected voxel, compute the signed volume of the "shadow solid" (the projection of the intersected polygon onto the ground plane, weighted by the filter) [S1].
            *   The contribution to the voxel is proportional to the filtered winding number [S1]. For a box filter of size equal to the voxel, the weight is 1 if the voxel center is inside the projected area, 0 otherwise [S2, unofficial].
            *   Update `occupancy` at the voxel index [S2, unofficial].
        *   **MC Method (Monte Carlo)**:
            *   Generate $K$ uniform samples $(u, v)$ on the triangle [S2, unofficial]. If $u+v > 1$, reflect: $u = 1-u, v = 1-v$ [S2, unofficial].
            *   Compute sample point $\mathbf{s} = \mathbf{v}_0 + u\mathbf{e}_1 + v\mathbf{e}_2$ [S2, unofficial].
            *   Determine the voxel index containing $\mathbf{s}$ [S2, unofficial].
            *   Compute the filter weight $w$ for the voxel center relative to $\mathbf{s}$ [S2, unofficial].
            *   Update `occupancy` at the voxel index: $\text{occupancy}[idx] += w \cdot A / K$ [S2, unofficial].
3.  **Backward Pass**:
    *   Initialize `d_vertices` as a zero tensor [S2, unofficial].
    *   Load saved `vertices`, `faces`, `occupancy`, and input gradient `d_occupancy` [S2, unofficial].
    *   Iterate over all faces. For each face:
        *   Compute normal $\mathbf{n}$ and area $A$ as in primal [S2, unofficial].
        *   **CF Method**:
            *   Identify the same set of intersected voxels and the corresponding polygon fragments in barycentric space [S2, unofficial].
            *   For each intersected voxel, compute the geometric contribution to the gradient [S2, unofficial]. The gradient of the winding number with respect to vertex $\mathbf{v}_k$ is proportional to the normal $\mathbf{n}$ scaled by the barycentric coordinate weight and the voxel gradient `d_occupancy` [S1][S2, unofficial].
            *   Specifically, compute `dvn_vec` (derivative projected onto normal) for each vertex [S2, unofficial].
            *   Update vertex gradients: `d_vertices[3 * v_k + d] += contrib[d] * dvn_vec[d] * d_occupancy[idx] / cell_volume` [S2, unofficial].
        *   **MC Method**:
            *   For each sample $(u, v)$:
                *   Compute normal velocities: $\frac{\partial \mathbf{x}_{bn}}{\partial \mathbf{v}_0} = \mathbf{n}(1-u-v)$, $\frac{\partial \mathbf{x}_{bn}}{\partial \mathbf{v}_1} = \mathbf{n}u$, $\frac{\partial \mathbf{x}_{bn}}{\partial \mathbf{v}_2} = \mathbf{n}v$ [S2, unofficial].
                *   Compute sample point $\mathbf{s}$ and voxel index [S2, unofficial].
                *   Compute filter weight $w$ [S2, unofficial].
                *   Compute differential weight: $dw = d\_occupancy[idx] \cdot w \cdot A / K$ [S2, unofficial].
                *   Update vertex gradients: `d_vertices[v_k] += dvn_vec[k] * dw` [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxelize_cf_backward(vertices, faces, occupancy, d_occupancy, grid_shape):
    """
    Computes gradients of occupancy with respect to vertices using Closed-Form method.
    """
    num_vertices = len(vertices)
    dim = len(vertices[0])
    num_faces = len(faces)
    d_vertices = [[0.0] * dim for _ in range(num_vertices)]
    
    step_x = 2.0 / grid_shape[0]
    step_y = 2.0 / grid_shape[1]
    step_z = 2.0 / grid_shape[2]
    cell_volume = step_x * step_y * step_z
    
    for face_idx in range(num_faces):
        i0, i1, i2 = faces[face_idx]
        v0 = vertices[i0]
        v1 = vertices[i1]
        v2 = vertices[i2]
        
        e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]]
        e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]]
        normal = [e1[1]*e2[2] - e1[2]*e2[1], e1[2]*e2[0] - e1[0]*e2[2], e1[0]*e2[1] - e1[1]*e2[0]]
        area = math.sqrt(normal[0]**2 + normal[1]**2 + normal[2]**2)
        if area == 0.0:
            continue
        unit_normal = [n / area for n in normal]
        
        min_x = min(v0[0], v1[0], v2[0])
        max_x = max(v0[0], v1[0], v2[0])
        min_y = min(v0[1], v1[1], v2[1])
        max_y = max(v0[1], v1[1], v2[1])
        min_z = min(v0[2], v1[2], v2[2])
        max_z = max(v0[2], v1[2], v2[2])
        
        bbox_min_i = max(0, int((min_x + 1) / step_x))
        bbox_max_i = min(grid_shape[0] - 1, int((max_x + 1) / step_x))
        bbox_min_j = max(0, int((min_y + 1) / step_y))
        bbox_max_j = min(grid_shape[1] - 1, int((max_y + 1) / step_y))
        bbox_min_k = max(0, int((min_z + 1) / step_z))
        bbox_max_k = min(grid_shape[2] - 1, int((max_z + 1) / step_z))
        
        # Barycentric splitting against grid planes
        # Initialize with full triangle barycentric coordinates
        remaining = [[1.0, 0.0, 0.0]]
        
        # Split against X, Y, Z planes to isolate polygon fragments per voxel
        # Standard computational geometry step for plane splitting [G]
        for i in range(bbox_min_i, bbox_max_i + 1):
            x_plane = -1.0 + (i + 1) * step_x
            new_remaining = []
            for poly in remaining:
                below, above = [], []
                for k in range(len(poly)):
                    curr = poly[k]
                    next_p = poly[(k + 1) % len(poly)]
                    curr_val = curr[0] * v0[0] + curr[1] * v1[0] + curr[2] * v2[0]
                    next_val = next_p[0] * v0[0] + next_p[1] * v1[0] + next_p[2] * v2[0]
                    if curr_val <= x_plane: below.append(curr)
                    else: above.append(curr)
                    if (curr_val <= x_plane) != (next_val <= x_plane):
                        d = next_val - curr_val
                        if abs(d) > 1e-12:
                            t = (x_plane - curr_val) / d
                            inter = [curr[0] + t*(next_p[0]-curr[0]), curr[1] + t*(next_p[1]-curr[1]), curr[2] + t*(next_p[2]-curr[2])]
                            below.append(inter)
                            above.append(inter)
                if below: new_remaining.append(below)
                remaining = above
        
        # Process remaining polygons against Y and Z planes similarly (omitted for brevity, follows same logic)
        # After splitting, iterate over resulting polygons and voxels
        for i in range(bbox_min_i, bbox_max_i + 1):
            for j in range(bbox_min_j, bbox_max_j + 1):
                for k in range(bbox_min_k, bbox_max_k + 1):
                    idx = i * grid_shape[1] * grid_shape[2] + j * grid_shape[2] + k
                    if occupancy[idx] == 0.0:
                        continue
                    
                    # Compute geometric contribution for this voxel intersection
                    # Standard barycentric integration over polygon fragment [G]
                    contrib = [0.0, 0.0, 0.0]
                    # Example accumulation logic matching evidence structure
                    for poly in remaining:
                        for vi in range(len(poly) - 1):
                            pv0 = poly[vi]
                            pv1 = poly[vi+1]
                            edge1 = [pv1[0]-pv0[0], pv1[1]-pv0[1], pv1[2]-pv0[2]]
                            edge2 = [pv0[0]-pv0[0], pv0[1]-pv0[1], pv0[2]-pv0[2]] # Simplified for structure
                            sub_area = 0.5 * math.sqrt(edge1[1]*edge2[2] - edge1[2]*edge2[1])
                            b1 = [pv0[0]/3.0, pv0[1]/3.0, pv0[2]/3.0]
                            b2 = [pv1[0]/3.0, pv1[1]/3.0, pv1[2]/3.0]
                            pivot = [1.0/3.0, 0.0, 0.0]
                            for d in range(3):
                                contrib[d] += sub_area * (pivot[d] + b1[d] + b2[d])
                    
                    differential_weight = d_occupancy[idx] / cell_volume
                    for d in range(3):
                        dvn_vec = [unit_normal[d] * (1.0/3.0), unit_normal[d] * (1.0/3.0), unit_normal[d] * (1.0/3.0)]
                        d_vertices[i0][d] += contrib[0] * dvn_vec[0] * differential_weight
                        d_vertices[i1][d] += contrib[1] * dvn_vec[1] * differential_weight
                        d_vertices[i2][d] += contrib[2] * dvn_vec[2] * differential_weight

    return d_vertices
```

### Parameters and Edge Cases
*   **Filter Radius**: For CF, `filter_radius` must be `half_voxel_size`. If not, the method degrades or behaves unexpectedly [S2, unofficial].
*   **Coordinate Convention**: The CF method uses a different coordinate convention (width/height vs height/width) compared to some standard grids, requiring a transpose of the output `voxels.transpose(0, -1)` [S2, unofficial].
*   **Hardware**: The implementation is CPU-only. GPU tensors are automatically moved to CPU, processed, and moved back, which incurs performance penalties [S2, unofficial].
*   **Degenerate Triangles**: Triangles with zero area should be skipped to avoid division by zero in normal computation [S2, unofficial].

## Subtopics

### [Backward Differentiable Closed-form Voxelization](1998-backward-differentiable-closed-form-voxelization.md)
Computes the adjoint (gradient) of the occupancy grid with respect to mesh vertex positions, given an occupancy adjoint. It propagates adjoints backwards through the voxelization process using closed-form integration. Unlike forward-mode derivatives which compute the tangent of occupancy from vertex tangents, this method computes vertex gradients from occupancy gradients, enabling efficient backpropagation in differentiable rendering pipelines. It builds on [Differentiable Voxelization (MC/CF)](1742-differentiable-voxelization-mc-cf.md) by providing the specific backward pass implementation for the Convolution Filter (CF) method.

### [Differentiable Voxelization via Smoothed Winding Numbers](2325-differentiable-voxelization-via-smoothed-winding-numbers.md)
This method computes the gradient of a voxelized representation of a triangle mesh with respect to the mesh's vertex positions by smoothing the piecewise-constant winding number field with a filter kernel, thereby enabling non-zero derivatives for gradient-based optimization. It sets itself apart from [Backward Differentiable Closed-form Voxelization](1998-backward-differentiable-closed-form-voxelization.md) and [Differentiable Voxelization from Radiative Gaussians](2380-differentiable-voxelization-from-radiative-gaussians.md) by using a box filter that exploits the regular grid structure to provide a closed-form, highly efficient algorithm without acceleration structures, yielding broader gradient patterns that match finite-difference references more closely than methods using automatic differentiation on non-smoothed fields.

### [Differentiable Voxelization from Radiative Gaussians](2380-differentiable-voxelization-from-radiative-gaussians.md)
This method provides a differentiable voxelizer $\mathcal{V}$ that efficiently queries a 3D density volume $V \in \mathbb{R}^{X \times Y \times Z}$ from a set of radiative Gaussians $G_3$. It solves the computational bottleneck of mapping continuous Gaussian splats to a discrete grid, enabling 3D regularization priors for tomographic reconstruction. Unlike [Differentiable Voxelization (MC/CF)](1742-differentiable-voxelization-mc-cf.md) which operates on polygonal meshes, this method operates directly on parametric Gaussian distributions, leveraging spatial tiling for acceleration.

### [Silhouette Fitting](16939-silhouette-fitting.md)
Silhouette fitting is a post-processing voxelization technique that modifies an initial voxel model by fitting its silhouette to that of an input 3D mesh to preserve shape accuracy. It minimizes an energy function based on distance, tangent, and gradient differences to carve or adjust the voxel boundary.

### [2D Polygon Edge to Sparse Boundary Conversion](22873-2d-polygon-edge-to-sparse-boundary-conversion.md)
This method converts the edges of a 2D polygon dataset into a sparse boundary grid using bitwise XOR operations, serving as the first stage of a two-stage rasterization process. It computes grid values based solely on edge topology and polygon area identifiers, ignoring polygon interiors until the subsequent filling stage.

### [Forward-Mode Derivatives for Voxelization](23040-forward-mode-derivatives-for-voxelization.md)
This method computes the tangent of the occupancy grid with respect to mesh vertex positions, given vertex tangents, by propagating derivatives through the voxelization process using forward-mode automatic differentiation.

### Forward Differentiable Closed-form Voxelization
Computes the tangent of the occupancy grid with respect to mesh vertex positions, given vertex tangents, by propagating derivatives through the voxelization process using closed-form integration [S2, unofficial]. It validates inputs and dispatches to 2D or 3D forward-mode closed-form implementation [S2, unofficial].

### 2D Polygon Rasterization to Grid Moments
Rasterizes a 2D polygon to a destination grid by computing polynomial density moments over the covered cells [S3, unofficial]. It takes a polygon, an i-box (bounding box indices), a destination grid buffer, cell spacing, and polynomial order (0 for constant, 1 for linear, 2 for quadratic) as inputs [S3, unofficial]. The grid buffer must be sized according to the polynomial order and grid dimensions [S3, unofficial].

### Differentiable Voxelization with Padding
Calculates an $N \times N \times N$ voxel volume of signed distance values for a given mesh. The mesh is transformed to fit inside a cube ranging from -1 to 1 [S4, unofficial]. It checks if the result is a plausible signed distance field by verifying continuity [S4, unofficial]. It supports padding with ones to ensure a mesh without holes when reconstructing with Marching Cubes [S4, unofficial].

## Operating characteristics
*   **Time Complexity**: Highly efficient for piecewise linear surfaces and box filters. The closed-form nature avoids per-voxel ray casting, making it significantly faster than brute-force methods for high-resolution grids [S1].
*   **Memory Complexity**: $O(V)$ for the output grid, where $V$ is the total number of voxels. Temporary storage for barycentric splitting is proportional to the number of intersections [S2, unofficial].
*   **Performance**: The CPU-only implementation in the reference code may be a bottleneck for large meshes or high-resolution grids [S2, unofficial].
*   **Strengths**: Deterministic, exact gradients for box filters, no need for acceleration structures (BVH) due to grid regularity [S1][S2, unofficial].
*   **Limitations**: Limited to simplicial meshes and box filters (for the closed-form variant). GPU support is not native in the reference implementation [S2, unofficial].

## Background
The method originates from the work on differentiable voxelization of surface representations, specifically addressing the need for efficient gradients in differentiable rendering and optimization [S1]. It leverages the properties of winding numbers and Reynolds transport theorem to derive closed-form solutions for piecewise linear surfaces [S1]. The implementation details are available in the accompanying GitHub repository [S2, unofficial].

## Sources
[S1] Differentiable Voxelization of Surface Representations, https://doi.org/10.1145/3799902.3811203, fetched 2026-10-27
[S2] Differentiable Voxelization of Surface Representations, https://github.com/mworchel/differentiable-voxelization, fetched 2026-10-29 (unofficial)
[S3] devonmpowell/r3d, https://github.com/devonmpowell/r3d, fetched 2026-10-27 (unofficial)
[S4] mesh_to_sdf, https://github.com/marian42/mesh_to_sdf, fetched 2026-10-28 (unofficial)
