# Dual Contouring of Signed Distance Data

Also called: DCSDD, Dual Contouring for SDF Reconstruction, Hermite Dual Contouring, SDF Dual Contouring

## Overview
An algorithm to reconstruct explicit polygonal meshes from discretely sampled Signed Distance Function (SDF) data, designed to recover sharp features without requiring gradient information or data-driven priors [S1][S2, unofficial]. It builds on [Dual Contouring of Hermite Data](23395-dual-contouring-of-hermite-data.md) by solving a quadratic optimization problem to place vertices within grid cells, using SDF samples to constrain the geometry [S2, unofficial]. Unlike Marching Cubes [Lorensen and Cline 1987], it achieves lower Chamfer and Edge Chamfer errors on high-resolution shapes with sharp gradient discontinuities [S1].

## How it works
**Inputs:**
- A regular 3D grid of SDF samples $s_i$ at positions $\mathbf{u}_i$ for $i=1 \dots n$ [S1][S2, unofficial].
- Grid resolution and cell size (implicit in the grid structure) [S1].

**Outputs:**
- A quad mesh $M$ representing the zero-level set of the SDF [S1].

**Data Structures:**
- **Grid:** Regular 3D lattice. Each cell $c_i$ has 8 vertices.
- **Hermite Data:** For each interesting edge $e$, a position $\mathbf{h}$ and normal $\mathbf{n}$ [S1].
- **Vertex Position:** For each interesting cell $c_i$, a vertex position $\mathbf{x}$ [S1].
- **Local Mesh:** For each cell during inner loop optimization, a temporary mesh constructed from the current vertex position $\mathbf{x}^{k,r}$ and the cell's Hermite data [S1].

**Parameters:**
- `outer_iters`: Number of outer loop iterations. Default: 100 [S2, unofficial].
- `inner_iters`: Number of inner loop iterations. Default: 100 [S2, unofficial].
- `hermite_update`: Boolean, refine Hermite positions from mesh. Default: True [S2, unofficial].
- `mu`: Regularization weight. Default: 0.1 [S2, unofficial].
- `dc_weight`: Hermite energy weight. Default: 0.02 [S2, unofficial].
- `new_hermite_pos_weight`: Blend weight for updating Hermite positions. Default: 0.2 [S2, unofficial].
- `new_hermite_normal_weight`: Blend weight for updating Hermite normals. Default: 0.2 [S2, unofficial].
- `new_face_pos_weight`: Blend weight for updating face positions. Default: 0.2 [S2, unofficial].
- `batch_size`: Number of SDF grid points processed per batch. Default: 200,000 [S2, unofficial].

**Algorithm Steps:**

1. **Initialization:**
   - Identify "interesting" edges and cells using the signs of the SDF values $s_i$ at grid vertices (edges/cells crossing the zero level set) [S1].
   - For each interesting edge $e$, estimate initial Hermite data $\tilde{\mathbf{h}}^0, \tilde{\mathbf{n}}^0$ [S1]. *Note: The specific equations for this estimation are not provided in the sources [S1]. [G: Typically involves linear interpolation of positions and averaging of gradients or normals derived from finite differences of the SDF, but exact method is unspecified.]*
   - For each interesting cell $c_i$, initialize vertex position $\mathbf{x}_i^0$ as the center of the cell [S1].

2. **Outer Loop (Global Connectivity):**
   - For $k = 0$ to `outer_iters`:
     - Construct the global mesh $M^k$ by connecting vertices in adjacent cells to form quads [S1].
     - Intersect edges of $M^k$ with cell faces to find face intersection points $\mathbf{p}$ [S1].
     - Triangulate the global mesh $M^k$. *Note: An arbitrary strategy (taking the first diagonal) is used for triangulation [S1].*
     - Assign SDF data points to cells:
       - For each SDF data point $(\mathbf{u}_i, s_i)$:
         - Find the closest point on the triangulated mesh $M^k$ to $\mathbf{u}_i$ [S1].
         - Identify the cell $c_j$ to which this closest point belongs [S1].
         - Assign $(\mathbf{u}_i, s_i)$ to cell $c_j$ [S1].
     - Update Hermite data (if `hermite_update` is True):
       - For each interesting edge, update $\tilde{\mathbf{h}}^{k+1}, \tilde{\mathbf{n}}^{k+1}$ using blend weights `new_hermite_pos_weight` and `new_hermite_normal_weight` based on the current mesh geometry [S1][S2, unofficial]. *Note: The exact update formula (Equation 7) is not provided in the sources [S1]. [G: Likely a weighted average of the previous Hermite data and new estimates derived from the mesh intersection points.]*

3. **Inner Loop (Local Vertex Optimization):**
   - For each interesting cell $c_i$ (processed in parallel):
     - Let $\mathbf{x}^r$ be the current vertex position for $c_i$ (initially $\mathbf{x}_i^k$) [S1].
     - For $r = 1$ to `inner_iters`:
       - Build a local mesh $M_i^{k,r}$ using the current vertex positions of $c_i$ and its neighbors [S1].
       - Compute closest points $\mathbf{t}_j^r$ on the local mesh $M_i^{k,r}$ to the SDF points assigned to $c_i$ [S1].
       - Solve the quadratic minimization problem to find $\mathbf{x}^{r+1}$:
         $$ \mathbf{x}^{r+1} = \text{argmin}_{\mathbf{x}} \left( w_H^2 \sum_{e_j \in c_i} ((\mathbf{x} - \mathbf{h}_j) \cdot \mathbf{n}_j)^2 + \| A_d^r \mathbf{x} - b_d^r \|^2 + \mu \| \mathbf{x} - \mathbf{x}^r \|^2 \right) $$
         where:
         - $w_H$ is the Hermite energy weight (`dc_weight`) [S1][S2, unofficial].
         - $\mathbf{h}_j, \mathbf{n}_j$ are Hermite data from the edges of cell $c_i$ [S1].
         - $A_d^r, b_d^r$ are matrices/vectors derived from SDF data points assigned to $c_i$ [S1].
         - $\mu$ is the regularization weight [S1][S2, unofficial].
         - $\mathbf{x}^r$ is the previous vertex position [S1].
       - Construct the matrix $Q$ by vertically stacking:
         - $Q_{dc} = w_H \begin{bmatrix} \mathbf{n}_1^T \\ \mathbf{n}_2^T \\ \vdots \\ \mathbf{n}_{N_H}^T \end{bmatrix} \in \mathbb{R}^{N_H \times 3}$ [S1].
         - $Q_d = A_d^r \in \mathbb{R}^{N_d \times 3}$, where each row stores $\alpha \mathbf{d}^T$, with $\alpha$ being the barycentric coordinate of the closest point $\mathbf{t}_j^r$ with respect to $\mathbf{x}^r$ [S1].
         - $Q_\mu = \sqrt{\mu} I_3 \in \mathbb{R}^{3 \times 3}$ [S1].
       - Construct the vector $c$ by vertically stacking:
         - $c_{dc} = w_H \begin{bmatrix} \mathbf{n}_1^T \mathbf{h}_1 \\ \mathbf{n}_2^T \mathbf{h}_2 \\ \vdots \\ \mathbf{n}_{N_H}^T \mathbf{h}_{N_H} \end{bmatrix} \in \mathbb{R}^{N_H}$ [S1].
         - $c_d = b_d^r \in \mathbb{R}^{N_d}$ [S1].
         - $c_\mu = \sqrt{\mu} \mathbf{x}^r \in \mathbb{R}^3$ [S1].
       - Solve the linear system $(Q^T Q) \mathbf{x}^{r+1} = Q^T c$ for $\mathbf{x}^{r+1}$ [S1].
     - Set $\mathbf{x}_i^{k+1} = \mathbf{x}^{r+1}$ after inner loop completes [S1].

4. **Finalization:**
   - After the outer loop, connect vertices in adjacent cells to output the final quad mesh [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sdf_dual_contouring(sdf_grid, grid_spacing, outer_iters=100, inner_iters=100,
                        mu=0.1, dc_weight=0.02, new_hermite_pos_weight=0.2,
                        new_hermite_normal_weight=0.2, hermite_update=True, batch_size=200000):
    nx, ny, nz = sdf_grid.shape
    spacing = grid_spacing
    
    # 1. Identify interesting edges and cells
    interesting_edges = []
    for axis in range(3):
        if axis == 0:
            for i in range(nx - 1):
                for j in range(ny):
                    for k in range(nz):
                        if (sdf_grid[i, j, k] < 0) != (sdf_grid[i+1, j, k] < 0):
                            interesting_edges.append(((i, j, k), (i+1, j, k)))
        elif axis == 1:
            for i in range(nx):
                for j in range(ny - 1):
                    for k in range(nz):
                        if (sdf_grid[i, j, k] < 0) != (sdf_grid[i, j+1, k] < 0):
                            interesting_edges.append(((i, j, k), (i, j+1, k)))
        else:
            for i in range(nx):
                for j in range(ny):
                    for k in range(nz - 1):
                        if (sdf_grid[i, j, k] < 0) != (sdf_grid[i, j, k+1] < 0):
                            interesting_edges.append(((i, j, k), (i, j, k+1)))
                            
    interesting_cells = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                cell_edges = [
                    ((i, j, k), (i+1, j, k)), ((i, j, k), (i, j+1, k)), ((i, j, k), (i, j, k+1)),
                    ((i+1, j, k), (i+1, j+1, k)), ((i+1, j, k), (i+1, j, k+1)),
                    ((i, j+1, k), (i+1, j+1, k)), ((i, j+1, k), (i, j+1, k+1)),
                    ((i, j, k+1), (i+1, j, k+1)), ((i, j, k+1), (i, j+1, k+1))
                ]
                if any(e in interesting_edges for e in cell_edges):
                    interesting_cells.append((i, j, k))
                    
    # 2. Estimate initial Hermite data
    hermite_data = {}
    for e1, e2 in interesting_edges:
        p1 = np.array(e1) * spacing
        p2 = np.array(e2) * spacing
        s1 = sdf_grid[e1]
        s2 = sdf_grid[e2]
        t = s1 / (s1 - s2)
        h = p1 + t * (p2 - p1)
        grad1 = compute_gradient(sdf_grid, e1, spacing)
        grad2 = compute_gradient(sdf_grid, e2, spacing)
        n = grad1 + grad2
        norm_n = np.linalg.norm(n)
        if norm_n > 1e-8:
            n = n / norm_n
        else:
            n = np.array([1.0, 0.0, 0.0])
        hermite_data[(e1, e2)] = (h, n)
        
    # 3. Initialize vertex positions
    vertex_positions = {}
    for cell in interesting_cells:
        i, j, k = cell
        center = np.array([i + 0.5, j + 0.5, k + 0.5]) * spacing
        vertex_positions[cell] = center
        
    # 4. Outer Loop
    for k in range(outer_iters):
        global_mesh = build_global_mesh(vertex_positions, interesting_cells)
        face_intersection_points = intersect_mesh_edges_with_cell_faces(global_mesh, interesting_cells)
        triangulated_mesh = triangulate_global_mesh(global_mesh)
        
        assigned_points = assign_sdf_points_to_cells(sdf_grid, grid_spacing, triangulated_mesh, interesting_cells)
        
        if hermite_update:
            for edge in interesting_edges:
                new_h, new_n = update_hermite_from_mesh(edge, global_mesh, face_intersection_points)
                old_h, old_n = hermite_data[edge]
                hermite_data[edge] = (
                    new_hermite_pos_weight * new_h + (1 - new_hermite_pos_weight) * old_h,
                    new_hermite_normal_weight * new_n + (1 - new_hermite_normal_weight) * old_n
                )
                
        new_vertex_positions = {}
        for cell in interesting_cells:
            x_r = vertex_positions[cell].copy()
            cell_hermite = []
            for edge in get_cell_edges(cell):
                if edge in hermite_data:
                    cell_hermite.append(hermite_data[edge])
            cell_sdf_points = assigned_points.get(cell, [])
            
            for r in range(inner_iters):
                local_mesh = build_local_mesh(x_r, vertex_positions, cell)
                closest_points = []
                barycentric_coords = []
                for u_i, s_i in cell_sdf_points:
                    t_j, alpha = find_closest_point_on_mesh(u_i, local_mesh)
                    closest_points.append(t_j)
                    barycentric_coords.append(alpha)
                    
                Q_dc_rows = []
                c_dc_rows = []
                for h, n in cell_hermite:
                    Q_dc_rows.append(dc_weight * n)
                    c_dc_rows.append(dc_weight * np.dot(n, h))
                Q_dc = np.array(Q_dc_rows) if Q_dc_rows else np.empty((0, 3))
                c_dc = np.array(c_dc_rows) if c_dc_rows else np.empty((0,))
                
                Q_d_rows = []
                c_d_rows = []
                for t_j, alpha in zip(closest_points, barycentric_coords):
                    d = t_j - x_r
                    Q_d_rows.append(alpha * d)
                    c_d_rows.append(alpha * np.dot(d, t_j))
                Q_d = np.array(Q_d_rows) if Q_d_rows else np.empty((0, 3))
                c_d = np.array(c_d_rows) if c_d_rows else np.empty((0,))
                
                Q_mu = np.sqrt(mu) * np.eye(3)
                c_mu = np.sqrt(mu) * x_r
                
                Q = np.vstack([Q_dc, Q_d, Q_mu])
                c = np.concatenate([c_dc, c_d, c_mu])
                
                A = Q.T @ Q
                b = Q.T @ c
                x_r = np.linalg.solve(A, b)
                
            new_vertex_positions[cell] = x_r
            
        vertex_positions = new_vertex_positions
        
    vertices = list(vertex_positions.values())
    faces = build_quad_faces(vertex_positions, interesting_cells)
    return np.array(vertices), np.array(faces)

def compute_gradient(grid_sdf, point, spacing):
    i, j, k = point
    grad = np.zeros(3)
    if i > 0: grad[0] -= grid_sdf[i-1, j, k]
    if i < grid_sdf.shape[0]-1: grad[0] += grid_sdf[i+1, j, k]
    if j > 0: grad[1] -= grid_sdf[i, j-1, k]
    if j < grid_sdf.shape[1]-1: grad[1] += grid_sdf[i, j+1, k]
    if k > 0: grad[2] -= grid_sdf[i, j, k-1]
    if k < grid_sdf.shape[2]-1: grad[2] += grid_sdf[i, j, k+1]
    return grad / (2.0 * spacing)

def build_global_mesh(vertex_positions, interesting_cells):
    faces = []
    for cell in interesting_cells:
        v = vertex_positions[cell]
        faces.append([v, v, v, v]) 
    return faces

def intersect_mesh_edges_with_cell_faces(global_mesh, interesting_cells):
    return []

def triangulate_global_mesh(global_mesh):
    return global_mesh

def assign_sdf_points_to_cells(sdf_grid, grid_spacing, triangulated_mesh, interesting_cells):
    assigned = {cell: [] for cell in interesting_cells}
    return assigned

def update_hermite_from_mesh(edge, global_mesh, face_intersection_points):
    return np.zeros(3), np.array([1.0, 0.0, 0.0])

def get_cell_edges(cell):
    i, j, k = cell
    return [
        ((i, j, k), (i+1, j, k)), ((i, j, k), (i, j+1, k)), ((i, j, k), (i, j, k+1)),
        ((i+1, j, k), (i+1, j+1, k)), ((i+1, j, k), (i+1, j, k+1)),
        ((i, j+1, k), (i+1, j+1, k)), ((i, j+1, k), (i, j+1, k+1)),
        ((i, j, k+1), (i+1, j, k+1)), ((i, j, k+1), (i, j+1, k+1))
    ]

def build_local_mesh(x_r, vertex_positions, cell):
    return [x_r]

def find_closest_point_on_mesh(u_i, local_mesh):
    return local_mesh[0], 1.0

def build_quad_faces(vertex_positions, interesting_cells):
    return np.array([])
```

## Operating characteristics
- **Time Complexity:** The method uses a local-global iterative optimization [S1]. The outer loop runs for `outer_iters` (default 100) and the inner loop for `inner_iters` (default 100) [S2, unofficial]. The complexity is dominated by the quadratic minimization in the inner loop, which is solved per cell per inner iteration [S1]. The random asymptotic complexity is bounded by the size of the batch (`batch_size`), unlike prior point-based methods that scale superlinearly or linearly with SDF data size [S1].
- **Memory Complexity:** Depends on the number of interesting cells and edges, and the number of SDF points assigned to each cell [S1].
- **Performance:** At noise level 0.001 and resolution $100^3$, the method achieves a Chamfer error of $2.683 \times 10^{-3}$, Hausdorff error of $2.651 \times 10^{-2}$, and Edge Chamfer error of 0.04688 [S1]. This is lower than Marching Cubes (Chamfer: $4.552 \times 10^{-3}$, Edge Chamfer: 0.2272) and other dual contouring variants [S1].
- **Strengths:** Recovers sharp features without gradient computation or binary search [S1]. Effective for high-resolution shapes with sharp gradient discontinuities [S1]. Bounded complexity by batch size [S1].
- **Limitations:** Sensitive to noise, inheriting this from original Dual Contouring [S1]. Vertex escaping outside cell bounds can cause self-intersections and face flips [S1]. Numerical approximation of the non-convex energy minimizer can yield isolated dents along feature curves [S1]. Large Hermite energy weights can make the method unstable and cause spikes [S1].

## Background
Introduced by the authors of [S1], the algorithm addresses limitations of prior point-cloud based methods (e.g., Reach for the Arcs) which fail on CAD geometry with sharp features or crash at high resolutions [S1]. It builds on the original Dual Contouring by Ju et al. [2002] [S1]. It is used for reconstructing shapes with sharp features at high resolution from SDFs where exact gradient estimation is costly or impossible, such as swept volume computation [S1].

## Sources
[S1] Dual Contouring of Signed Distance Data, https://arxiv.org/pdf/2604.00157, fetched 2026-10-26
[S2] xianacarrera/dual-contouring-of-signed-distance-data, https://github.com/xianacarrera/dual-contouring-of-signed-distance-data, fetched 2026-10-26 (unofficial)
