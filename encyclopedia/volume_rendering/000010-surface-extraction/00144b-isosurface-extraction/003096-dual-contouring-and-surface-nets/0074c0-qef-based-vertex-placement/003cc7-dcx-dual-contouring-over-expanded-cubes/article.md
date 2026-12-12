# DCx (Dual Contouring over Expanded Cubes)
Also called: Dual Contouring over Expanded Cubes

## Overview
DCx is an isosurface extraction method designed to reconstruct zero-level sets from neural Unsigned Distance Functions (UDFs), addressing the fundamental lack of sign information that prevents standard Dual Contouring from operating directly on UDFs [S1]. Unlike its sibling [Dual Contouring](778-dual-contouring.md), which relies on sign changes to identify active cubes and connect vertices, DCx replaces sign-based detection with an optimization-based projection strategy and operates on 2x2x2 "expanded cubes" using a voxel-to-mesh (V2M) lookup table [S1]. This allows DCx to robustly handle sparse or irregular active cube distributions and reconstruct both manifold and non-manifold surfaces in a single-layer mesh, avoiding the double-layer entanglement and topological errors common in prior UDF extraction methods like [DCUDF](link) or [NDC](link) [S1].

## How it works
DCx extracts a mesh from a discretized UDF grid by identifying active regions through gradient-based projection and assembling triangles using a lookup table defined over 2x2x2 voxel blocks [S1].

### Inputs and Outputs
- **Input**: A neural Unsigned Distance Function (UDF) $u(\mathbf{x})$ evaluated on a regular 3D grid of resolution $N \times N \times N$ [S1].
- **Output**: A single-layer triangle mesh representing the zero-level set $\{ \mathbf{x} \mid u(\mathbf{x}) = 0 \}$ [S1].

### Data Structures
1. **Grid**: A 3D array storing UDF values $u_{ijk}$ for each voxel $(i,j,k)$ [G].
2. **Expanded Cube**: A 2x2x2 block of voxels. Adjacent expanded cubes overlap, sharing 2x2x1 voxels [S1].
3. **V2M Lookup Table**: A mapping from the binary configuration of 8 voxels (active/inactive) within an expanded cube to a set of mesh connectivity patterns (faces/edges) on the dual vertices corresponding to those voxels [S1].
4. **Active Cube Set**: A set of voxel indices identified as intersecting the zero-level set [G].

### Parameters
- **Threshold $\theta_0$**: Initial selection threshold. A voxel centroid is considered for projection if $u(\mathbf{p}) \le \theta_0$. Typical value: $\theta_0 = 1.5/N$ [S1].
- **Threshold $\theta_1$**: Supplementary sampling threshold. Used to identify under-sampled regions. Typical value: $\theta_1 = 0.5/N$ [S1].
- **Optimizer**: Vector Adam optimizer [S1].
  - Learning rate: 0.01 [S1].
  - Iterations: 200 [S1].

### Algorithm Steps

1. **Initial Sampling**:
   For each voxel centroid $\mathbf{p}_i$ in the grid, if $u(\mathbf{p}_i) \le \theta_0$, add $\mathbf{p}_i$ to the initial point set $P_{init}$ [S1].

2. **Direction-Constrained Optimization (Projection)**:
   For each point $\mathbf{p}_i \in P_{init}$, project it toward the zero-level set along its gradient direction $\nabla u(\mathbf{p}_i)$ to obtain $\mathbf{p}_i^{opt}$ [S1]. This is solved as a 1D line search:
   $$ \min_{s_i} u(\mathbf{p}_i + s_i \nabla u(\mathbf{p}_i)) $$
   where $s_i$ is a scalar optimization variable [S1]. The vector Adam optimizer is used to solve for $s_i$ [S1]. This direction constraint ensures stability and a more uniform distribution compared to the initial set [S1].

3. **Active Cube Identification**:
   A voxel is marked as **active** if the optimized point $\mathbf{p}_i^{opt}$ corresponding to its centroid lies within the voxel boundaries [S1]. This occupancy-based definition naturally confines vertices to local regions, eliminating the need for explicit clamping [S1].

4. **Supplementary Sampling (Optional but Recommended)**:
   To address holes in under-sampled boundary regions, perform additional sampling where $u(\mathbf{p}) < \theta_1$. Project these new points using the same direction-constrained optimization and add resulting active voxels to the set [S1].

5. **Thinning**:
   Remove redundant voxels to enforce unit thickness and resolve structural ambiguities, particularly for Case 8 configurations in the V2M table [S1].
   - **Condition 1 (Reconstruction Failure)**: Iterate over all expanded cubes classified as Case 8. If a voxel fails to meet the structural requirements for Case 8 validity, delete that voxel. Repeat until no voxels are removed [S1].
   - **Condition 2 (Redundant Non-Manifold)**: For every active cube and its 3x3x3 neighborhood, remove a redundant voxel if all edges connected to it are boundary edges and at least one endpoint is on a non-manifold edge. Repeat until no voxels are removed [S1].

6. **Meshing via V2M Lookup Table**:
   - Examine all 2x2x2 expanded cubes in the grid.
   - For each expanded cube, determine the binary configuration of its 8 constituent voxels (active/inactive).
   - Use the V2M Lookup Table to retrieve the corresponding mesh connectivity (triangles) for the dual vertices of the active voxels within that expanded cube [S1].
   - Aggregate case IDs of adjacent expanded cubes to achieve a polygonization criterion with an effective receptive field of 4x4x4, ensuring consistency across overlapping regions [S1].

7. **Post-Processing**:
   Refine the extracted mesh using an optimization procedure (e.g., from DCUDF) to decrease Chamfer Distance, if the input UDF is not ground-truth accurate [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dcx_extract_mesh(udf_grid, resolution_n):
    """
    udf_grid: 3D array of UDF values, shape (N, N, N)
    resolution_n: integer N
    Returns: list of triangles (indices of vertices)
    """
    dx = 1.0 / resolution_n  # Grid spacing assuming unit domain
    theta_0 = 1.5 * dx       # Scale threshold by grid spacing for robustness
    theta_1 = 0.5 * dx

    # 1. Initial Sampling
    initial_points = []
    for i in range(resolution_n):
        for j in range(resolution_n):
            for k in range(resolution_n):
                p = voxel_centroid(i, j, k, dx)
                if udf_grid[i, j, k] <= theta_0:
                    initial_points.append((p, (i, j, k)))

    # 2. Direction-Constrained Optimization
    optimized_points = []
    for p, idx in initial_points:
        grad = compute_gradient_at_point(udf_grid, p, dx)
        s_opt = optimize_scalar_line_search(p, grad, udf_grid, dx, max_iter=200, lr=0.01)
        p_opt = p + s_opt * grad
        optimized_points.append((p_opt, idx))

    # 3. Active Cube Identification
    active_voxels = set()
    for p_opt, idx in optimized_points:
        voxel_idx = point_to_voxel(p_opt, dx)
        if voxel_idx == idx:  # Point must remain within original voxel
            active_voxels.add(idx)

    # 4. Supplementary Sampling
    supplementary_points = []
    for i in range(resolution_n):
        for j in range(resolution_n):
            for k in range(resolution_n):
                p = voxel_centroid(i, j, k, dx)
                if udf_grid[i, j, k] < theta_1 and (i, j, k) not in active_voxels:
                    supplementary_points.append((p, (i, j, k)))

    for p, idx in supplementary_points:
        grad = compute_gradient_at_point(udf_grid, p, dx)
        s_opt = optimize_scalar_line_search(p, grad, udf_grid, dx, max_iter=200, lr=0.01)
        p_opt = p + s_opt * grad
        voxel_idx = point_to_voxel(p_opt, dx)
        if voxel_idx == idx:
            active_voxels.add(idx)

    # 5. Thinning
    active_voxels = thinning(active_voxels, resolution_n, dx)

    # 6. Meshing via V2M Lookup Table
    triangles = []
    vertex_map = {v: i for i, v in enumerate(active_voxels)}
    for i in range(resolution_n - 1):
        for j in range(resolution_n - 1):
            for k in range(resolution_n - 1):
                voxels_in_block = get_2x2x2_voxels(i, j, k, resolution_n)
                config = tuple(1 if v in active_voxels else 0 for v in voxels_in_block)
                # V2M lookup table maps config to list of triangle indices (voxel indices)
                block_triangles = v2m_lookup_table.get(config, [])
                for tri in block_triangles:
                    global_tri = []
                    for voxel_idx in tri:
                        if voxel_idx in active_voxels:
                            global_tri.append(vertex_map[voxel_idx])
                    triangles.append(global_tri)
    return triangles

def voxel_centroid(i, j, k, dx):
    return (i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx

def point_to_voxel(p, dx):
    i = int(p[0] / dx)
    j = int(p[1] / dx)
    k = int(p[2] / dx)
    # Clamp to grid bounds
    i = max(0, min(i, int(1.0/dx) - 1))
    j = max(0, min(j, int(1.0/dx) - 1))
    k = max(0, min(k, int(1.0/dx) - 1))
    return (i, j, k)

def compute_gradient_at_point(udf_grid, p, dx):
    # Central differences on grid
    def val(x, y, z):
        ix, iy, iz = point_to_voxel((x, y, z), dx)
        return udf_grid[ix, iy, iz]
    eps = dx * 0.5
    gx = (val(p[0]+eps, p[1], p[2]) - val(p[0]-eps, p[1], p[2])) / (2*eps)
    gy = (val(p[0], p[1]+eps, p[2]) - val(p[0], p[1]-eps, p[2])) / (2*eps)
    gz = (val(p[0], p[1], p[2]+eps) - val(p[0], p[1], p[2]-eps)) / (2*eps)
    return (gx, gy, gz)

def optimize_scalar_line_search(p, grad, udf_grid, dx, max_iter=200, lr=0.01):
    s = 0.0
    m_s = 0.0
    v_s = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for t in range(max_iter):
        current_p = (p[0] + s*grad[0], p[1] + s*grad[1], p[2] + s*grad[2])
        grad_u = compute_gradient_at_point(udf_grid, current_p, dx)
        ds_grad = grad_u[0]*grad[0] + grad_u[1]*grad[1] + grad_u[2]*grad[2]
        m_s = beta1 * m_s + (1 - beta1) * ds_grad
        v_s = beta2 * v_s + (1 - beta2) * ds_grad**2
        m_hat = m_s / (1 - beta1**(t + 1))
        v_hat = v_s / (1 - beta2**(t + 1))
        s -= lr * m_hat / (v_hat**0.5 + eps)
        if abs(ds_grad) < 1e-6:
            break
    return s

def get_2x2x2_voxels(i, j, k, resolution_n):
    return [
        (i, j, k), (i+1, j, k), (i, j+1, k), (i+1, j+1, k),
        (i, j, k+1), (i+1, j, k+1), (i, j+1, k+1), (i+1, j+1, k+1)
    ]

def thinning(active_voxels, resolution_n, dx):
    # Condition 1: Remove voxels violating Case 8 structural constraints
    # Condition 2: Remove redundant voxels on non-manifold edges
    # Sources do not provide the exact algorithmic steps for thinning.
    # Implementation requires checking local 3x3x3 neighborhoods and edge types.
    return active_voxels

# V2M Lookup Table: Maps 8-bit config tuple to list of triangle index tuples.
# Not given in the sources.
v2m_lookup_table = {} 
```

### Edge Cases and Pitfalls
- **Case 8 Structural Constraints**: Extraneous voxels violating Case 8 structural conditions lead to incorrect surface formation, discontinuities, or partial reconstruction failure. This is handled by Condition 1 in the thinning step [S1].
- **Excessive Non-Manifold Structures**: Erroneously activated non-surface voxels create superfluous non-manifold features. Condition 2 in thinning removes redundant voxels where all connected edges are boundary edges and at least one endpoint is on a non-manifold edge [S1].
- **High-Curvature Regions**: High-curvature features can cause topological artifacts due to ambiguity with non-manifold geometry. Increasing grid resolution significantly mitigates these errors without prohibitive overhead [S1].
- **Sparse Sampling**: Without supplementary sampling, noticeable holes appear in under-sampled boundary regions [S1].

## Subtopics

### [DCx Limitations and Constraints](9345-dcx-limitations-and-constraints.md)
DCx faces inherent topological and resolution constraints that prevent it from guaranteeing strictly manifold surfaces. It cannot natively support arbitrary non-manifold structures without post-processing, and its ability to resolve geometric details is strictly bound by grid resolution.

## Operating characteristics
- **Time Complexity**: Dominated by the projection step (gradient descent) and supplementary sampling. At resolution $N=256$, projection takes 5984 ms, while V2M LUT lookup takes 107 ms [S1]. The total runtime scales super-linearly with resolution due to the $O(N^3)$ number of voxels and the iterative optimization per voxel [S1].
- **Memory Complexity**: Proportional to the number of voxels $N^3$ for storing the UDF grid and active voxel set [G].
- **Performance**: At $N=256$, total runtime is approximately 10-12 seconds on the tested hardware, with projection being the bottleneck [S1]. At $N=512$, runtime increases to ~25 seconds [S1].
- **Strengths**: Produces single-layer, intersection-free meshes for both manifold and non-manifold inputs without supervision. More robust to noise and local minima than NDF (which uses SGD) [S1]. Avoids double-layer entanglement of DCUDF [S1].
- **Limitations**: Cannot guarantee strictly manifold surfaces. Resolution-dependent; high curvature requires high resolution to avoid artifacts [S1].

## Background
DCx was proposed as an extension of the standard Dual Contouring algorithm [Ju et al. 2002] to handle neural Unsigned Distance Functions (UDFs) [S1]. Standard DC relies on sign changes in SDFs, which are absent in UDFs. DCx addresses this by replacing sign-based active cube detection with an optimization-based strategy and expanding the face generation to 2x2x2 voxel blocks [S1]. It was developed to overcome the limitations of prior methods like DCUDF, MeshUDF, and NDC, which either produce multi-layered meshes, fail on non-manifold structures, or suffer from topological errors [S1].

## Sources
[S1] Dual Contouring over Expanded Cubes (DCx) for Zero-Level Set Extraction from Neural Unsigned Distance Functions, https://doi.org/10.1145/3811388, fetched 2026-11-06
