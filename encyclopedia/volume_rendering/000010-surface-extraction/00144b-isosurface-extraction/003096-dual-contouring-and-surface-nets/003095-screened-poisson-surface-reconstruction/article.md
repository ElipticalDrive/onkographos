# Screened Poisson Surface Reconstruction

Also called: Poisson Surface Reconstruction, SPSR, SPSR Baseline, Surface Extraction via Screened Poisson Surface Reconstruction

## Overview
Screened Poisson Surface Reconstruction (SPSR) is an optimization-based method that fits a surface directly to a single oriented point cloud without prior training [S2, S3]. It solves a Poisson equation to reconstruct a scalar field whose zero-level set approximates the underlying surface [S4]. It yields watertight, manifold triangle meshes directly from the oriented point cloud [S1, unofficial]. It builds on [Dual Contouring and Surface Nets](6319-dual-contouring-and-surface-nets.md) by operating on a discretized domain and placing vertices inside grid cells [G].

## How it works
**Inputs and Outputs:**
*   **Input:** An oriented point cloud $\{p_m, \mathfrak{n}_m, A_m\}_{m=1}^M$, where $p_m \in \mathbb{R}^3$ is the position, $\mathfrak{n}_m \in \mathbb{R}^3$ is the unit normal vector, and $A_m$ is the associated area or weight [S4].
*   **Output:** A triangle mesh representing the reconstructed surface [S3].

**Data Structures:**
The method operates on a discretized domain, typically a regular grid or octree [G]. Each cell contains scalar values or occupancy states at its vertices or centers [G]. The scalar field $u$ is stored as a grid of floats [G]. The mesh is stored as a list of vertices and indices [G].

**Formulas:**
The core of SPSR is solving for a scalar field $u(x)$ that satisfies the Poisson equation [S4]:
$$
\Delta u(x) = -\nabla \cdot N(x), \quad x \in \mathbb{R}^3
$$
where $N(x)$ is a normal field derived from the point cloud [S4]:
$$
N(x) \equiv \sum_{m=1}^M \phi_{\varepsilon}(x - p_m) A_m \mathfrak{n}_m
$$
Here, $\phi_{\varepsilon}$ is a Gaussian function with standard deviation $\varepsilon$ (which may be variable per point, $\varepsilon_m$, as suggested by Kazhdan et al. [2006] [S4]). The solution $u(x)$ is given by the convolution with the Green's function $G(x,y)$ of the Laplacian [S4]:
$$
u(x) = - \int_{\mathbb{R}^3} G(x, y) \nabla_y \cdot N(y) \, dy
$$
Using integration by parts and the property $\nabla_y G(x,y) = -\nabla_x G(x,y)$, and noting that $G(x,y)\phi_{\varepsilon}(y-p_m) = O(\|y-x\|^{-2})$ as $\|y-x\| \to \infty$, the boundary terms vanish, yielding [S4]:
$$
u(x) = \sum_{m=1}^M A_m P_{\varepsilon}(x, p_m)
$$
where $P_{\varepsilon}$ is the screened Poisson kernel (dipole sum) [S4]. In practice, this is solved numerically on a grid using a linear system solver [G].

**Parameters:**
*   $\varepsilon_m$: Per-point standard deviations for the Gaussian function. Suggested by Kazhdan et al. [2006] [S4]. Default values are not given in the sources [G].
*   `pointWeight` (interpolation weight): Controls the strength of the interpolation constraint. High values enforce strict interpolation, which can cause artifacts in under-sampled regions [S1, unofficial]. Reducing this parameter relaxes the constraint and mitigates artifacts [S1, unofficial].
*   Trimming parameter: Used to remove low-density regions. Example value: -6 (as in Peng et al. [2020]) [S3].
*   Grid depth/resolution: Determines the discretization of the domain. Example: depth value of 10 [S5, unofficial].

**Steps:**
1.  **Input Preparation:** Obtain an oriented point cloud $\{p_m, \mathfrak{n}_m\}$ from the source data (e.g., optimized surfels, RGB-D images, or SfM) [S1, S5, unofficial][S6].
2.  **Normal Field Construction:** Construct the vector field $N(x)$ by summing weighted Gaussian kernels centered at each point $p_m$ with direction $\mathfrak{n}_m$ [S4].
3.  **Poisson Solve:** Discretize the Poisson equation $\Delta u = -\nabla \cdot N$ on a grid [S4]. Solve the resulting linear system for the scalar field $u$ [S4].
    *   *Note:* Kazhdan et al. [2006] impose Dirichlet boundary conditions on a bounding volume [S4]. This is not equivalent to $u \to 0$ at infinity for point-cloud approximations, but is a practical necessity for linear solvers [S4].
4.  **Mesh Extraction:** Extract the zero-level set of $u(x)$ using a meshing algorithm (e.g., Marching Cubes or Dual Contouring) [G].
5.  **Post-processing:**
    *   **Trimming:** Remove vertices or mesh regions with density below a threshold (e.g., 0.1 quantile) to eliminate noise [S5, unofficial].
    *   **Material Transfer:** Transfer physically-based material attributes (albedo, roughness, metallic) from the input point cloud to the mesh vertices via nearest-neighbor or radial-basis-function interpolation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Under-sampling:** In under-sampled regions (e.g., surface boundaries), Shepard normalization acts as a kernel regression (Nadaraya-Watson estimator) rather than an interpolant, causing surfel centers to deviate from the true surface [S1, unofficial]. SPSR with high interpolation weight may produce artifacts here [S1, unofficial].
*   **Sparse/Corrupted Input:** The method struggles with sparse or heavily corrupted inputs [S2].
*   **Boundary Conditions:** Imposing Dirichlet boundary conditions on a bounding volume is an approximation that may not hold for point-cloud approximations where $u \to 0$ at infinity is the theoretical requirement [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def screened_poisson_surface_reconstruction(points, normals, areas, epsilon, grid_depth, point_weight=1.0):
    # 1. Determine grid bounds and resolution from point cloud extent
    min_coord = points.min(axis=0)
    max_coord = points.max(axis=0)
    grid_shape = (2**grid_depth, 2**grid_depth, 2**grid_depth)
    voxel_size = (max_coord - min_coord) / grid_shape

    # 2. Initialize scalar field u and right-hand side vector b
    num_voxels = grid_shape[0] * grid_shape[1] * grid_shape[2]
    u = [0.0] * num_voxels
    b = [0.0] * num_voxels

    # 3. Construct the divergence of the normal field on the grid
    for m in range(len(points)):
        p = points[m]
        n = normals[m]
        A_m = areas[m]
        eps = epsilon if isinstance(epsilon, (int, float)) else epsilon[m]
        # Map point to voxel index
        idx = tuple(((p - min_coord) / voxel_size).astype(int))
        # Clamp to grid bounds
        idx = tuple(max(0, min(i, s - 1)) for i, s in zip(idx, grid_shape))
        # Place weighted normal divergence contribution at nearest voxel
        # Sources do not specify the exact discretization stencil [G]
        b[idx[0] * grid_shape[1] * grid_shape[2] + idx[1] * grid_shape[2] + idx[2]] += -A_m * sum(n) / (eps**3)

    # 4. Assemble the discrete Laplacian matrix A (screened Poisson operator)
    # Sources do not specify the exact linear solver or matrix assembly [G]
    # A = assemble_laplacian(grid_shape)

    # 5. Solve the linear system A @ u = b
    # Sources do not specify the exact solver [G]
    # u = solve_linear_system(A, b)

    # 6. Extract zero-level set mesh from scalar field u
    # Sources do not specify the exact meshing algorithm [G]
    # mesh_vertices, mesh_faces = extract_mesh(u, min_coord, voxel_size)

    # 7. Post-processing: trim low-density regions
    # density = compute_mesh_density(mesh_vertices, points)
    # threshold = np.quantile(density, 0.1)
    # valid_mask = density >= threshold
    # mesh_vertices = mesh_vertices[valid_mask]
    # mesh_faces = filter_faces(mesh_faces, valid_mask)

    return u  # Scalar field; mesh extraction and post-processing are implementation-specific [G]
```

## Subtopics

### [Poisson Surface Reconstruction for Mesh Export](6401-poisson-surface-reconstruction-for-mesh-export.md)
Poisson Surface Reconstruction for Mesh Export is a method to generate watertight, colored triangle meshes from implicit surface representations, such as 3D Gaussians, by solving a Poisson equation on an oriented point cloud. It differs from marching cubes, which evaluates a volumetric grid and often produces non-watertight meshes or requires searching for an ideal level-set threshold. This method builds on [Screened Poisson Surface Reconstruction](6315-screened-poisson-surface-reconstruction.md) by leveraging the surface definition of the underlying differentiable renderer to create an oriented point set, which is then interpolated into a manifold surface.

### RGB-D to Mesh via Poisson Reconstruction
This is a pipeline that converts a monocular depth map and RGB image into a 3D mesh for an IB object [S5, unofficial]. It combines the depth map and RGB image to generate an RGB-D image, creates a point cloud using the Open3D library, removes outliers by discarding points whose distance from the five surrounding points exceeds one standard deviation, estimates normal vectors, and generates a mesh via Poisson surface reconstruction with a depth value of 10 [S5, unofficial]. Vertices with a density below the 0.1 quantile threshold are subsequently removed [S5, unofficial].

### Geometric INR for Oriented Point Clouds
This variant uses a Geometric Implicit Neural Representation (INR) to reconstruct a surface from an oriented point cloud $\{p_i, N_i\}_{i=1}^n$ [S6]. It enforces constraints on the network output: $f(p_i) = 0$ and $\nabla f(p_i) = N_i$ [S6]. To prevent spurious zero-level set components, it samples additional points $\{q_k\}$ outside the surface points to regularize training [S6]. Unlike classical Poisson reconstruction which solves $\Delta f = \nabla \cdot V$ directly, Geometric INRs parameterize $f$ with a neural network and solve via loss minimization [S6].

## Operating characteristics
*   **Time Complexity:** Solving the Poisson equation on a grid of size $N$ typically takes $O(N \log N)$ or $O(N)$ with multigrid solvers, depending on the implementation [G]. The construction of the normal field is $O(M \cdot N)$ or $O(M \log N)$ with spatial indexing, where $M$ is the number of points [G].
*   **Memory Complexity:** $O(N)$ for storing the grid and the linear system [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Scaling:** Scales well with point cloud size if spatial indexing is used for field construction [G]. Grid resolution limits the detail [G].
*   **Strengths:** Produces watertight, manifold meshes [S1, unofficial]. Handles noisy data well due to the smoothing nature of the Poisson equation [G]. Global optimization ensures consistency [G].
*   **Limitations:** Struggles with sparse or heavily corrupted inputs [S2]. Sensitive to the choice of interpolation weight and boundary conditions [S1, unofficial][S4]. Requires normal vectors [S3].
*   **When to use:** When a watertight, smooth mesh is required from a dense, oriented point cloud [G].
*   **When not to use:** When the input is very sparse or heavily corrupted, or when topological accuracy is critical and the point cloud is insufficient to resolve it [G].

## Background
Screened Poisson Surface Reconstruction was introduced by Kazhdan and Hoppe in 2013 [S3, S4]. It adapts the Poisson surface reconstruction framework [Kazhdan et al. 2006] but differs in boundary conditions and kernel formulation [S4]. The method is widely used in 3D reconstruction pipelines, including those based on RGB-D cameras [S5, unofficial], structure-from-motion [S6], and inverse rendering of 3D Gaussians [S1, unofficial].

## Sources
[S1] 3DSS: 3D Surface Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2605.05876, fetched 2026-10-26 (unofficial)
[S2] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S3] ACORN: Adaptive Coordinate Networks for Neural Scene Representation, https://doi.org/10.48550/arxiv.2105.02788, fetched 2026-10-26
[S4] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28
[S5] DITTO-NeRF: Diffusion-based Iterative Text To Omni-directional 3D Model, https://arxiv.org/abs/2304.02827v1, fetched 2026-10-26 (unofficial)
[S6] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
