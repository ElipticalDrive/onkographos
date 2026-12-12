# Classical Dual Contouring with Estimated Normals

Also called: DC-est

## Overview
Classical Dual Contouring with Estimated Normals (DC-est) is an isosurface extraction method that reconstructs a mesh from a Signed Distance Field (SDF) by placing a single vertex per intersecting voxel and optimizing its position via a Quadratic Error Function (QEF) [S1]. It differs from standard Dual Contouring by deriving Hermite data (intersection points and normals) directly from the SDF gradient rather than relying on pre-computed or analytic normals, making it suitable for general implicit fields where explicit surface normals are not available [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A 3D grid of Signed Distance Field (SDF) values, typically at resolutions $64^3$ or $128^3$ [S1].
- **Output:** A triangular mesh representing the isosurface $f(x)=0$.

**Data Structures:**
- **SDF Grid:** A 3D array storing scalar distance values at integer grid coordinates [G].
- **Hermite Data:** For each voxel cell $c$ intersected by the isosurface, a list of intersection points $p_e$ and estimated normal vectors $n_e$ for each active edge $e$ where the sign of the SDF changes [G].

**Steps:**
1. **Gradient Estimation:** Compute the gradient $\nabla f$ at each grid point by performing local differentiation over the SDF input [S1]. This provides the normal direction at the grid vertices [G].
2. **Edge Intersection:** For each voxel cell, identify edges where the SDF values at the endpoints have opposite signs (or one is zero) [G].
3. **Point and Normal Acquisition:** Calculate the intersection point $p_e$ on each active edge using linear interpolation of the SDF values [G]. Estimate the normal $n_e$ at $p_e$ by interpolating the grid-point gradients to the intersection point or using the gradient at the nearest grid point [G]. Note that this normal estimation is approximate and may lack accuracy near sharp features [S1].
4. **QEF Assembly:** For each intersecting cell, construct the Quadratic Error Function matrix $M$ and right-hand side vector $rhs$ using the collected Hermite data $(p_e, n_e)$:
   $$ M = \sum_{e \in E_c} n_e n_e^T $$
   $$ rhs = \sum_{e \in E_c} (n_e \cdot p_e) n_e $$
   where $E_c$ is the set of active edges in cell $c$ [G].
5. **Vertex Placement:** Solve the linear system $M v_c = rhs$ for the vertex position $v_c$ [G]. If $M$ is singular or ill-conditioned, apply regularization (e.g., adding $\epsilon I$ to $M$) or fallback to the cell center [G].
6. **Clamping:** Clamp the resulting vertex $v_c$ to the boundaries of the voxel cell to ensure it remains within the grid cell [G].
7. **Mesh Generation:** Connect the placed vertices within each cell to form triangles, following the standard Dual Contouring connectivity rules based on the active edges [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def place_qef_vertex(cell_min, cell_max, intersections):
    """
    cell_min: [x, y, z] lower bound of the voxel
    cell_max: [x, y, z] upper bound of the voxel
    intersections: list of (p, n) tuples where p is intersection point, n is normal
    Returns: vertex position clamped to cell bounds
    """
    M = [[0.0]*3 for _ in range(3)]
    rhs = [0.0, 0.0, 0.0]
    for p, n in intersections:
        M[0][0] += n[0]*n[0]; M[0][1] += n[0]*n[1]; M[0][2] += n[0]*n[2]
        M[1][1] += n[1]*n[1]; M[1][2] += n[1]*n[2]
        M[2][2] += n[2]*n[2]
        dot_np = n[0]*p[0] + n[1]*p[1] + n[2]*p[2]
        rhs[0] += dot_np * n[0]; rhs[1] += dot_np * n[1]; rhs[2] += dot_np * n[2]
        
    # Solve M v = rhs using Gaussian elimination with partial pivoting [G]
    aug = [M[i][:] + [rhs[i]] for i in range(3)]
    for i in range(3):
        pivot_idx = i + max(range(i, 3), key=lambda k: abs(aug[k][i]))
        aug[i], aug[pivot_idx] = aug[pivot_idx], aug[i]
        pivot = aug[i][i]
        if abs(pivot) < 1e-12:
            return [(cell_min[i] + cell_max[i]) / 2.0 for i in range(3)]
        for j in range(i, 4):
            aug[i][j] /= pivot
        for k in range(3):
            if k != i:
                factor = aug[k][i]
                for j in range(i, 4):
                    aug[k][j] -= factor * aug[i][j]
    v = [aug[i][3] for i in range(3)]
    
    # Clamp to cell bounds [G]
    return [max(cell_min[i], min(cell_max[i], v[i])) for i in range(3)]
```

**Parameters:**
- **SDF Resolution:** Typical inputs use $64^3$ or $128^3$ grids [S1].
- **Regularization:** Not explicitly defined in the source for DC-est, but standard QEF solvers apply it [G].

**Edge Cases and Pitfalls:**
- **Normal Accuracy:** Normal estimation is not expected to be accurate, especially near sharp features [S1]. This can lead to visual artifacts or reduced reconstruction quality compared to methods with analytic normals [S1].
- **Singularity:** If all normals in a cell are collinear (e.g., planar surface), the QEF matrix $M$ becomes singular. Regularization or fallback is required [G].

## Subtopics

### Dual Contouring Boundary Cap
A technique to make the Dual Contouring mesher produce a watertight, print-ready solid by capping open boundaries where the surface crosses the sample-cube face, similar to Marching Cubes after boundary sealing [S2, unofficial]. It places cell vertices flush at the face for box-face crossings and connects them using extended edge-quad loops to form the cap geometry [S2, unofficial]. Controlled by a `capBoundary` boolean flag (default true) [S2, unofficial]. It acts as a no-op when the surface is strictly interior (all shell corners are outside) [S2, unofficial]. Unlike the original DC implementation which shipped as an interior mesher leaving open boundaries, this method ensures the output is a closed solid suitable for 3D printing [S2, unofficial]. Used in the Fracturing Fog application's `DualContourMesher.Build` and exported via `UserBulbMeshExporter.ExportDualContouring` [S2, unofficial].

### [Radial Dual Contouring](17425-radial-dual-contouring.md)
Radial Dual Contouring (RadialDC) is a method for large-scale world mesh generation that extends Classical Dual Contouring with Dynamic Voxel Sizing and Dynamic Voxel Density Evaluation. It solves the performance bottleneck of generating massive, high-detail terrains by adapting voxel resolution and density function complexity based on the distance from a central player position. Unlike standard Dual Contouring, which uses a uniform grid, RadialDC ensures a crack-free mesh by generating voxels radially outward from a high-detail center, allowing for seamless regeneration as the player moves.

### [Dual Contouring with Root Finding and Analytic Normals](18740-dual-contouring-with-root-finding-and-analytic-normals.md)
A dual contouring variant that improves feature crispness by using root finding to locate exact surface crossings on edges and computing normals analytically at those points, rather than interpolating or using grid-based approximations. It builds on Classical Dual Contouring with Estimated Normals by replacing grid-based or interpolated normals with analytic normals derived from the closest brush point.

## Operating characteristics
- **Accuracy:** Produces results similar to or slightly better than Marching Cubes 33 (MC33) in Chamfer Distance (CD) and F1 scores [S1]. However, it is generally outperformed by Neural Dual Contouring (NDC) and Unoriented Dual Contouring (UNDC) in reconstruction accuracy [S1].
- **Limitations:** Normal estimation is not expected to be accurate, especially near sharp features [S1]. This can result in surface artifacts and broken meshes near edges [S1]. It may struggle to recover thin sheets thinner than one voxel, which sign-agnostic methods like UNDC can capture [S1].
- **Performance:** Not given in the sources.

## Background
Classical Dual Contouring with Estimated Normals (DC-est) was used as a baseline for comparison in recent research on Neural Dual Contouring [S1]. The method relies on local differentiation of the SDF to estimate normals, a standard approach in implicit surface reconstruction [S1].

## Sources
[S1] Neural Dual Contouring, https://arxiv.org/abs/2202.01999v3, fetched 2026-10-26
[S2] feat(export): boundary cap for dual contouring (roadmap S9, #391), https://github.com/AloneButUnsober/FracturingFog/pull/448, fetched 2026-10-28 (unofficial)
