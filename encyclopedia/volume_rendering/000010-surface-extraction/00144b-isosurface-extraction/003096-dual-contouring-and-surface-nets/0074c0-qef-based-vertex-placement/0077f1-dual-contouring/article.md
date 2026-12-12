# Dual Contouring

Also called: Ju's method, QEF Vertex Placement

## Overview
Dual Contouring is a feature-preserving isosurface extraction method that generates a manifold mesh from a discretized scalar field (typically a Signed Distance Field) by placing a single vertex inside each grid cell intersected by the isosurface [S1, unofficial][S3, S5]. Unlike Marching Cubes, which places vertices on cell edges and often blurs sharp features, Dual Contouring uses Hermite data (intersection points and surface normals) to minimize a Quadratic Error Function (QEF), allowing the reconstructed surface to snap precisely to creases and sharp edges [S4, S41, unofficial]. It builds on [QEF-based vertex placement](23090-qef-based-vertex-placement.md) by defining the specific topology for connecting these interior vertices into a crack-free mesh, typically using quadrilateral faces [S6, S50].

## How it works
**Inputs:** A discretized scalar field $f$ defined on a grid (uniform or octree) and an isovalue (typically 0 for SDFs) [S1, unofficial][S3, S12]. The field must provide or allow the computation of Hermite data: for every grid edge where the sign of $f$ changes, the exact intersection point $p_e$ and the unit normal vector $n_e$ at that point [S31, S41, unofficial].
**Outputs:** A polygonal mesh (typically quadrilaterals) representing the isosurface [S6][S25, unofficial][S50].

**Data Structures:**
1. **Grid/Octree:** Stores scalar values at vertices. In adaptive implementations, an octree structure is used to refine cells containing sign changes [S3, S32].
2. **Hermite Data:** For each active edge (sign change), store $(p_e, n_e)$ [S41, unofficial].
3. **QEF Accumulators:** For each cell $c$, a $3 \times 3$ symmetric matrix $M$ (size 6 unique floats) and a 3D vector $rhs$ (size 3 floats) [S18, S36, unofficial].

**Steps:**

1. **Grid Evaluation and Hermite Data Collection:**
    Iterate over all grid cells (or octree leaves). For each cell, examine its 12 edges. For each edge connecting vertices $v_i$ and $v_j$ with scalar values $f(v_i)$ and $f(v_j)$:
    * If $\text{sign}(f(v_i)) \neq \text{sign}(f(v_j))$, the edge is active.
    * Compute the intersection point $p_e$ using linear interpolation:
        $$ t = \frac{0 - f(v_i)}{f(v_j) - f(v_i)} $$
        $$ p_e = (1-t)v_i + t v_j $$
        If $|f(v_j) - f(v_i)| < 10^{-12}$, use the midpoint $t=0.5$ [S36, unofficial].
    * Compute the normal $n_e$ as the normalized gradient of $f$ at $p_e$:
        $$ n_e = \frac{\nabla f(p_e)}{\|\nabla f(p_e)\|} $$
        If analytical gradients are unavailable, estimate numerically using central differences with step $h$:
        $$ \nabla f(p_e) \approx \left( \frac{f(p_e + h\hat{x}) - f(p_e - h\hat{x})}{2h}, \dots \right) $$
        [S17, S4, unofficial].

2. **QEF Construction (Per Cell):**
    For each cell $c$ containing at least one active edge, initialize the QEF matrix $M$ and right-hand side vector $b$ to zero. For each active edge $e$ in cell $c$ with Hermite data $(p_e, n_e)$:
    * Update $M$ (symmetric accumulation):
        $$ M_{00} += n_{e,x}^2, \quad M_{01} += n_{e,x}n_{e,y}, \quad M_{02} += n_{e,x}n_{e,z} $$
        $$ M_{11} += n_{e,y}^2, \quad M_{12} += n_{e,y}n_{e,z} $$
        $$ M_{22} += n_{e,z}^2 $$
    * Update $b$:
        $$ b_x += (n_e \cdot p_e) n_{e,x} $$
        $$ b_y += (n_e \cdot p_e) n_{e,y} $$
        $$ b_z += (n_e \cdot p_e) n_{e,z} $$
    [S18, S36, unofficial].

3. **QEF Solving (Vertex Placement):**
    Solve the linear system $M v_c = b$ for the vertex position $v_c$ [S19, S23, unofficial].
    *   **Regularization:** If $M$ is singular or ill-conditioned (e.g., all normals are collinear, which happens on flat faces or sharp edges with insufficient sampling), apply regularization. Common methods include:
        *   Adding a small multiple of the identity matrix (Tikhonov regularization): $M' = M + \lambda I$ [S24, unofficial].
        *   Using Singular Value Decomposition (SVD) and truncating small singular values [G].
    *   **Clamping:** The solution $v_c$ is clamped to the cell boundaries $[cell_{min}, cell_{max}]$ to ensure it remains within the voxel, preventing artifacts when normals are inconsistent [S18, S4, unofficial].

4. **Mesh Topology Construction (Face Generation):**
    Iterate over all active edges in the grid. For each active edge $e$ shared by four adjacent cells (in a uniform grid) or the relevant leaf nodes (in an octree), create a quadrilateral face connecting the vertices $v_{c1}, v_{c2}, v_{c3}, v_{c4}$ computed for those cells [S6, S50].
    *   In a uniform grid, an edge is shared by 4 cubes. The quad connects the computed new points associated with these 4 cubes [S52, unofficial].
    *   In an octree, the topology must handle varying depths. The algorithm typically traverses the dual graph or uses a specific edge-to-cell mapping to ensure manifold connectivity [S3][S31, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dual_contouring(grid_vals, grid_shape, cell_size=1.0, isovalue=0.0):
    """
    grid_vals: 3D array of scalar values at grid vertices
    grid_shape: (Nx, Ny, Nz)
    cell_size: physical size of each voxel
    Returns: vertices list, faces list (quads)
    """
    Nx, Ny, Nz = grid_shape
    # 1. Initialize QEF accumulators for each cell
    cell_M = {}
    cell_b = {}
    for cx in range(Nx - 1):
        for cy in range(Ny - 1):
            for cz in range(Nz - 1):
                cell_M[(cx, cy, cz)] = [[0.0]*3 for _ in range(3)]
                cell_b[(cx, cy, cz)] = [0.0, 0.0, 0.0]

    # 2. Collect Hermite data and build QEFs per cell
    for cx in range(Nx - 1):
        for cy in range(Ny - 1):
            for cz in range(Nz - 1):
                # Define the 8 vertices of the cell
                verts = [(cx+dx, cy+dy, cz+dz) for dx in (0,1) for dy in (0,1) for dz in (0,1)]
                # Define the 12 edges of the cell
                edges = [
                    (verts[0], verts[1]), (verts[2], verts[3]), (verts[4], verts[5]), (verts[6], verts[7]), # X-edges
                    (verts[0], verts[2]), (verts[1], verts[3]), (verts[4], verts[6]), (verts[5], verts[7]), # Y-edges
                    (verts[0], verts[4]), (verts[1], verts[5]), (verts[2], verts[6]), (verts[3], verts[7])  # Z-edges
                ]
                for v1, v2 in edges:
                    val1 = grid_vals[v1]
                    val2 = grid_vals[v2]
                    if (val1 - isovalue) * (val2 - isovalue) < 0:
                        # Compute intersection parameter t
                        dv = val2 - val1
                        if abs(dv) < 1e-12:
                            t = 0.5
                        else:
                            t = (isovalue - val1) / dv
                        # Intersection point p (in grid coordinates, then scale)
                        p = [(1-t)*v1[i] + t*v2[i] for i in range(3)]
                        p_scaled = [p[i] * cell_size for i in range(3)]
                        # Normal n: compute via central differences or use provided gradient [G]
                        n = [0.0, 0.0, 0.0] # Placeholder for gradient computation
                        # Accumulate QEF
                        M = cell_M[(cx, cy, cz)]
                        b = cell_b[(cx, cy, cz)]
                        M[0][0] += n[0]*n[0]; M[0][1] += n[0]*n[1]; M[0][2] += n[0]*n[2]
                        M[1][1] += n[1]*n[1]; M[1][2] += n[1]*n[2]
                        M[2][2] += n[2]*n[2]
                        dot_np = n[0]*p_scaled[0] + n[1]*p_scaled[1] + n[2]*p_scaled[2]
                        b[0] += dot_np * n[0]; b[1] += dot_np * n[1]; b[2] += dot_np * n[2]

    # 3. Solve QEFs and clamp
    vertices = {}
    for cx in range(Nx - 1):
        for cy in range(Ny - 1):
            for cz in range(Nz - 1):
                M = cell_M[(cx, cy, cz)]
                b = cell_b[(cx, cy, cz)]
                if sum(abs(M[i][j]) for i in range(3) for j in range(3)) < 1e-12:
                    continue
                # Solve Mv = b
                v = solve_qef(M, b)
                # Clamp to cell bounds
                min_b = [cx*cell_size, cy*cell_size, cz*cell_size]
                max_b = [(cx+1)*cell_size, (cy+1)*cell_size, (cz+1)*cell_size]
                v = [max(min_b[i], min(max_b[i], v[i])) for i in range(3)]
                vertices[(cx, cy, cz)] = v

    # 4. Generate faces
    faces = []
    # Iterate over all grid edges to find active ones and their 4 incident cells
    for axis in range(3):
        for coords in range(grid_shape[axis] - 1):
            other_axes = [(i, grid_shape[i]) for i in range(3) if i != axis]
            for c1, s1 in other_axes:
                for c2, s2 in other_axes:
                    # Edge vertices
                    v1 = [0]*3; v2 = [0]*3
                    for i in range(3):
                        if i == axis:
                            v1[i] = coords; v2[i] = coords + 1
                        else:
                            v1[i] = c1; v2[i] = c2
                    if (grid_vals[tuple(v1)] - isovalue) * (grid_vals[tuple(v2)] - isovalue) < 0:
                        # Find 4 incident cells
                        base = [0]*3
                        for i in range(3):
                            if i == axis:
                                base[i] = min(v1[i], v2[i]) - 1
                            else:
                                base[i] = min(v1[i], v2[i])
                        cells = []
                        for dy in (0, 1):
                            for dz in (0, 1):
                                idx1, idx2 = other_axes[0][0], other_axes[1][0]
                                c = [0]*3
                                c[idx1] = base[idx1] + dy
                                c[idx2] = base[idx2] + dz
                                c[axis] = base[axis]
                                cells.append(tuple(c))
                        if all(c in vertices for c in cells):
                            vs = [vertices[c] for c in cells]
                            vs.sort()
                            faces.append(vs)
    return list(vertices.values()), faces

def solve_qef(M, b):
    """Solve Mv = b with regularization and clamping fallback."""
    aug = [M[i][:] + [b[i]] for i in range(3)]
    for i in range(3):
        pivot_idx = i + max(range(i, 3), key=lambda k: abs(aug[k][i]))
        aug[i], aug[pivot_idx] = aug[pivot_idx], aug[i]
        pivot = aug[i][i]
        if abs(pivot) < 1e-12:
            M[0][0] += 1e-6; M[1][1] += 1e-6; M[2][2] += 1e-6
            aug[i][i] += 1e-6
        for j in range(i, 4):
            aug[i][j] /= pivot
        for k in range(3):
            if k != i:
                factor = aug[k][i]
                for j in range(i, 4):
                    aug[k][j] -= factor * aug[i][j]
    return [aug[i][3] for i in range(3)]
```

## Subtopics

### [Linear Edge Intersection for Dual Contouring](926-linear-edge-intersection-for-dual-contouring.md)
Replaces QEF with simple averaging of edge intersections.

### [Occupancy Dual Contouring](3665-occupancy-dual-contouring.md)
Uses binary occupancy and auxiliary 2D points for normals, optimized for GPU.

### [Dual Contouring Octree Data Structures](5012-dual-contouring-octree-data-structures.md)
Uses internal, leaf, and pseudo-leaf nodes for adaptive resolution.

### [Dual Contouring Feature Point Iterative Projection](8388-dual-contouring-feature-point-iterative-projection.md)
Uses fixed-iteration gradient descent instead of full QEF solve.

### [Dual Contouring of Hermite Data](23395-dual-contouring-of-hermite-data.md)
The original formulation relying on exact gradient information.

### Multiresolution Dual Contouring
Refines a low-resolution dual contouring mesh by subdividing each triangle into 4, projecting new vertices to the MLS (Moving Least Squares) surface, and re-indexing [S22, unofficial]. It uses a hashmap to map vertex positions to IDs for deduplication during refinement [S22, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of grid cells, assuming constant-time QEF solving (3x3 system). Octree traversal adds logarithmic factors for adaptive refinement.
*   **Memory Complexity:** $O(N)$ for storing grid data, Hermite data, and QEF accumulators.
*   **Strengths:** Preserves sharp features (creases, corners) that Marching Cubes smooths out; generates manifold, watertight meshes; works well with adaptive octrees [S1, S29, S31, unofficial].
*   **Limitations:** Can produce non-manifold geometry if multiple disjoint surfaces intersect within a single cell (the "sliver" problem); requires Hermite data (normals), which may need to be computed or estimated; collinear normals can cause the QEF solution to drift outside the cell, requiring clamping or regularization [S2][S4, unofficial].

## Background
Dual Contouring was introduced by Tao Ju, Frank Losasso, Scott Schaefer, and Joe Warren in 2002 [S1, unofficial][S3][S49, unofficial]. It was developed as an extension of Surface Nets and Marching Cubes to address the loss of sharp features in traditional isosurfacing methods. The method is "dual" because the mesh vertices correspond to the grid cells (faces in the dual graph), rather than the grid edges [S4, unofficial][S32]. It has been widely used in voxel-based games (e.g., Dual Universe) and terrain generation for its ability to handle sharp, blocky features while maintaining a clean mesh topology [S1, unofficial][S7].

## Sources
[S1] feat(world,mesh): Mesh extraction from voxel SDF — fast-surface-nets primary + custom DC follow-up, https://github.com/lobinuxsoft/kooch/issues/393, fetched 2026-10-26 (unofficial)
[S2] Adaptation of Dual Contouring and Marching Cubes Algorithms for 3D Reconstruction of the Human Lumbar Spine, https://doi.org/10.35596/1729-7648-2023-21-6-99-105, fetched 2026-10-27
[S3] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S4] Dual Contouring Tutorial (2018), https://www.boristhebrave.com/2018/04/15/dual-contouring-tutorial/, fetched 2026-10-26 (unofficial)
[S5] Verifiable Visualization for Isosurface Extraction, https://doi.org/10.1109/tvcg.2009.194, fetched 2026-10-26
[S6] Self-Supervised Dual Contouring, https://inria.hal.science/hal-04590906v1, fetched 2026-10-26
[S7] Isosurface, https://en.wikipedia.org/wiki/Isosurface, fetched 2026-10-26
[S12] Neural Dual Contouring, https://arxiv.org/abs/2202.01999v3, fetched 2026-10-26
[S18] ChessQian/DualContouring, https://github.com/ChessQian/DualContouring, fetched 2026-10-26 (unofficial)
[S22] bouguerra-khalil/DualContouring-3DRendring, https://github.com/bouguerra-khalil/DualContouring-3DRendring, fetched 2026-10-26 (unofficial)
[S24] Add `dual_contour` (DC+QEF) mesh extraction op, https://github.com/openvdb/fvdb-core/pull/670, fetched 2026-10-26 (unofficial)
[S25] https://github.com/swiftcoder/isosurface, https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
[S29] narnia-ai-mason/isomesh, https://github.com/narnia-ai-mason/isomesh, fetched 2026-10-27 (unofficial)
[S31] PDF Manifold Dual Contouring, https://people.engr.tamu.edu/schaefer/research/dualsimp_tvcg.pdf, fetched 2026-10-27 (unofficial)
[S32] Dual Contouring - pixyz-software.com, https://www.pixyz-software.com/documentations/sdk/2024.3/manual/functions/dualcontouring.html, fetched 2026-10-27
[S36] Entendore/MarchingCubesDualContouring, https://github.com/Entendore/MarchingCubesDualContouring, fetched 2026-10-27 (unofficial)
[S41] feat(export): dual contouring for sharp-feature mesh export (roadmap S9, #391), https://github.com/AloneButUnsober/FracturingFog/pull/446, fetched 2026-10-28 (unofficial)
[S49] Dual Contouring, https://web.archive.org/web/20060906091758id_/http://www.cs.wustl.edu/%7Etaoju/research/dualContour.pdf, fetched 2026-10-29 (unofficial)
