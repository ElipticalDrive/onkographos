# Dual Contouring QEF Solver

Also called: Dual Contouring QEF Solver Implementation, QEF Solver for Dual Contouring, QEF Solving

## Overview
The Dual Contouring QEF Solver is a surface extraction method that places one dual vertex per voxel cell by solving a Quadratic Error Function (QEF) to minimize distance to intersecting plane constraints, ensuring watertight manifold topology [S1, unofficial]. It sets itself apart from siblings like [Dual Marching Cubes](23090-dual-marching-cubes.md) by placing vertices directly on sharp creases and apexes via QEF SVD, whereas DMC rounds corners slightly toward the isosurface level-set [S1, unofficial]. It builds on [QEF-based vertex placement](23090-qef-based-vertex-placement.md) by providing the specific numerical solution strategy and topological mapping required for robust implementation [S1, unofficial].

## How it works
**Inputs:**
*   `grid_vertices`: Array of voxel grid vertex coordinates.
*   `voxels`: Sparse voxel grid occupancy or SDF values.
*   `sdf`: Implicit function values (or precomputed signs) at grid vertices.
*   `grid_normals`: Optional array of exact Hermite/triangle normals. Exact normals must be passed to avoid blurring razor-sharp knife edges across $C^0$ slope discontinuities [S1, unofficial].
*   `iso`: Isosurface threshold (typically 0.0) [S1, unofficial].
*   `quad_split`: Boolean flag. `True` outputs triangles via Delaunay splitting; `False` outputs pure quadrilaterals [S1, unofficial].
*   `pad`: Boundary padding for sparse voxel grids. Set to 1 to ensure all 4 incident voxels surrounding every sign-crossing edge are present in GPU memory [S1, unofficial].

**Outputs:**
*   `verts`: Array of dual vertex positions.
*   `faces`: Array of face indices (triangles or quads).

**Data Structures:**
*   **Plane Constraints:** For each active cell, a list of plane equations defined by intersection point $p_i$ and unit normal $n_i$ [G].
*   **QEF Matrix:** A $3 \times 3$ symmetric matrix $M = \sum_i n_i n_i^T$ and vector $b = \sum_i (n_i \cdot p_i) n_i$ [G].
*   **Lookup Table:** `dc_edge_quadrant[12]`, a static compile-time lookup table mapping the 12 sign-crossing edges of a cube to their corresponding quadrilateral slots, replacing floating-point polar angle sorting [S1, unofficial].

**Steps:**

1.  **Identify Active Cells and Edges:** Iterate through the voxel grid [S1, unofficial]. For each cell, identify edges where the sign of the SDF changes (sign-crossing edges) [S1, unofficial]. Collect the associated plane constraints (intersection points and normals) for these edges [S1, unofficial].
    *   *Pitfall:* Sparse voxel grids require `pad=1` to ensure all 4 incident voxels surrounding every sign-crossing edge are resident in GPU memory [S1, unofficial].
    *   *Pitfall:* Trilinear gradient smoothing across $C^0$ slope discontinuities can blur razor-sharp knife edges on CAD models; exact Hermite/triangle normals must be passed via `grid_normals` to avoid this [S1, unofficial].

2.  **Assemble QEF:** For each active cell, assemble the symmetric matrix $M$ and vector $b$ from the collected plane constraints [G].

3.  **Solve QEF:** Solve the linear system $Mv = b$ for the dual vertex position $v$ using a Jacobi $3 \times 3$ symmetric eigensolver SVD [S1, unofficial].
    *   *Regularization:* Apply Regularized SVD Truncation. Singular values $\sigma_i < 0.01 \sigma_{\max}$ are clamped/truncated with mass-centroid regularization [S1, unofficial]. This prevents dual vertices from drifting outside the voxel boundary when normals are nearly coplanar [S1, unofficial].
    *   *Clamping:* Clamp the resulting vertex position $v$ to the cell boundaries to ensure it remains within the voxel [G].

4.  **Generate Topology:** Use Deterministic Cartesian Quadrant Slotting to map the sign-crossing edges to quadrilateral slots using the static lookup table `dc_edge_quadrant[12]` [S1, unofficial]. This eliminates self-intersecting bowtie quads caused by coincident dual vertices on sharp features [S1, unofficial].

5.  **Output Mesh:**
    *   If `quad_split=False`, output pure quadrilateral meshes [S1, unofficial].
    *   If `quad_split=True`, apply Delaunay max-min angle splitting to convert quadrilaterals into triangles [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def solve_qef_vertex(cell_min, cell_max, intersections):
    """
    Solves the QEF for a single voxel cell using SVD with regularization.
    
    Args:
        cell_min: List[float] of length 3, lower bound of the voxel.
        cell_max: List[float] of length 3, upper bound of the voxel.
        intersections: List of tuples (p, n), where p is intersection point (List[float] len 3)
                       and n is unit normal (List[float] len 3).
    
    Returns:
        List[float] of length 3, the clamped vertex position.
    """
    # Initialize M (3x3 symmetric) and rhs (3x1)
    M = [[0.0, 0.0, 0.0],
         [0.0, 0.0, 0.0],
         [0.0, 0.0, 0.0]]
    rhs = [0.0, 0.0, 0.0]
    
    # Accumulate QEF components: M += n*n^T, rhs += (n.p)*n
    for p, n in intersections:
        dot_np = n[0]*p[0] + n[1]*p[1] + n[2]*p[2]
        for i in range(3):
            for j in range(3):
                M[i][j] += n[i] * n[j]
            rhs[i] += dot_np * n[i]
            
    # Jacobi eigen-decomposition for symmetric M [G]
    U = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    D = [[M[i][i] if i==j else 0.0 for j in range(3)] for i in range(3)]
    
    for _ in range(20):
        max_val, p, q = 0.0, 0, 1
        for i in range(3):
            for j in range(i+1, 3):
                if abs(D[i][j]) > max_val:
                    max_val, p, q = abs(D[i][j]), i, j
        if max_val < 1e-12: break
        
        theta = 0.5 * math.atan2(2 * D[p][q], D[q][q] - D[p][p])
        c, s = math.cos(theta), math.sin(theta)
        
        D_new = [[0.0]*3 for _ in range(3)]
        for i in range(3):
            if i != p and i != q:
                D_new[i][i] = D[i][i]
                D_new[i][p] = D[i][p]
                D_new[i][q] = D[i][q]
                D_new[p][i] = D[p][i]
                D_new[q][i] = D[q][i]
            else:
                D_new[i][i] = (D[p][p] + D[q][q]) / 2 + ((D[p][p] - D[q][q]) / 2) * math.cos(2*theta) + D[p][q] * math.sin(2*theta)
                D_new[i][p] = D_new[i][q] = 0.0
        D = D_new
        
        for i in range(3):
            U[i][p] = c * U[i][p] - s * U[i][q]
            U[i][q] = s * U[i][p] + c * U[i][q]
            
    eigenvalues = [D[i][i] for i in range(3)]
    max_sigma = max(eigenvalues)
    
    # Regularized SVD truncation: clamp eigenvalues < 0.01 * max_sigma
    D_reg = [max(e, 0.01 * max_sigma) for e in eigenvalues]
    
    # Solve v = U * diag(1/D_reg) * U^T * rhs
    U_T_rhs = [sum(U[i][k] * rhs[k] for k in range(3)) for i in range(3)]
    v = [sum(U[i][k] * U_T_rhs[k] / D_reg[k] for k in range(3)) for i in range(3)]
    
    # Clamp to cell bounds [G]
    clamped_v = [max(cell_min[i], min(cell_max[i], v[i])) for i in range(3)]
    
    return clamped_v
```

## Subtopics

### [Newton Surface Projection](1446-newton-surface-projection.md)
Newton Surface Projection is a post-processing step that projects extracted vertices exactly onto the isosurface defined by an implicit function, achieving machine precision accuracy. It uses Newton's method to minimize the distance to the zero-level set, ensuring all output vertices lie precisely on the surface.

### [Quadric Error Function (QEF) for Sharp Features](1604-quadric-error-function-qef-for-sharp-features.md)
This method relocates vertices in Dual Contouring to preserve sharp features (edges and corners) by minimizing a combined Quadratic Error Function (QEF) derived from intersection planes and supporting planes. It sets itself apart from standard QEF solvers by explicitly constructing supporting planes to stabilize the minimization process, thereby avoiding the numerical instabilities inherent in standard Quadric Error Metric (QEM) approaches. It builds on [Dual Contouring QEF Solver](1424-dual-contouring-qef-solver.md) by providing the specific geometric construction required for sharp feature adaptation [G].

### [QEF Data Accumulation](3712-qef-data-accumulation.md)
QEF Data Accumulation is a data structure and incremental algorithm for aggregating the components of a Quadratic Error Function (QEF) from multiple plane constraints without storing individual points and normals. It solves the problem of efficiently combining hermite data (point-normal pairs) from isosurface intersections into a compact least-squares representation suitable for vertex placement in [Dual Contouring](1424-dual-contouring-qef-solver.md). It sets itself apart from storing raw constraints by reducing $N$ plane equations to a fixed set of 10 floating-point values and 1 integer, enabling constant-time merging of QEFs from different spatial regions or refinement levels.

### [Mass Point Centering for Dual Contouring](3939-mass-point-centering-for-dual-contouring.md)
Mass Point Centering adjusts the linear system for dual contouring by centering the solution around the centroid of the sample points, improving numerical stability.

### [Brute-Force QEF Solver](4403-brute-force-qef-solver.md)
A method for solving the Quadratic Error Function (QEF) by performing a brute-force grid search over the unit cube $[0,1]^3$ to find the point with the minimum squared distance to a set of planes, rather than using a closed-form linear algebra solution.

### [QEF Solver Initialization](4722-qef-solver-initialization.md)
QEF Solver Initialization prepares the Quadratic Error Function (QEF) system for numerical solution by computing the centroid (mass point) and assembling the symmetric matrix $A^T A$ and vector $A^T b$. It serves as the bridge between raw plane constraint accumulation and the linear algebra solver. Unlike [Brute-Force QEF Solver](4403-brute-force-qef-solver.md) which may handle assembly differently, or [QEF Numerical Solvers](5027-qef-numerical-solvers.md) which focus on extracting $x$, this step constructs the specific linear system $(A^T A)x = A^T b$.

### [TRELLIS.2 QEF for Active Cube Vertex Positioning](9346-trellis-2-qef-for-active-cube-vertex-positioning.md)
TRELLIS.2 QEF is a vertex positioning method used in the preprocessing stage of the TRELLIS.2 framework. It solves the problem of determining the optimal position for dual vertices within active cubes identified by intersecting an input mesh, enabling the subsequent extraction of high-quality meshes via Dual Contouring. It distinguishes itself from standard Dual Contouring QEF solvers by explicitly incorporating boundary edge constraints and regularization terms to handle sharp features and intricate internal structures.

### [Regularized Dual Contouring](22812-regularized-dual-contouring.md)
Regularized Dual Contouring modifies the standard Dual Contouring QEF solver to prevent vertex solutions from exploding to distant locations when surface gradients are nearly coplanar. It sets itself apart from standard Dual Contouring by adding a centroid bias term to the optimization objective, distinguishing it from [Mass Point Centering for Dual Contouring](3939-mass-point-centering-for-dual-contouring.md) which uses the centroid directly as the vertex position, and from [Quadric Error Function (QEF) for Sharp Features](1604-quadric-error-function-qef-for-sharp-features.md) which focuses on feature preservation rather than numerical stability.

### Liang and Zhang Adaptive DC
An extension of the DC algorithm for adaptive triangular or tetrahedral mesh generation that guarantees a better angle range and generates interior and exterior meshes with conformal boundaries [S3]. It generates interior and exterior meshes with conformal boundaries [S3]. It uses a Quadtree or octree structure as its data structure [S3].

### Watertight Dual Contouring
An improvement of the original DC method to produce watertight and two-manifold surface meshes by addressing the limitation that the original DC produces only one vertex per grid cube [S3]. It decomposes an ambiguous grid cube into a maximum of 12 tetrahedral cells [S3]. It introduces polygon generation rules [S3].

## Operating characteristics
**Time and Memory Complexity:**
*   The solver operates per voxel cell. The QEF assembly is $O(k)$ where $k$ is the number of intersecting edges (max 12) [G]. The linear solve is $O(1)$ for a fixed $3 \times 3$ matrix [G].
*   Memory usage is proportional to the number of active cells and the size of the sparse voxel grid [G]. The `pad=1` requirement increases memory usage for sparse grids to ensure boundary consistency [S1, unofficial].

**Measured Performance:**
*   On NVIDIA GeForce RTX 4090, Dual Contouring achieves >230 M faces/s on sparse Fandisk CAD at $1024^3$ resolution (14.36 ms latency for 3,432,768 triangles) [S1, unofficial].
*   For pure quad output on the same hardware and resolution, throughput is 134 M quads/s (12.81 ms latency) [S1, unofficial].
*   Smaller resolutions show lower throughput due to overhead: e.g., 3.9 M faces/s for a $32^3$ Sphere SDF [S1, unofficial].

**Scaling:**
*   The method is highly parallelizable, as each cell's vertex placement is independent [G]. It is implemented using high-throughput CUDA kernels [S1, unofficial].
*   It supports fully differentiable backpropagation, allowing gradients to be computed directly into SDF values and color features [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Preserves sharp features (creases, apexes) better than Dual Marching Cubes [S1, unofficial]. Produces 100% watertight manifold topology ($\chi=2$) using Deterministic Cartesian Quadrant Slotting [S1, unofficial]. Supports both pure quad and triangle outputs [S1, unofficial].
*   **Limitations:** Single dual vertex per cell limitation means complex sub-voxel topology with multiple disconnected sheets inside a single voxel cell can share vertices (pinch points), leading to non-manifold geometry [S1, unofficial]. Normal dependence: trilinear gradient smoothing can blur razor-sharp edges if exact Hermite/triangle normals are not provided [S1, unofficial].

**When to use it and when not:**
*   Use it when sharp feature preservation is critical and watertight manifold topology is required [S1, unofficial].
*   Do not use it if the input geometry has complex sub-voxel topology that requires multiple vertices per cell, as the single-vertex constraint will fail [S1, unofficial].
*   Sparse voxel grids require `pad=1` to ensure all incident voxels are resident in GPU memory [S1, unofficial].

## Background
The Dual Contouring QEF Solver is based on the Dual Contouring algorithm introduced by Ju et al. in 2002 [S1, unofficial]. It improves upon the original method by using a QEF SVD solver to place vertices directly on sharp creases, addressing the rounding issues of earlier methods like Dual Marching Cubes [S1, unofficial]. The specific implementation details, such as Deterministic Cartesian Quadrant Slotting and Regularized SVD Truncation, are derived from recent implementations (e.g., conquer3d) that aim for high-performance, differentiable GPU execution [S1, unofficial].

## Sources
[S1] Implementation of Dual Marching Cubes, https://github.com/KhoiDOO/conquer3d/issues/3, fetched 2026-10-27 (unofficial)
[S2] isosurface, https://github.com/Lin20/isosurface, fetched 2026-10-29 (unofficial)
[S3] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
