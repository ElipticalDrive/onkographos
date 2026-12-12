# Dual Contouring QEF Solver

Also called: Dual Contouring QEF Solver Implementation, QEF Solver for Dual Contouring, QEF Solving

## Overview
The Dual Contouring QEF Solver places a single dual vertex per grid cell intersecting an isosurface by minimizing a Quadratic Error Function (QEF) derived from Hermite data (intersection points and normals) [S1, unofficial]. It solves the problem of preserving sharp geometric features (creases, apexes, mechanical corners) that standard marching cubes methods tend to round [S1, unofficial]. It sets itself apart from siblings like Dual Marching Cubes by placing vertices directly on sharp creases via QEF SVD, whereas DMC rounds corners slightly toward the isosurface level-set [S1, unofficial].

## How it works
**Inputs:**
- A discretized domain (regular grid) where each cell contains scalar values or occupancy states [G].
- For each active cell (intersecting the isosurface):
  - `cell_min`, `cell_max`: The 3D bounds of the voxel [G].
  - `intersections`: A list of plane constraints, where each constraint is a tuple $(p_e, n_e)$ consisting of the intersection point $p_e$ and the unit normal vector $n_e$ at that point on the cell edges [G].
  - Optional: `grid_normals` for exact Hermite/triangle normals to avoid trilinear gradient smoothing [S1, unofficial].

**Outputs:**
- A single vertex position $v_c$ for the cell, clamped to the cell boundaries [G].
- Topology information for connecting vertices into quads or triangles (handled by the parent Dual Contouring logic, but the solver provides the vertex position) [S1, unofficial].

**Data Structures:**
- The QEF is represented by a $3 \times 3$ symmetric positive semi-definite matrix $M$ and a 3D vector $rhs$ [G].
- $M = A^T A$, where $A$ is a matrix with rows $n_e^T$ [G].
- $rhs = A^T b$, where $b$ is a vector with entries $n_e \cdot p_e$ [G].

**Algorithm Steps:**
1. **Accumulate QEF Components:** Initialize $M$ as a $3 \times 3$ zero matrix and $rhs$ as a 3D zero vector [G]. For each intersection $(p_e, n_e)$ in the cell:
   - Compute the dot product $d = n_e \cdot p_e$ [G].
   - Update $M$ and $rhs$ by adding the outer product $n_e n_e^T$ to $M$ and the scaled normal $d \cdot n_e$ to $rhs$ [G].
   - Specifically, for $i, j \in \{0, 1, 2\}$:
     $$ M_{ij} \leftarrow M_{ij} + n_{e,i} n_{e,j} $$
     $$ rhs_i \leftarrow rhs_i + (n_e \cdot p_e) n_{e,i} $$

2. **Solve Linear System:** Solve the system $M v_c = rhs$ for $v_c$ [G].
   - **Regularization:** If the matrix $M$ is singular or ill-conditioned (normals are nearly coplanar), apply Regularized SVD Truncation [S1, unofficial].
   - Compute the Singular Value Decomposition (SVD) of the system matrix using a Jacobi $3 \times 3$ symmetric eigensolver [S1, unofficial].
   - Identify singular values $\sigma_i$. If $\sigma_i < 0.01 \sigma_{\max}$, clamp or truncate these small singular values [S1, unofficial].
   - Apply mass-centroid regularization to prevent the dual vertex from drifting outside the voxel boundary [S1, unofficial].
   - If the system is deemed unsolvable (e.g., pivot too small in Gaussian elimination), fallback to the cell center [G].

3. **Clamp Vertex:** Clamp the resulting vertex position $v_c$ to the voxel boundaries $[cell\_min, cell\_max]$ to ensure it remains within the voxel [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solve_qef_vertex(cell_min, cell_max, intersections):
    """
    Solves the QEF for a single voxel cell.
    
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
            
    # Solve M v = rhs using Gaussian elimination with partial pivoting [G]
    # Augmented matrix [M | rhs]
    aug = [M[i][:] + [rhs[i]] for i in range(3)]
    
    for i in range(3):
        # Partial pivoting
        pivot_idx = i + max(range(i, 3), key=lambda k: abs(aug[k][i]))
        aug[i], aug[pivot_idx] = aug[pivot_idx], aug[i]
        
        pivot = aug[i][i]
        
        # Check for singularity/ill-conditioning
        if abs(pivot) < 1e-12:
            # Fallback to cell center if singular [G]
            # Note: In production, Regularized SVD Truncation [S1, unofficial] might be used here
            return [(cell_min[i] + cell_max[i]) / 2.0 for i in range(3)]
            
        # Normalize pivot row
        for j in range(i, 4):
            aug[i][j] /= pivot
            
        # Eliminate other rows
        for k in range(3):
            if k != i:
                factor = aug[k][i]
                for j in range(i, 4):
                    aug[k][j] -= factor * aug[i][j]
                    
    # Extract solution
    v = [aug[i][3] for i in range(3)]
    
    # Clamp to cell bounds [G]
    clamped_v = [max(cell_min[i], min(cell_max[i], v[i])) for i in range(3)]
    
    return clamped_v
```

**Parameters:**
- `quad_split`: Boolean flag. If `True`, applies Delaunay max-min angle splitting to convert output quads into triangles. If `False`, outputs pure quadrilateral meshes [S1, unofficial].
- `pad`: Boundary padding for sparse voxel grids. Set to 1 to ensure all 4 incident voxels surrounding sign-crossing edges are present in GPU memory [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Singularity:** If normals are collinear or coplanar, $M$ becomes singular. Regularized SVD Truncation is required [S1, unofficial].
- **Multiple Sheets:** The method places only one dual vertex per cell. Complex sub-voxel topology with multiple disconnected sheets inside a single voxel can lead to non-manifold geometry (pinch points) [S1, unofficial].
- **Normal Dependence:** Trilinear gradient smoothing across $C^0$ slope discontinuities can blur razor-sharp knife edges. Exact Hermite/triangle normals must be passed via `grid_normals` to avoid this [S1, unofficial].
- **Boundary Padding:** On sparse voxel grids, `pad=1` is required to ensure all incident voxels are present [S1, unofficial].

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
An extension of the DC algorithm for adaptive triangular or tetrahedral mesh generation that guarantees a better angle range and generates interior and exterior meshes with conformal boundaries [S3]. It uses a quadtree or octree structure [S3].

### Watertight Dual Contouring
An improvement of the original DC method to produce watertight and two-manifold surface meshes by addressing the limitation that the original DC produces only one vertex per grid cube [S3]. It decomposes an ambiguous grid cube into a maximum of 12 tetrahedral cells and introduces polygon generation rules [S3].

## Operating characteristics
- **Time Complexity:** The QEF assembly is $O(N)$ where $N$ is the number of intersecting edges per cell (typically 3-6) [G]. The SVD or Gaussian elimination solution is $O(1)$ for a fixed $3 \times 3$ system [G].
- **Memory Complexity:** $O(1)$ per cell for the QEF matrix and vector [G].
- **Performance:** On NVIDIA GeForce RTX 4090, Dual Contouring achieves >230 M faces/s on sparse Fandisk CAD at $1024^3$ resolution (14.36 ms latency for 3,432,768 triangles) [S1, unofficial].
- **Strengths:** Preserves sharp features better than Dual Marching Cubes [S1, unofficial]. Produces 100% watertight manifold topology with Deterministic Cartesian Quadrant Slotting [S1, unofficial]. Fully differentiable [S1, unofficial].
- **Limitations:** Single dual vertex per cell limitation can cause non-manifold geometry in complex sub-voxel topology [S1, unofficial]. Requires exact normals for sharp features [S1, unofficial]. Brute-force QEF solvers are inefficient and often disabled in 3D implementations [S2, unofficial].

## Background
Dual Contouring was introduced by Ju et al. in 2002 [S1, implied by comparison, unofficial]. It is used for isosurface extraction from volumetric data, particularly in CAD and medical imaging, where sharp feature preservation is critical [S1, unofficial]. The method has been extended to adaptive mesh generation (Liang and Zhang) and watertight manifold generation (Rashid et al.) [S3].

## Sources
[S1] Implementation of Dual Marching Cubes, https://github.com/KhoiDOO/conquer3d/issues/3, fetched 2026-10-27 (unofficial)
[S2] isosurface, https://github.com/Lin20/isosurface, fetched 2026-10-29 (unofficial)
[S3] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
