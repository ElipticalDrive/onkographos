# Classical Dual Contouring with Estimated Normals

Also called: DC-est (Classical Dual Contouring with estimated normals)

## Overview
Classical Dual Contouring with Estimated Normals (DC-est) is a surface extraction method that generates a mesh from a Signed Distance Field (SDF) by placing a single vertex per intersecting grid cell and determining its position via Quadratic Error Function (QEF) minimization [S1]. It distinguishes itself from standard Dual Contouring by estimating the Hermite data (normals) directly from the SDF gradient rather than relying on pre-computed or analytic normals, making it suitable for implicit surfaces where explicit normal data is unavailable [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D grid of Signed Distance Field (SDF) values at resolution $N^3$ (typically $64^3$ or $128^3$) [S1].
*   **Output:** A triangular mesh representing the isosurface $f(x)=0$ [G].

**Data Structures:**
*   **Grid:** A 3D array `SDF[x][y][z]` storing scalar distance values [G].
*   **Vertex:** A 3D position vector $v$ [G].
*   **QEF System:** A $3 \times 3$ symmetric matrix $M$ and a 3D vector $b$ for each cell [G].

**Steps:**
1.  **Grid Iteration:** Iterate over every grid cell $(i, j, k)$ in the domain [G].
2.  **Intersection Detection:** Determine if the cell intersects the isosurface by checking the signs of the SDF values at the 8 corners of the cell [G]. If signs differ, the cell is active [G].
3.  **Edge Intersection and Normal Estimation:** For each of the 12 edges of the cell, check if the isosurface crosses it (signs of endpoints differ) [G]. If an edge is crossed, calculate the intersection point $p_i$ using linear interpolation [G]. Let the edge endpoints be $c_0$ and $c_1$ with SDF values $d_0$ and $d_1$. The intersection parameter $t$ is:
    $$ t = \frac{d_0}{d_0 - d_1} $$
    $$ p_i = c_0 + t (c_1 - c_0) $$
    Estimate the normal $n_i$ at the intersection point by computing the gradient of the SDF at the nearest grid vertex or by central differences over the SDF grid [S1]. Let $g$ be the gradient vector at the relevant grid point. The unit normal is:
    $$ n_i = \frac{g}{\|g\|} $$
    If the gradient is zero, the normal is undefined; a fallback such as the edge direction or a default normal is required [G].
4.  **QEF Assembly:** For the current cell, initialize $M = 0_{3\times3}$ and $b = 0_3$ [G]. For each active edge $i$ with intersection $p_i$ and estimated normal $n_i$:
    $$ M \leftarrow M + n_i n_i^T $$
    $$ b \leftarrow b + (n_i \cdot p_i) n_i $$
5.  **Vertex Placement:** Solve the linear system $M v = b$ for $v$ [G]. If $M$ is singular (e.g., all normals are parallel), the system cannot be solved uniquely. A common fallback is to use the cell center [G]. Clamp $v$ to the bounding box of the current cell to ensure it remains within the voxel [G].
6.  **Mesh Construction:** Connect the placed vertices within the cell to form triangles. The connectivity pattern depends on the specific dual contouring topology used (e.g., based on the edge intersection configuration) [G].

**Formulas:**
*   **QEF:** $E(v) = \sum_{i} (n_i \cdot (v - p_i))^2$, where $v$ is the vertex position, $p_i$ is the intersection point, and $n_i$ is the unit normal vector at that point [G].
*   **Linear System:** $M v = b$, where $M = \sum_i n_i n_i^T$ is a $3 \times 3$ symmetric matrix and $b = \sum_i (n_i \cdot p_i) n_i$ is a 3D vector [G].

**Parameters:**
*   **Resolution:** Grid resolution $N$. Typical values: $64^3$, $128^3$ [S1].
*   **Gradient Method:** Local differentiation over the SDF [S1].

**Edge Cases and Pitfalls:**
*   **Sharp Features:** Normal estimation via SDF gradients is not expected to be accurate near sharp features, potentially leading to surface artifacts [S1].
*   **Thin Sheets:** The method may fail to recover parts of the ground truth shape that are thinner than one voxel, similar to other grid-based methods [S1].
*   **Singularity:** If the gradient is zero or normals are degenerate, the QEF solver may fail or produce unstable results [G].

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

## Subtopics

### [Radial Dual Contouring](17425-radial-dual-contouring.md)
Radial Dual Contouring (RadialDC) is a method for large-scale world mesh generation that extends Classical Dual Contouring with Dynamic Voxel Sizing and Dynamic Voxel Density Evaluation. It solves the performance bottleneck of generating massive, high-detail terrains by adapting voxel resolution and density function complexity based on the distance from a central player position. Unlike standard Dual Contouring, which uses a uniform grid, RadialDC ensures a crack-free mesh by generating voxels radially outward from a high-detail center, allowing for seamless regeneration as the player moves. Choose it when generating large-scale terrains where uniform grid resolution is too expensive.

### [Dual Contouring with Root Finding and Analytic Normals](18740-dual-contouring-with-root-finding-and-analytic-normals.md)
A dual contouring variant that improves feature crispness by using root finding to locate exact surface crossings on edges and computing normals analytically at those points, rather than interpolating or using grid-based approximations. It builds on [Classical Dual Contouring with Estimated Normals](5802-classical-dual-contouring-with-estimated-normals.md) by replacing grid-based or interpolated normals with analytic normals derived from the closest brush point. Choose it when high-fidelity normal estimation at sharp features is critical.

### Dual Contouring Boundary Cap
A technique to make the Dual Contouring (DC) mesher produce a watertight, print-ready solid by capping open boundaries where the surface crosses the sample-cube face, similar to Marching Cubes after boundary sealing [S2, unofficial].
*   **Definition:** A post-processing or integrated step that seals open boundaries in the DC output [S2, unofficial].
*   **Steps:**
    1.  March an extra ring of padding cells against a virtual outside shell over the padded cell space $[-1, n]$ [S2, unofficial].
    2.  For box-face crossings, place cell vertices flush at the face [S2, unofficial].
    3.  Connect the capped vertices using extended edge-quad loops to form the cap geometry [S2, unofficial].
*   **Parameters:** `capBoundary`: A boolean flag controlling whether the boundary cap is applied. Default is true (on) [S2, unofficial].
*   **Pitfalls:** When the surface is strictly interior (all shell corners are outside), the cap acts as a no-op, producing byte-identical output to the uncapped version [S2, unofficial].
*   **Comparison:** Unlike the original DC implementation which shipped as an interior mesher leaving open boundaries, this method ensures the output is a closed solid suitable for 3D printing [S2, unofficial].
*   **Usage:** Used in the Fracturing Fog application's `DualContourMesher.Build` and exported via `UserBulbMeshExporter.ExportDualContouring` [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of grid cells $O(N^3)$, as each cell is processed independently [G].
*   **Memory Complexity:** Linear with respect to the grid size $O(N^3)$ for storing the SDF and intermediate data [G].
*   **Measured Performance:** On resolutions of $64^3$ and $128^3$, DC-est produces results similar to or slightly better than Marching Cubes 33 (MC33) in terms of Chamfer Distance (CD) and F1 score [S1].
*   **Strengths:** Handles implicit surfaces well [S1]. Produces watertight meshes when the boundary cap is enabled [S2, unofficial].
*   **Limitations:** Normal estimation accuracy is low near sharp features, leading to surface artifacts [S1]. Cannot recover thin structures thinner than one voxel [S1].
*   **When to use:** Use when working with SDF inputs where analytic normals are not available [S1]. Use when a watertight mesh is required and the boundary cap is enabled [S2, unofficial].
*   **When not to use:** Do not use when high-fidelity normal estimation at sharp features is critical [S1]. Do not use when the input contains very thin details [S1].

## Background
Classical Dual Contouring with Estimated Normals (DC-est) is a variant of the Dual Contouring algorithm that adapts the method for Signed Distance Fields [S1]. It was evaluated in the context of Neural Dual Contouring, where it served as a baseline for comparison against neural-based surface extraction methods [S1]. The method relies on the principle of minimizing a Quadratic Error Function (QEF) to place vertices, a technique pioneered in the original Dual Contouring paper by Ju et al. [G]. The specific implementation of estimating normals via local differentiation over the SDF grid is described in the Neural Dual Contouring paper [S1].

## Sources
[S1] Neural Dual Contouring, https://arxiv.org/abs/2202.01999v3, fetched 2026-10-26
[S2] feat(export): boundary cap for dual contouring (roadmap S9, #391), https://github.com/AloneButUnsober/FracturingFog/pull/448, fetched 2026-10-28 (unofficial)
