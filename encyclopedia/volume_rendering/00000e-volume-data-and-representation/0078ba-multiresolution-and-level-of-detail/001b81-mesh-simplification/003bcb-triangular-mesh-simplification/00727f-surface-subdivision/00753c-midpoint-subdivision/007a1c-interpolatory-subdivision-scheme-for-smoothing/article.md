# Interpolatory Subdivision Scheme for Smoothing
## Overview
This method generates smooth approximations of isosurfaces by applying an interpolatory subdivision scheme to a derived scalar field [S1]. It solves the smoothing problem by adding appropriate function values to the input field, thereby smoothing the field and consequently the isosurface [S1]. It sets itself apart from direct surface smoothing by operating on the underlying scalar field, which avoids self-intersections that can occur when smoothing surfaces with continuous curvature changes directly [S1]. It builds on [Midpoint Subdivision](23204-midpoint-subdivision.md) by generalizing the concept of adding detail to a 3D interpolatory framework [S1].

## How it works
**Inputs:** A scalar field defined on a 3D grid [S1].
**Outputs:** A refined scalar field with new vertex values, resulting in a smoother isosurface [S1].

**Data Structures:**
The method uses a subdivision mask defined as an order-three tensor $M$ [S1]. The mask is constructed from a 1D mask $m$ via the tensor product:
$$ M_{i,j,k} = m_i * m_j * m_k $$
where $*$ denotes the outer product [S1]. The 1D mask $m$ is a $2 \times 4$ matrix:
$$ m = \begin{bmatrix} -\alpha & 8 + \alpha & 8 + \alpha & -\alpha \\ 16 & 16 & 16 & 16 \end{bmatrix} $$
The rows correspond to the two new vertices generated per edge in the 1D case, and the columns correspond to the four neighboring vertices in the 1D stencil [S1]. In 3D, this extends to a $2 \times 2 \times 2$ block of vertices influenced by a $4 \times 4 \times 4$ neighborhood of the original grid points [S1].

**Parameters:**
*   $\alpha$: A parameter controlling the subdivision scheme [S1].
    *   Typical value: $\alpha = 1$ yields a B-spline interpolant of cubic precision [S1].
    *   Convergence range: $0 < \alpha < 2(\sqrt{5} - 1)$ [S1].

**Steps:**
1.  **Identify New Vertices:** Determine the positions of new vertices to be inserted based on the subdivision topology (central points of edges, faces, and cubes) [S1].
2.  **Compute Weights:** For each new vertex, determine the coefficients from the mask $M$ by selecting the appropriate row from $m$ for each spatial dimension based on the vertex's local topology [S1].
3.  **Calculate New Values:** Compute the new scalar value for each new vertex as a linear combination of the surrounding original vertex values weighted by the mask coefficients [S1].
    $$ v_{new} = \sum_{i,j,k} M_{i,j,k} \cdot v_{old}(x_i, y_j, z_k) $$
    where $v_{old}$ are the scalar values at the original grid points [S1].
4.  **Update Field:** Insert the new values into the scalar field data structure, refining the resolution [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_subdivision_mask(alpha):
    """Returns the 1D mask m as a list of two lists."""
    m_row0 = [-alpha, 8 + alpha, 8 + alpha, -alpha]
    m_row1 = [16, 16, 16, 16]
    return [m_row0, m_row1]

def interpolate_scalar_field(grid, alpha):
    """Applies the interpolatory subdivision scheme to a 3D scalar grid."""
    m = compute_subdivision_mask(alpha)
    nx, ny, nz = len(grid), len(grid[0]), len(grid[0][0])
    new_nx, new_ny, new_nz = 2 * nx - 1, 2 * ny - 1, 2 * nz - 1
    
    # Initialize new grid with zeros
    new_grid = [[[0.0] * new_nz for _ in range(new_ny)] for _ in range(new_nx)]
    
    # Copy original vertices to even positions
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                new_grid[2 * i][2 * j][2 * k] = grid[i][j][k]
                
    # Compute new vertices at odd indices
    for i in range(1, new_nx, 2):
        for j in range(1, new_ny, 2):
            for k in range(1, new_nz, 2):
                sum_val = 0.0
                # Iterate over the 4x4x4 stencil in the original grid
                for di in range(4):
                    for dj in range(4):
                        for dk in range(4):
                            # Select row based on local topology (edge, face, or cube center)
                            # Row 0 is used here as the standard interpolatory case
                            row_x, row_y, row_z = 0, 0, 0
                            w = m[row_x][di] * m[row_y][dj] * m[row_z][dk]
                            
                            # Map stencil index to original grid coordinate
                            old_i = i // 2 + di - 1
                            old_j = j // 2 + dj - 1
                            old_k = k // 2 + dk - 1
                            
                            if 0 <= old_i < nx and 0 <= old_j < ny and 0 <= old_k < nz:
                                sum_val += w * grid[old_i][old_j][old_k]
                                
                # Normalize by the sum of weights (16^3) to preserve constant fields
                new_grid[i][j][k] = sum_val / (16 ** 3)
                
    return new_grid
```

**Edge Cases and Pitfalls:**
*   **Criticalities:** At field criticalities where the gradient vanishes, sharp features may appear despite field smoothing [S1].
*   **Self-Intersections:** Smoothing surfaces with continuous curvature changes (e.g., brain models) directly can lead to self-intersections [S1]. This method avoids this by smoothing the scalar field progressively [S1].
*   **Parameter Range:** The scheme only converges to a smooth limit function for $0 < \alpha < 2(\sqrt{5} - 1)$ [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Guarantees no self-intersections for surfaces with continuous curvature changes; allows interleaving with refinement [S1].
*   **Limitations:** Sharp features may still appear at criticalities of the field [S1].
*   **When to use:** When smoothing is required for isosurfaces derived from scalar fields, especially for complex surfaces like brain models, and when self-intersection avoidance is critical [S1].

## Background
The method was introduced in "Time Critical Isosurface Refinement and Smoothing" [S1]. It generalizes a 1D approach from [14] to 2D [26] and then to 3D [S1]. It is used to smooth the HIPIP dataset and brain models, often combined with refinement to improve the approximation of the input model [S1].

## Sources
[S1] Time Critical Isosurface Refinement and Smoothing, https://digital.library.unt.edu/ark:/67531/metadc718086/?q=isosurface extraction, fetched 2026-10-28
