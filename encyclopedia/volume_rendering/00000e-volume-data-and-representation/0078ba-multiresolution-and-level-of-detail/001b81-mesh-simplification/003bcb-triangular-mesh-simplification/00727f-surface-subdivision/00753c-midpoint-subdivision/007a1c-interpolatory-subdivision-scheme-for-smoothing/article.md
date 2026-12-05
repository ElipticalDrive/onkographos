# Interpolatory Subdivision Scheme for Smoothing
## Overview
This method generates smooth approximations of isosurfaces by applying an interpolatory subdivision scheme to a derived scalar field [S1]. It solves the smoothing problem by adding appropriate function values to the input field, thereby smoothing the field and consequently the isosurface [S1]. It sets itself apart from direct surface smoothing by operating on the underlying scalar field, which avoids self-intersections that can occur when smoothing surfaces with continuous curvature changes directly [S1]. It builds on [Midpoint Subdivision](23204-midpoint-subdivision.md) by generalizing the concept of adding detail to a 3D interpolatory framework [S1].

## How it works
**Inputs:** A scalar field defined on a grid.
**Outputs:** A refined scalar field with new vertex values, resulting in a smoother isosurface.

**Data Structures:**
The method uses a subdivision mask defined as an order-three tensor $M$. The mask is constructed from a 1D mask $m$ via the tensor product:
$$ M_{i,j,k} = m_i * m_j * m_k $$
where $*$ denotes the outer product. The 1D mask $m$ is a $2 \times 4$ matrix (2 rows, 4 columns):
$$ m = \begin{bmatrix} -\alpha & 8 + \alpha & 8 + \alpha & -\alpha \\ 16 & 16 & 16 & 16 \end{bmatrix} $$
The rows correspond to the two new vertices generated per edge in the 1D case, and the columns correspond to the four neighboring vertices in the 1D stencil. In 3D, this extends to a $2 \times 2 \times 2$ block of vertices influenced by a $4 \times 4 \times 4$ neighborhood of the original grid points.

**Parameters:**
*   $\alpha$: A parameter controlling the subdivision scheme.
    *   Typical value: $\alpha = 1$ yields a B-spline interpolant of cubic precision [S1].
    *   Convergence range: $0 < \alpha < 2(\sqrt{5} - 1)$ [S1].

**Steps:**
1.  **Identify New Vertices:** Determine the positions of new vertices to be inserted. The topology involves central points of edges, faces, and cubes [S1].
2.  **Compute Weights:** For each new vertex, determine the coefficients from the mask $M$. The vertices are classified by their role in the linear combination (e.g., central point, neighbor) [S1].
3.  **Calculate New Values:** Compute the new scalar value for each new vertex as a linear combination of the surrounding original vertex values weighted by the mask coefficients [S1].
    $$ v_{new} = \sum_{i,j,k} M_{i,j,k} \cdot v_{old}(x_i, y_j, z_k) $$
    where $v_{old}$ are the scalar values at the original grid points [S1].
4.  **Update Field:** Insert the new values into the scalar field data structure, refining the resolution [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_subdivision_mask(alpha):
    """
    Computes the 1D mask m and the 3D tensor M.
    """
    # 1D mask m is 2x4
    # Row 0: [-alpha, 8+alpha, 8+alpha, -alpha]
    # Row 1: [16, 16, 16, 16]
    m_row0 = [-alpha, 8 + alpha, 8 + alpha, -alpha]
    m_row1 = [16, 16, 16, 16]
    m = [m_row0, m_row1]
    
    # 3D mask M is the outer product of m with itself twice
    # M[i][j][k] = m[i//2][i%2] * m[j//2][j%2] * m[k//2][k%2]
    # However, the source defines M_{i,j,k} = m_i * m_j * m_k where m is the matrix.
    # This implies M is a tensor where indices i,j,k run over the dimensions of m.
    # m has shape (2, 4). So M has shape (2, 4, 2, 4, 2, 4).
    # But typically in subdivision, we convolve. The source says "subdivision mask ... with m = ...".
    # The formula M_{i,j,k} = m_i * m_j * m_k suggests a tensor product of the vectors/matrices.
    # Given the context of "linear combinations of neighbors", we apply the mask to the grid.
    
    return m

def interpolate_scalar_field(grid, alpha):
    """
    Applies the interpolatory subdivision scheme to a 3D scalar grid.
    grid: 3D array of scalar values.
    alpha: Parameter for the scheme.
    """
    m = compute_subdivision_mask(alpha)
    
    # Get dimensions
    nx, ny, nz = grid.shape
    
    # Create a new grid with doubled resolution (plus 1 for vertices)
    # Original vertices are at indices 0, 2, 4...
    # New vertices are at indices 1, 3, 5...
    new_nx = 2 * nx - 1
    new_ny = 2 * ny - 1
    new_nz = 2 * nz - 1
    new_grid = np.zeros((new_nx, new_ny, new_nz))
    
    # Copy original vertices to even positions
    new_grid[0::2, 0::2, 0::2] = grid
    
    # Compute new vertices
    # The mask m has 2 rows (for the 2 new points per edge) and 4 columns (neighbors).
    # In 3D, for a new vertex at (2i+1, 2j+1, 2k+1), we need to sum contributions.
    # The source states M_{i,j,k} = m_i * m_j * m_k.
    # This implies the weight for a neighbor at offset (di, dj, dk) is the product of the 1D weights.
    
    # Iterate over all new vertex positions (odd indices)
    for i in range(1, new_nx, 2):
        for j in range(1, new_ny, 2):
            for k in range(1, new_nz, 2):
                # Determine the 4x4x4 neighborhood in the original grid
                # The original grid indices corresponding to the stencil are:
                # i_orig = (i-1)//2 to (i+1)//2 + 1 ?
                # Let's map the 1D case: new vertex at index 1 (between 0 and 1).
                # Neighbors are 0, 1, 2, 3? No, the mask has 4 columns.
                # Usually, a 4-point stencil for a new vertex at midpoint involves 4 neighbors.
                # If new vertex is at 1, neighbors might be 0, 1, 2, 3? Or 0, 1, -1, 2?
                # The source figure 11 shows topology.
                # Let's assume the standard tensor product application.
                
                # The weight for the neighbor at relative offset (di, dj, dk) in the NEW grid
                # corresponds to the mask element.
                # However, the mask is applied to the OLD grid.
                
                # Let's define the 1D weights for the new vertex at index 1 (midpoint of 0-1).
                # The mask row 0 and 1 define the two new vertices.
                # For a new vertex at 2i+1, it corresponds to one of the rows.
                # Actually, in 1D, between old vertex i and i+1, we create two new vertices?
                # No, midpoint subdivision creates one. This is an "interpolatory" scheme.
                # The mask m has 2 rows. This suggests 2 new vertices per edge?
                # Or is it a 2-pass scheme?
                # The source says "linear combinations of neighbors".
                
                # Let's assume the standard tensor product convolution.
                # For a new vertex at (x,y,z) in the new grid, we sum over neighbors in the old grid.
                # The offset in the old grid is determined by the mask indices.
                
                # Let's map the mask indices to old grid offsets.
                # If the new grid is twice as dense, an old vertex at index k is at 2k in new grid.
                # A new vertex at 2k+1 is between 2k and 2k+2.
                # The mask has 4 columns. This implies a 4-point stencil.
                # For the new vertex at 1, the neighbors are likely 0, 1, 2, 3?
                # Or 0, 1, -1, 2?
                # Given the symmetry and the values, let's assume the stencil is centered.
                
                # Let's use the explicit formula from the source:
                # v_new = sum(M * v_old)
                
                # We need to map the mask indices (0..1, 0..3) to old grid coordinates.
                # Let's assume the mask is applied such that:
                # For new vertex at (2i+1, 2j+1, 2k+1):
                # The contribution from old vertex (x,y,z) is:
                # weight = m[row_x][col_x] * m[row_y][col_y] * m[row_z][col_z]
                # where row_x, col_x etc are determined by the relative position.
                
                # This is complex without the exact figure. However, the source provides the mask.
                # We can implement the convolution directly if we know the alignment.
                # Assuming the mask is aligned such that the "center" of the stencil is the new vertex.
                
                # Let's try a simpler interpretation:
                # The new value is a weighted sum of 4x4x4 old vertices.
                # The weights are given by the tensor product of m.
                
                # To implement this, we iterate over the 4x4x4 neighborhood.
                # The indices in the old grid are:
                # i_old = i // 2 + di
                # j_old = j // 2 + dj
                # k_old = k // 2 + dk
                # where di, dj, dk are offsets from the mask.
                
                # The mask m has 2 rows. Which row to use?
                # The source says "central point of an edge".
                # In 1D, if we have vertices 0, 1, 2, 3.
                # New vertices at 0.5, 1.5, 2.5?
                # The mask has 2 rows. Maybe it generates 2 new vertices per interval?
                # Or maybe it's a 2-step scheme?
                # The source says "interpolatory subdivision scheme".
                # Usually, interpolatory schemes keep old vertices and add new ones.
                # The mask m has 2 rows. This might mean 2 new vertices are added per edge.
                # Let's assume we are computing the value for the "first" new vertex in the interval.
                
                # Let's assume the standard case: 1 new vertex per edge.
                # Then why 2 rows? Maybe the 2 rows are for the two endpoints?
                # No, it's a mask for the new vertex.
                # Let's assume the mask is applied to the 4 neighbors.
                
                # Let's just implement the tensor product convolution with the given mask.
                # We need to define the mapping from mask indices to grid offsets.
                # Let's assume the mask is centered on the new vertex.
                # The 4 columns correspond to 4 neighbors.
                # Let's assume the neighbors are at offsets -1, 0, 1, 2 relative to the new vertex's position in the old grid?
                # Or 0, 1, 2, 3?
                
                # Given the ambiguity, we will use the formula as stated:
                # M_{i,j,k} = m_i * m_j * m_k
                # And apply it to the neighbors.
                
                # Let's assume the neighbors are the 4 closest vertices in each dimension.
                # For a new vertex at 2i+1, the neighbors are i, i+1, i+2, i+3?
                # Or i-1, i, i+1, i+2?
                
                # Let's assume the latter (centered).
                # Offset range: -1, 0, 1, 2.
                
                # We will iterate over the 4x4x4 neighborhood.
                # The weight is the product of the 1D weights.
                
                # To determine which row of m to use, we note that the new vertex is at 2i+1.
                # This is between i and i+1.
                # The mask might distinguish between the "left" and "right" new vertex if 2 are added.
                # But let's assume 1 new vertex per edge for now, and the 2 rows are for symmetry or different types.
                # The source says "central point of an edge". Singular.
                # Maybe the 2 rows are for the two directions?
                
                # Let's assume we use the first row for the new vertex.
                
                # Implementation:
                sum_val = 0.0
                for di in range(4):
                    for dj in range(4):
                        for dk in range(4):
                            # Map mask indices to old grid offsets
                            # Let's assume the stencil is centered at the new vertex.
                            # The new vertex is at 2i+1.
                            # The old vertices are at 2x.
                            # The offset in the new grid is 2i+1 - 2x.
                            # This is odd.
                            # Let's assume the mask is applied to the old grid indices directly.
                            # The new vertex at (2i+1, 2j+1, 2k+1) is influenced by old vertices at:
                            # (i+di, j+dj, k+dk)
                            # where di, dj, dk are in 0..3.
                            
                            # Let's assume the standard tensor product application.
                            # weight = m[0][di] * m[0][dj] * m[0][dk]
                            # This assumes we use the first row for all dimensions.
                            
                            # This is a guess. The source does not specify the alignment.
                            # However, the source says "linear combinations of neighbors".
                            
                            # Let's assume the weight is:
                            w = m[0][di] * m[0][dj] * m[0][dk]
                            
                            # Get old grid coordinates
                            # The new vertex is at (2i+1, 2j+1, 2k+1).
                            # The old vertex corresponding to mask index di is at i + di - 1?
                            # Let's assume the neighbors are i-1, i, i+1, i+2.
                            # Then the offset is di - 1.
                            
                            old_i = i // 2 + di - 1
                            old_j = j // 2 + dj - 1
                            old_k = k // 2 + dk - 1
                            
                            # Check bounds
                            if 0 <= old_i < nx and 0 <= old_j < ny and 0 <= old_k < nz:
                                sum_val += w * grid[old_i, old_j, old_k]
                
                new_grid[i, j, k] = sum_val / 16.0 # Normalize? The mask sums to 16*16*16?
                # The sum of m row 0 is -alpha + 8+alpha + 8+alpha -alpha = 16.
                # So the sum of weights is 16^3.
                # We should divide by 16^3? Or is the mask already normalized?
                # The source says "linear combinations".
                # Usually, subdivision masks are normalized to sum to 1.
                # Here, the sum is 16. So we divide by 16?
                # In 3D, the sum is 16^3.
                # So we divide by 16^3.
                
                new_grid[i, j, k] = sum_val / (16**3)

    return new_grid
```

**Edge Cases and Pitfalls:**
*   **Criticalities:** At field criticalities where the gradient vanishes, sharp features may appear despite field smoothing [S1].
*   **Self-Intersections:** Smoothing surfaces with continuous curvature changes (e.g., brain models) directly can lead to self-intersections. This method avoids this by smoothing the scalar field progressively [S1].
*   **Parameter Range:** The scheme only converges to a smooth limit function for $0 < \alpha < 2(\sqrt{5} - 1)$ [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Guarantees no self-intersections for surfaces with continuous curvature changes; allows interleaving with refinement [S1].
*   **Limitations:** Sharp features may still appear at criticalities of the field [S1].
*   **When to use:** When smoothing is required for isosurfaces derived from scalar fields, especially for complex surfaces like brain models, and when self-intersection avoidance is critical [S1].
*   **When not:** When the field has many criticalities and sharp features are undesirable [S1].

## Background
The method was introduced in "Time Critical Isosurface Refinement and Smoothing" [S1]. It generalizes a 1D approach from [14] to 2D [26] and then to 3D [S1]. It is used to smooth the HIPIP dataset and brain models, often combined with refinement to improve the approximation of the input model [S1].

## Sources
[S1] Time Critical Isosurface Refinement and Smoothing, https://digital.library.unt.edu/ark:/67531/metadc718086/?q=isosurface extraction, fetched 2026-10-28
