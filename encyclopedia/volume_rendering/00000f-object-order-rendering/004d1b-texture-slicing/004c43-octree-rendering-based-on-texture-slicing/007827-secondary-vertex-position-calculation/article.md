# Secondary Vertex Position Calculation

Also called: Boundary cell scaling, Offset calculation for transition regions

## Overview
This method calculates secondary vertex positions for boundary regular cells in an octree rendering pipeline to ensure geometric continuity when transition cells are rendered [S1, unofficial]. It scales the full-size boundary cell to a smaller size to allow space for one to three transition cells [S1, unofficial]. The approach modifies vertex coordinates via a projected offset to prevent surface deformation and flattened triangle strips in the transition zone [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Vertex coordinates $(x, y, z)$ in local block space; LOD index $k$; block size $s$; vertex normal $\mathbf{N}$ [S1, unofficial].
*   **Output:** Secondary vertex position $(x', y', z')$ [S1, unofficial].

**Data Structures**
Each vertex on the boundary of a low-resolution block stores two positions:
1.  **Primary position:** Used when transition cells are not rendered (original position) [S1, unofficial].
2.  **Secondary position:** Used when transition cells are rendered (calculated here) [S1, unofficial].
3.  **Face proximity indicator:** A three-component value indicating which faces of the block the vertex is near, used to determine if the secondary position is active [S1, unofficial].

**Parameters**
*   $k$: The LOD index of the transition [S1, unofficial].
*   $s$: The size of a block in one dimension measured in cells (e.g., $s=16$ for a $16 \times 16 \times 16$ block) [S1, unofficial].
*   $w(k)$: The width of transition cells for LOD index $k$, defined as $w(k) = 2^{k-2}$ [S1, unofficial].

**Steps**
1.  **Compute Offsets:** Calculate the offset vector $(\Delta x, \Delta y, \Delta z)$ for the vertex coordinates $(x, y, z)$ using the piecewise linear scaling function [S1, unofficial]. The formula for $\Delta x$ is:
    $$
    \Delta x = \begin{cases} 
    (1 - 2^{-k}x)w(k), & \text{if } x < 2^k \\
    0, & \text{if } 2^k \leq x \leq 2^k(s-1) \\
    (s-1 - 2^{-k}x)w(k), & \text{if } x > 2^k(s-1)
    \end{cases}
    $$
    Formulas for $\Delta y$ and $\Delta z$ are analogous, replacing $x$ with $y$ and $z$ respectively [S1, unofficial].
2.  **Project Offsets:** To prevent surface deformation (unwanted concavities) and flattened triangle strips, project the offset vector onto the tangent plane passing through the vertex's original position [S1, unofficial]. The new position $(x', y', z')$ is calculated as:
    $$
    \begin{bmatrix} x' \\ y' \\ z' \end{bmatrix} = \begin{bmatrix} x \\ y \\ z \end{bmatrix} + \mathbf{M} \begin{bmatrix} \Delta x \\ \Delta y \\ \Delta z \end{bmatrix}
    $$
    where $\mathbf{M}$ is the projection matrix:
    $$
    \mathbf{M} = \begin{bmatrix} 
    1 - N_x^2 & -N_x N_y & -N_z N_x \\ 
    -N_x N_y & 1 - N_y^2 & -N_y N_z \\ 
    -N_z N_x & -N_y N_z & 1 - N_z^2 
    \end{bmatrix}
    $$
    and $\mathbf{N} = (N_x, N_y, N_z)$ is the unit-length vertex normal [S1, unofficial].
3.  **Apply to Vertices:** Apply this calculation to all vertices generated for regular cells on the boundary of a low-resolution block [S1, unofficial]. It is also applied to vertices on half-resolution faces of transition cells along a block face with a transition [S1, unofficial]. Vertices on full-resolution faces of transition cells are not moved [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_secondary_vertex(x, y, z, normal, k, s):
    """
    Calculate secondary vertex position for boundary cells.
    
    Args:
        x, y, z: Original vertex coordinates in block space.
        normal: Tuple (Nx, Ny, Nz) of unit-length vertex normal.
        k: LOD index.
        s: Block size in cells.
        
    Returns:
        Tuple (x_prime, y_prime, z_prime) of new vertex position.
    """
    # Calculate transition width
    w_k = 2 ** (k - 2)
    
    # Calculate offsets for each dimension
    def calculate_offset(coord, dim_min, dim_max):
        """
        Calculate offset for a single coordinate.
        dim_min: 2^k
        dim_max: 2^k * (s - 1)
        """
        if coord < dim_min:
            return (1 - (2 ** -k) * coord) * w_k
        elif coord > dim_max:
            return ((s - 1) - (2 ** -k) * coord) * w_k
        else:
            return 0.0

    dim_min = 2 ** k
    dim_max = 2 ** k * (s - 1)
    
    delta_x = calculate_offset(x, dim_min, dim_max)
    delta_y = calculate_offset(y, dim_min, dim_max)
    delta_z = calculate_offset(z, dim_min, dim_max)
    
    # Extract normal components
    Nx, Ny, Nz = normal
    
    # Construct projection matrix M and apply to offset vector
    # M = [[1-Nx^2, -Nx*Ny, -Nz*Nx],
    #      [-Nx*Ny, 1-Ny^2, -Ny*Nz],
    #      [-Nz*Nx, -Ny*Nz, 1-Nz^2]]
    
    # Unrolled matrix-vector multiplication for clarity and efficiency
    term_x = (1 - Nx**2) * delta_x + (-Nx * Ny) * delta_y + (-Nz * Nx) * delta_z
    term_y = (-Nx * Ny) * delta_x + (1 - Ny**2) * delta_y + (-Ny * Nz) * delta_z
    term_z = (-Nz * Nx) * delta_x + (-Ny * Nz) * delta_y + (1 - Nz**2) * delta_z
    
    x_prime = x + term_x
    y_prime = y + term_y
    z_prime = z + term_z
    
    return (x_prime, y_prime, z_prime)
```

**Edge Cases and Pitfalls**
*   **Direct Addition:** Adding offsets directly to original positions without projection creates a flattened strip of triangles in the transition region and deforms the surface in regular cells, creating unwanted concavities [S1, unofficial].
*   **Full-Resolution Faces:** Vertices on the full-resolution faces of transition cells must not be moved by this calculation [S1, unofficial].
*   **Precision:** The calculation relies on the vertex normal being unit-length [S1, unofficial]. Non-unit normals will result in incorrect projection scaling [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Ensures seamless geometric continuity between different LOD levels in octree rendering without requiring complex topology changes or extra geometry generation [S1, unofficial].
*   **Limitations:** Requires storing two positions per vertex and additional metadata for face proximity, increasing vertex memory footprint [S1, unofficial].

## Background
This method is described in the paper "Voxel-Based Terrain for Real-Time Virtual Simulations" [S1, unofficial]. The technique is designed to handle large-scale terrain rendering using octrees with varying levels of detail, specifically addressing the artifacts that arise at the boundaries between different resolution levels [S1, unofficial].

## Sources
[S1] Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
