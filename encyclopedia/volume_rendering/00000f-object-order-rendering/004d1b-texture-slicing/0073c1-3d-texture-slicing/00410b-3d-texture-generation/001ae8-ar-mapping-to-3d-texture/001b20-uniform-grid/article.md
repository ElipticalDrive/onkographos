# Uniform Grid

Also called: Uniform Mesh

## Overview
A uniform grid is a structured mesh where vertices are spaced uniformly along each axis, with geometry and micro-topology defined implicitly by boundary positions and vertex counts [S1, unofficial]. It maps scalar fields to a regular lattice for volume rendering, building on [AR mapping to 3D texture](884-ar-mapping-to-3d-texture.md) [G]. It differs from [Gradient-Isosurface Texture Packing](889-gradient-isosurface-texture-packing.md) and [Röttger et al. Rendering](938-r-ttger-et-al-rendering.md) by storing explicit scalar values on a regular lattice rather than packing gradients or using alternative rendering primitives [G]. Unlike unstructured meshes, it derives connectivity directly from index arithmetic rather than explicit storage [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `aabb_min` (minimum corner), `aabb_max` (maximum corner), extents ($N_x, N_y, N_z$), and `default_value` [S2, unofficial].
*   **Output:** Implicit geometry and a $(N_x, N_y, N_z)$ tensor of `float32` scalar values [S2, unofficial].

**Data Structures:**
The grid is defined by:
1.  `aabb_min`: `float3` (default `[-1, -1, -1]`) [S2, unofficial].
2.  `aabb_max`: `float3` (default `[1, 1, 1]`) [S2, unofficial].
3.  `x_ext`, `y_ext`, `z_ext`: Integer counts of vertices along each axis [S1, unofficial].
4.  `values`: A $(X, Y, Z)$ tensor of `float32` scalars, where $X=x\_ext, Y=y\_ext, Z=z\_ext$ [S2, unofficial].
5.  `points`: A $(X, Y, Z, 3)$ tensor of `float32` coordinates, computed from the bounding box and extents [S2, unofficial].

**Step-by-Step Construction:**
1.  **Initialize Bounds:** Set `aabb_min` and `aabb_max` to the provided corners or defaults `[-1, -1, -1]` and `[1, 1, 1]` [S2, unofficial].
2.  **Define Extents:** Determine integer vertex counts $N_x, N_y, N_z$ along each axis [S1, unofficial].
3.  **Compute Vertex Positions:** For each index $(i, j, k)$ where $0 \le i < N_x$, $0 \le j < N_y$, $0 \le k < N_z$, compute the 3D coordinate:
    $$
    P_{i,j,k}.x = \text{aabb\_min}.x + \frac{i}{\max(N_x-1, 1)} (\text{aabb\_max}.x - \text{aabb\_min}.x)
    $$
    $$
    P_{i,j,k}.y = \text{aabb\_min}.y + \frac{j}{\max(N_y-1, 1)} (\text{aabb\_max}.y - \text{aabb\_min}.y)
    $$
    $$
    P_{i,j,k}.z = \text{aabb\_min}.z + \frac{k}{\max(N_z-1, 1)} (\text{aabb\_max}.z - \text{aabb\_min}.z)
    $$
    [G]
4.  **Implicit Connectivity:** The connectivity of quadrilateral cells (or hexahedral volumes in 3D) is derived trivially from the indices [S1, unofficial]. Cell $(i, j, k)$ connects vertices $(i, j, k), (i+1, j, k), (i+1, j+1, k), (i, j+1, k)$ in 2D slices, extended to 3D volumes [S1, unofficial].
5.  **Initialize Values:** Set all scalar values in the $(X, Y, Z)$ tensor to `default_value` (default `float32` max) [S2, unofficial].
6.  **Update Values:** Accept a $(X, Y, Z)$ `float32` tensor to overwrite scalar values at specific grid points [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def create_uniform_grid(aabb_min, aabb_max, extents, default_value=float('inf')):
    """
    Creates a uniform grid structure.
    
    Args:
        aabb_min: tuple of 3 floats, min corner of bounding box.
        aabb_max: tuple of 3 floats, max corner of bounding box.
        extents: tuple of 3 ints (Nx, Ny, Nz), number of vertices along each axis.
        default_value: float, initial scalar value for all points.
        
    Returns:
        dict: Contains 'points' (Nx, Ny, Nz, 3) and 'values' (Nx, Ny, Nz).
    """
    Nx, Ny, Nz = extents
    values = [[[default_value for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    points = [[[None for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    
    dx = max(Nx - 1, 1)
    dy = max(Ny - 1, 1)
    dz = max(Nz - 1, 1)
    
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                points[i][j][k] = (
                    aabb_min[0] + (i / dx) * (aabb_max[0] - aabb_min[0]),
                    aabb_min[1] + (j / dy) * (aabb_max[1] - aabb_min[1]),
                    aabb_min[2] + (k / dz) * (aabb_max[2] - aabb_min[2])
                )
    return {'points': points, 'values': values}

def set_values(grid, new_values):
    """
    Updates the scalar values of the grid.
    
    Args:
        grid: dict from create_uniform_grid.
        new_values: 3D list/tensor of shape (Nx, Ny, Nz).
    """
    Nx, Ny, Nz = len(grid['points']), len(grid['points'][0]), len(grid['points'][0][0])
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                grid['values'][i][j][k] = new_values[i][j][k]
```

**Edge Cases and Pitfalls:**
*   **Degenerate Extents:** If any extent is 1, the linear interpolation formula divides by zero. The implementation uses $\max(N-1, 1)$ to clamp the denominator [G].
*   **Precision:** Using `float32` for coordinates and values may introduce quantization errors in large bounding boxes. Not given in the sources.

## Subtopics

### Recursive Grid
A recursive grid adapts to local density by subdividing cells that exceed a stopping criterion (e.g., containing more than $n$ objects or reaching maximum depth) [S3, unofficial]. It starts with a coarse grid and creates finer sub-grids on demand when a ray hits a cell that does not meet the stopping criteria [S3, unofficial]. The structure results in a $k^3$-ary tree, where each node can have up to $k^3$ children [S3, unofficial]. This approach reduces memory usage for sparse or unevenly distributed data compared to a single uniform grid [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Construction is $O(N_x N_y N_z)$ to compute coordinates and initialize values [G].
*   **Memory Complexity:** $O(N_x N_y N_z)$ for storing scalar values and optionally points [G].
*   **Performance:** Not given in the sources.
*   **Limitations:** Regular grids do not adapt well to different local densities of geometry, and large variance in object sizes makes average cell size a poor choice [S3, unofficial].

## Background
Uniform grids are widely used in applications where data is sampled on a uniform grid, such as digital terrain models and medical data including CT and MRI [S1, unofficial]. The concept of structured meshes, of which uniform grids are a subset, has been fundamental in computer graphics and scientific visualization for decades [G]. The recursive variant was discussed in the context of acceleration data structures for ray tracing [S3, unofficial].

## Sources
[S1] Multiresolution representation and compression of surfaces and volumes, https://doi.org/10.3929/ethz-a-004086690, fetched 2026-10-26 (unofficial)
[S2] GuangyanCai/isoext, https://github.com/GuangyanCai/isoext, fetched 2026-10-27 (unofficial)
[S3] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
