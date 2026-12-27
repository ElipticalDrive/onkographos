# Uniform Grid
Also called: Uniform Mesh

## Overview
A uniform grid is a structured mesh where vertices are spaced uniformly along each axis [S1, unofficial]. It maps scalar fields to a regular lattice for volume rendering, building on [AR mapping to 3D texture](884-ar-mapping-to-3d-texture.md) [G]. It differs from [Gradient-Isosurface Texture Packing](889-gradient-isosurface-texture-packing.md) and [Röttger et al. Rendering](938-r-ttger-et-al-rendering.md) by storing explicit scalar values on a regular lattice rather than packing gradients or using alternative rendering primitives [G]. The geometry is specified by the positions of the minimum and maximum vertices and the number of vertices along each axis [S1, unofficial].

## How it works
**Inputs and Outputs:** Not given in the sources.

**Data Structures:**
The grid is defined by the positions of the minimum vertex $(x_0, y_0, z_0)$, the maximum vertex $(x_1, y_1, z_1)$, and the number of vertices along each axis $(x\_ext, y\_ext, z\_ext)$ [S1, unofficial].

**Step-by-Step Construction:**
1. **Define Bounds:** Specify the minimum and maximum vertex positions that bound the grid [S1, unofficial].
2. **Define Extents:** Specify the integer vertex counts $x\_ext, y\_ext, z\_ext$ along each axis [S1, unofficial].
3. **Compute Vertices and Connectivity:** Compute the coordinates of all remaining vertices and the connectivity of quadrilateral cells trivially from the bounding box and vertex counts [S1, unofficial].
4. **Associate Attributes:** Link additional data attributes to each vertex as required by the application [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def create_uniform_grid(aabb_min, aabb_max, extents, default_value=float('inf')):
    """
    Creates a uniform grid structure.
    
    Args:
        aabb_min: tuple of 3 floats, minimum corner of bounding box.
        aabb_max: tuple of 3 floats, maximum corner of bounding box.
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
* **Degenerate Extents:** If any extent is 1, the linear interpolation formula divides by zero. The implementation uses $\max(N-1, 1)$ to clamp the denominator [G].
* **Precision:** Using `float32` for coordinates and values may introduce quantization errors in large bounding boxes. Not given in the sources.

## Subtopics

### Recursive Grid
A recursive grid adapts to local density by subdividing cells that exceed a stopping criterion, such as containing fewer than $n$ objects or reaching maximum depth [S3, unofficial]. It starts by constructing a coarse grid and subdivides 'dense' cells with a finer grid [S3, unofficial]. It supports on-demand subdivision by creating only 1-2 levels initially and subdividing a cell when a ray hits it without meeting the stopping criteria [S3, unofficial]. The structure results in a $k^3$-ary tree where each node stores up to $k^3$ child pointers [S3, unofficial].

## Operating characteristics
* **Time Complexity:** Construction is $O(N_x N_y N_z)$ to compute coordinates and initialize values [G].
* **Memory Complexity:** $O(N_x N_y N_z)$ for storing scalar values and optionally points [G].
* **Performance:** Not given in the sources.
* **Limitations:** Regular grids do not adapt well to different local densities of geometry [S3, unofficial]. Large variance in object sizes makes average cell size a poor choice [S3, unofficial].

## Background
Uniform grids are widely used in practical applications where data is sampled on a uniform grid, such as digital terrain models and medical data including computer tomography (CT) and magnetic resonance imaging (MRI) [S1, unofficial]. The recursive variant was discussed in the context of acceleration data structures for ray tracing [S3, unofficial].

## Sources
[S1] Multiresolution representation and compression of surfaces and volumes, https://doi.org/10.3929/ethz-a-004086690, fetched 2026-10-26 (unofficial)
[S2] GuangyanCai/isoext, https://github.com/GuangyanCai/isoext, fetched 2026-10-27 (unofficial)
[S3] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
