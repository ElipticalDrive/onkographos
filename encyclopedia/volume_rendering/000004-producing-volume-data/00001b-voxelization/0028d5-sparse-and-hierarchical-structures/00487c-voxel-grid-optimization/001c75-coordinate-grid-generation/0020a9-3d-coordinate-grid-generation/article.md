# 3D Coordinate Grid Generation

Also called: Complex Field Sampling for Demo, Uniform Grid Generation, Voxel Grid Point Generation, Voxel Grid Sampling, Voxel Grid Sampling for Mesh Extraction

## Overview
3D Coordinate Grid Generation produces a regular, structured set of 3D sample points within a defined spatial volume, typically an Axis-Aligned Bounding Box (AABB) or unit cube, for use in Signed Distance Function (SDF) evaluation, neural field training, or volumetric density estimation [S1, S3, S4, S5, S6, unofficial]. It solves the problem of mapping discrete voxel indices to continuous physical coordinates required for downstream rendering or mesh extraction algorithms [S3, unofficial]. It builds on [Coordinate Grid Generation](1273-coordinate-grid-generation.md) by explicitly handling 3D voxel centers and integer indices rather than just 2D normalized coordinates [S3, unofficial].

## How it works
The method generates a 3D grid of sample points by iterating over integer indices within specified bounds and mapping them to continuous coordinates [S1, S3, unofficial]. Two primary implementation patterns exist: the "center-based" approach (common in SDF and neural fields) and the "boundary-based" approach (common in general meshing and exclusion zones) [S3, S4, unofficial].

### Inputs and Outputs
**Inputs:**
*   `nx, ny, nz`: Integer resolutions along the X, Y, and Z axes [S2, S3, unofficial].
*   `xmin, xmax, ymin, ymax, zmin, zmax`: Spatial bounds of the volume [S3, S6, unofficial].
*   `voxel_origin`: 3D vector defining the grid origin, default `[-1, -1, -1]` [S1, unofficial].
*   `voxel_size`: Float defining the physical size of a voxel, calculated as `2.0 / (N - 1)` [S1, unofficial].
*   `transform`: Boolean flag to apply a transformation matrix to the generated points, default `False` [S1, unofficial].

**Outputs:**
*   `grid_centers`: A tensor of shape `(Z, Y, X, 3)` containing the 3D coordinates of voxel centers [S3, unofficial].
*   `grid_indices`: A tensor of shape `(Z, Y, X, 3)` containing the integer indices `[x, y, z]` for each voxel [S3, unofficial].
*   `samples`: In SDF evaluation contexts, a tensor of shape `(N^3, 4)` storing coordinates and evaluated field values [S1, unofficial].

### Data Structures
*   **Tensor Layout**: The output coordinates are typically stored as a 4D tensor of shape `(Z, Y, X, 3)` [S3, unofficial], or flattened to `(-1, 3)` for batch processing [S4, unofficial].
*   **Index Mapping**: Indices are generated using `meshgrid` with `indexing='ij'` to match matrix notation (Z, Y, X) or `indexing='xy'` for Cartesian notation, then stacked along the last dimension [S3, S4, unofficial].

### Steps
1.  **Calculate Bounds and Steps**:
    *   Determine the number of bins: $n_x = \lfloor (x_{max} - x_{min}) / \Delta x \rfloor$, similarly for $y, z$ [S3, unofficial].
    *   Alternatively, if resolution $N$ is given, calculate voxel size: $\Delta x = (x_{max} - x_{min}) / N$ [S1, unofficial].

2.  **Generate 1D Coordinate Arrays**:
    *   **Center-based (SDF/Neural Fields)**: To ensure samples fall in the center of voxels, calculate centers:
        $$x_i = \frac{i + 0.5}{W} (x_{max} - x_{min}) + x_{min}$$
        for $i = 0, \dots, N_x-1$ [S6, unofficial].
        Alternatively, using step size $\Delta x$:
        $$x_{center} = x_{min} + (i + 0.5) \Delta x$$ [S3, unofficial].
    *   **Boundary-based (General Meshing)**: Create a linear space from `low` to `high` where `low = 0.5/res` and `high = 1 - 0.5/res` to exclude boundary edges [S4, unofficial]. Or from `-0.5` to `0.5` scaled by side length [S5, unofficial].

3.  **Construct 3D Grid**:
    *   Create a 3D meshgrid from the 1D arrays using `indexing='ij'`: `torch.meshgrid(x_centers, y_centers, z_centers, indexing='ij')` [S3, unofficial].
    *   Stack the arrays along the last dimension: `grid = torch.stack(meshgrid_output, dim=-1)` [S3, S6, unofficial].

4.  **Flatten (Optional)**:
    *   Reshape the grid from `(Z, Y, X, 3)` to `(-1, 3)` to create a contiguous list of points [S4, unofficial].

5.  **Transform (Optional)**:
    *   If `transform` is true, apply a transformation matrix to the points [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_3d_coordinate_grid(nx, ny, nz, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0, zmin=-1.0, zmax=1.0):
    """
    Generates a 3D grid of voxel center coordinates matching evidence [S3, S6, unofficial].
    """
    # Step 1: Calculate step sizes (S3, S6)
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny
    dz = (zmax - zmin) / nz
    
    # Step 2: Generate 1D center arrays (S3, S6)
    x_centers = [xmin + (i + 0.5) * dx for i in range(nx)]
    y_centers = [ymin + (i + 0.5) * dy for i in range(ny)]
    z_centers = [zmin + (i + 0.5) * dz for i in range(nz)]
    
    # Step 3: Construct 3D Grid with indexing='ij' (Z, Y, X) (S3, S6)
    grid_4d = []
    for z in z_centers:
        row_z = []
        for y in y_centers:
            row_y = []
            for x in x_centers:
                row_y.append([x, y, z])
            row_z.append(row_y)
        grid_4d.append(row_z)
    
    # Step 4: Flatten to (-1, 3) for batch processing (S4)
    flat_points = []
    for z_row in grid_4d:
        for y_row in z_row:
            flat_points.extend(y_row)
            
    return flat_points
```

### Edge Cases and Pitfalls
*   **Boundary Exclusion**: Some implementations exclude the outermost boundary points by using `low = 0.5/res` and `high = 1 - 0.5/res` to avoid sampling exactly on the box edges, which can cause artifacts in marching cubes [S4, unofficial].
*   **Indexing Convention**: The choice between `indexing='ij'` (matrix) and `indexing='xy'` (Cartesian) affects the shape of the resulting tensor and the order of dimensions. `ij` is common in deep learning frameworks for volume data [S3, S4, unofficial].
*   **Integer Division**: In Python 2, `maxX/2` performs integer division, which truncates. In Python 3, it yields a float, potentially breaking loop conditions if not cast to `int` [S8, unofficial].

## Subtopics

### [Grid-based Density Sampling with Blue Noise](2608-grid-based-density-sampling-with-blue-noise.md)
A method to sample points from a 3D grid density field using stratified sampling guided by blue noise to reduce aliasing and ensure uniform distribution.

### [Coarse-to-Fine SDF Sampling for Mesh Creation](3495-coarse-to-fine-sdf-sampling-for-mesh-creation.md)
This method accelerates high-resolution Signed Distance Function (SDF) grid generation for mesh extraction by evaluating a neural decoder at half resolution and refining only near-surface regions.

### [Tetrahedral Grid Generation](3509-tetrahedral-grid-generation.md)
Tetrahedral Grid Generation converts a standard 3D voxel grid into a conforming mesh of tetrahedra [G]. This method provides a deterministic, structured connectivity map for sampling domains [G]. It differs from [Grid-based Density Sampling with Blue Noise](2608-grid-based-density-sampling-with-blue-noise.md) by avoiding stochastic distributions, and from [Plane Grid Generation](5070-plane-grid-generation.md) by operating in full 3D volume [G].

### [Plane Grid Generation](5070-plane-grid-generation.md)
Plane Grid Generation constructs a regular 3D sampling grid from scattered or arbitrarily shaped input data by defining a set of parallel planes along each coordinate axis. It solves the problem of irregular data distribution by mapping non-uniform inputs onto a structured coordinate system suitable for volume visualization. It differs from [Grid-based Density Sampling with Blue Noise](2608-grid-based-density-sampling-with-blue-noise.md) and [Coarse-to-Fine SDF Sampling for Mesh Creation](3495-coarse-to-fine-sdf-sampling-for-mesh-creation.md) by establishing a static framework of sample locations using constant intervals rather than optimizing point distribution or adapting resolution to geometry.

### [Voxel Grid Density Volume Creation](8740-voxel-grid-density-volume-creation.md)
Voxel Grid Density Volume Creation generates a 3D density volume (and associated position/color data) within an Axis-Aligned Bounding Box (AABB) grid based on a specified density mode, such as sphere or cube. It serves as the data generation step following 3D Coordinate Grid Generation, transforming spatial sample points into volumetric attributes suitable for rendering or marching cubes. It differs from sibling methods by explicitly defining density thresholds and modes (sphere/cube) rather than relying on procedural noise alone or hierarchical subdivision strategies.

#### Mesh Creation from SDF
Creates a mesh by sampling SDF values on a voxel grid and saving to a PLY file [S1, unofficial]. It sets the decoder to eval mode, defines `voxel_origin` as `[-1, -1, -1]` and `voxel_size` as `2.0 / (N - 1)`, generates samples using `get_samples`, and infers SDF values using `infer_samples` [S1, unofficial]. The `transform` parameter defaults to `False` [S1, unofficial].

#### Spherical Offset Grid Generation
Generates a sorted list of 3D integer offsets within a cubic volume, centered at origin, representing chunks to check for loading/unloading [S7, unofficial]. It calculates grid dimension `k = (half * 2) + 1`, iterates `i` from `0` to `k*k*k - 1`, converts index to 3D bounds, centers the position, adds to sampling offsets vector, and sorts offsets by squared distance to origin [S7, unofficial].

#### Concentric Ring 2D Sampling
Generates 2D coordinates that lie within a series of concentric annular rings, used to seed 3D object placement in a volumetric grid [S8, unofficial]. It computes scaled squared distance $v = x^2/6.5 + y^2$ (or $v = x^2 + y^2$ in variant), initializes `lastR = 0` and `i = 0`, loops while `i < maxX/2`, sets ring width `r = 1`, checks if `lastR^2 < v < (lastR + r)^2`, expands `lastR` by `2*r` and increments `i` by 2 if false, and returns false if loop completes [S8, unofficial]. A pitfall is that Python 2 integer division (`maxX/2`) truncates, whereas Python 3 yields a float, breaking the loop condition unless cast to `int` [S8, unofficial].

#### Grid SDF Ground Truth Generation
Allocates output density buffer of size `res3d.x()*res3d.y()*res3d.z()` and scratch workspace for positions [S9, unofficial]. Launches grid sample kernel with threads `{16, 8, 1}` and blocks calculated by `div_round_up(res3d, threads)` [S9, unofficial]. Kernel generates positions: `i = x + y*res_3d.x() + z*res_3d.x()*res_3d.y(); pos = {(float)x, (float)y, (float)z} * {1/res_3d.x(), 1/res_3d.y(), 1/res_3d.z()}; pos = pos.cwiseProduct(aabb.max - aabb.min) + aabb.min; out[i] = render_aabb_to_local.transpose() * pos` [S9, unofficial]. Computes signed distances on the grid positions using BVH [S9, unofficial].

#### 3D Grid Initialization & Buffer Layout
Sets up a 3D grid of equilateral triangles with associated color data for volumetric visualization [S10, unofficial]. It loops `row` from `0` to `18`, `col` from `0` to `21`, `lev` from `0` to `15`, calculates `row_pos`, `col_pos`, `lev_pos` using `start_*_position` and `grid_size` [S10, unofficial]. Parameters: `num_rows = 19`, `num_cols = 22`, `num_levs = 16`, `SPHERE_RADIUS = 0.005`, `row_size = 1.0`, `grid_size = row_size / 19`, `start_row_position = -0.5`, `start_col_position = (-0.5 * 22) / 19`, `start_lev_position = -((0.5) * 16) / 19` [S10, unofficial]. Layout: `center_positions_buffer` (Float32Array, size `num_rows * num_cols * num_levs * 3`), `relative_corner_positions_buffer` (Float32Array, size `num_rows * num_cols * num_levs * 6`), `color_data_buffer` (Float32Array, size `num_rows * num_cols * num_levs * 9`, initialized to `[1,1,1]`) [S10, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N^3)$ where $N$ is the resolution along one axis, as every voxel center must be computed [S3, S6, unofficial].
*   **Memory Complexity**: $O(N^3)$ to store the coordinate tensor and indices [S3, unofficial].
*   **Performance**: Generation is typically fast and CPU-bound, often optimized using vectorized operations (e.g., NumPy/PyTorch meshgrid) [S3, S4, unofficial].
*   **Strengths**: Simple, deterministic, and uniform coverage of the volume [S3, S6, unofficial].
*   **Limitations**: Memory scales cubically with resolution, requiring sparse or hierarchical structures for high-resolution scenes [G].
*   **When to use**: When uniform sampling is required for SDF evaluation, neural field training, or when the volume is dense [S1, S3, S6, unofficial].

## Background
The method originates from the need to sample continuous fields for neural rendering and SDF reconstruction [S1, unofficial]. Early implementations in DeepSDF and related works used uniform grids within a unit cube to evaluate signed distance functions [S1, unofficial]. Subsequent works in volumetric splatting and density estimation refined the coordinate generation to include specific indexing conventions for GPU kernels and boundary handling [S3, S9, unofficial].

## Sources
[S1] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S2] steubengineer/imaginaryVolumes, https://github.com/steubengineer/imaginaryVolumes, fetched 2026-10-26 (unofficial)
[S3] ziplab/VolSplat, https://github.com/ziplab/VolSplat, fetched 2026-10-27 (unofficial)
[S4] brandonyzhao/rtnf, https://github.com/brandonyzhao/rtnf, fetched 2026-10-27 (unofficial)
[S5] pbonazzi/guassian-diffusion, https://github.com/pbonazzi/guassian-diffusion, fetched 2026-10-28 (unofficial)
[S6] GitHub - moonseokha/StreamOcc: StreamOcc: Streaming Dense Voxel ..., https://github.com/moonseokha/streamOcc, fetched 2026-10-30 (unofficial)
[S7] Binary Greedy Voxel Meshing Algorithm, https://github.com/TanTanDev/binary_greedy_mesher_demo, fetched 2026-10-26 (unofficial)
[S8] rbaravalle/webgl-volumetric, https://github.com/rbaravalle/webgl-volumetric, fetched 2026-10-27 (unofficial)
[S9] jaeyeol816/Dynamic-NGPs, https://github.com/jaeyeol816/Dynamic-NGPs, fetched 2026-10-27 (unofficial)
[S10] JeremyIV/volumetric-display, https://github.com/JeremyIV/volumetric-display, fetched 2026-10-26 (unofficial)
