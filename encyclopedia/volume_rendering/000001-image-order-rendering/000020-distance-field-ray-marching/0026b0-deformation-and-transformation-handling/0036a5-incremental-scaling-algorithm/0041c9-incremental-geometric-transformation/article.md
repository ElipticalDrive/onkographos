# Incremental Geometric Transformation

Also called: Incremental 3D Transformation, Incremental Transformation, Vector-based incremental computation

## Overview
Incremental Geometric Transformation is a method to transform voxel coordinates from object space to display space using incremental additions instead of full matrix multiplication, significantly reducing computational load [S1, S4, S5, unofficial]. It exploits the linear nature of affine transformations and the spatial coherence of voxel grids: once the transformed position of one voxel is known, the position of its immediate neighbor is computed by adding a pre-calculated step vector [S2][S3, unofficial].

## How it works
**Inputs:**
*   A 3D voxel grid of dimensions $N_x \times N_y \times N_z$ in object space [G].
*   An affine transformation matrix $M$ mapping object space to display space [S1, S3, unofficial].

**Outputs:**
*   Transformed coordinates $(x', y', z')$ for every voxel in the grid [S3, unofficial].

**Data Structures:**
*   **Transformation Matrix $M$**: A $4 \times 4$ matrix representing the affine transform [S1, S3, unofficial]. For pure rotation about axes X, Y, Z with angles $X, Y, Z$, the rotation matrix $R$ is formed as $R = R_z R_y R_x$ [S1, unofficial].
*   **Step Vectors**: Three 3D vectors $\mathbf{d}_x, \mathbf{d}_y, \mathbf{d}_z$ representing the displacement in display space for a unit step in object space along the X, Y, and Z axes respectively [S1, unofficial]. These are computed by transforming the unit basis vectors $(1,0,0)$, $(0,1,0)$, and $(0,0,1)$ from object space to display space [S1, unofficial]. (Note: Source [S1, unofficial] contains a typo listing $(0,0,0)$ for the Z-step, but standard linear algebra and context confirm it refers to the Z-basis vector $(0,0,1)$ [G]).

**Numbered Steps:**
1.  **Compute Initial Position**: Transform the origin voxel $(0,0,0)$ using standard matrix-vector multiplication to get the starting display coordinates $(x'_0, y'_0, z'_0)$ [S1, S4, S5, unofficial].
2.  **Compute Step Vectors**: Calculate the incremental step vectors $\mathbf{d}_x, \mathbf{d}_y, \mathbf{d}_z$ by transforming the unit basis vectors of the object space grid into display space [S1, unofficial].
    *   $\mathbf{d}_x = \text{Transform}((1,0,0))$ [S1, unofficial].
    *   $\mathbf{d}_y = \text{Transform}((0,1,0))$ [S1, unofficial].
    *   $\mathbf{d}_z = \text{Transform}((0,0,1))$ [S1, unofficial].
3.  **Iterate Grid**: For each voxel in the grid, compute its transformed coordinates by adding the appropriate step vector to the previously computed neighbor's coordinates [S2][S3, S4, S5, unofficial].
    *   Along the X-axis: $P_{i+1,j,k} = P_{i,j,k} + \mathbf{d}_x$ [S1, unofficial].
    *   Along the Y-axis: $P_{i,j+1,k} = P_{i,j,k} + \mathbf{d}_y$ [S1, unofficial].
    *   Along the Z-axis: $P_{i,j,k+1} = P_{i,j,k} + \mathbf{d}_z$ [S1, unofficial].
4.  **Handle Overlaps (if in-place)**: If the transformation is performed in-place on the source data structure, operations must follow a predefined sequence based on the orientation of the transformation to prevent source voxels from being overwritten before they are read [S2].

**Formulas:**
*   **Rotation (2D)**: The rotation of a vector $(x,y)$ by angle $a$ is:
    $$ x' = x \cos a - y \sin a $$
    $$ y' = x \sin a + y \cos a $$
    [S1, unofficial]
*   **Rotation (3D)**: The object transformation matrix $R$ is formed from rotations about X, Y, Z axes:
    $$ R = R_z R_y R_x $$
    [S1, unofficial]
*   **Incremental Update**:
    $$ \mathbf{p}_{next} = \mathbf{p}_{current} + \mathbf{d}_{axis} $$
    where $\mathbf{d}_{axis}$ is the pre-computed step vector for the direction of traversal [S1, S3, unofficial].

**Parameters:**
*   **Computational Cost**:
    *   Standard Vector-Matrix Transform: ~20 $\mu$s per coordinate (9 multiplications, 6 additions) [S1, unofficial].
    *   Incremental Transform: < 1 $\mu$s per coordinate (3 additions) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Empty Voxels**: The method requires transforming *all* volume elements, including empty ones, to maintain the regular grid structure for incremental stepping [S3, S4, S5, unofficial].
*   **In-Place Overwriting**: If source and destination primitives overlap, source voxels may be overwritten before they are translated [S2].
*   **Precision**: Accumulation of floating-point errors over large grids may occur. However, sources do not specify error bounds or correction mechanisms [G: Implementers should monitor drift; periodic re-initialization via matrix multiplication may be required for very large grids].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def incremental_transform(grid, transform_matrix):
    """
    grid: 3D array of voxels with dimensions (Nx, Ny, Nz)
    transform_matrix: 4x4 affine transformation matrix (homogeneous coordinates)
    Returns: Transformed coordinates for each voxel.
    """
    Nx, Ny, Nz = grid.shape
    
    # Step 1: Compute initial position for origin (0,0,0)
    origin_obj = [0, 0, 0, 1]
    origin_disp = mat_vec_mul(transform_matrix, origin_obj)
    
    # Step 2: Compute step vectors by transforming unit basis vectors
    vec_x = [1, 0, 0, 1]
    vec_y = [0, 1, 0, 1]
    vec_z = [0, 0, 1, 1]
    
    disp_x = mat_vec_mul(transform_matrix, vec_x)
    disp_y = mat_vec_mul(transform_matrix, vec_y)
    disp_z = mat_vec_mul(transform_matrix, vec_z)
    
    # Extract the 3D components (direction vectors)
    step_x = [disp_x[0], disp_x[1], disp_x[2]]
    step_y = [disp_y[0], disp_y[1], disp_y[2]]
    step_z = [disp_z[0], disp_z[1], disp_z[2]]
    
    # Initialize output array
    transformed_coords = [[[None for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    
    # Step 3: Iterate through the grid
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                if i == 0 and j == 0 and k == 0:
                    transformed_coords[i][j][k] = (origin_disp[0], origin_disp[1], origin_disp[2])
                elif k > 0:
                    prev = transformed_coords[i][j][k-1]
                    transformed_coords[i][j][k] = (prev[0] + step_z[0], prev[1] + step_z[1], prev[2] + step_z[2])
                elif j > 0:
                    prev = transformed_coords[i][j-1][k]
                    transformed_coords[i][j][k] = (prev[0] + step_y[0], prev[1] + step_y[1], prev[2] + step_y[2])
                else:
                    prev = transformed_coords[i-1][j][k]
                    transformed_coords[i][j][k] = (prev[0] + step_x[0], prev[1] + step_x[1], prev[2] + step_x[2])
                    
    return transformed_coords

def mat_vec_mul(matrix, vector):
    """Standard 4x4 matrix by 4x1 vector multiplication."""
    res = [0, 0, 0, 0]
    for r in range(4):
        sum_val = 0
        for c in range(4):
            sum_val += matrix[r][c] * vector[c]
        res[r] = sum_val
    return res
```

## Operating characteristics
*   **Time Complexity**: $O(N)$ where $N$ is the total number of voxels, with a very low constant factor (3 additions per coordinate) compared to $O(N)$ with a high constant factor (matrix multiplication) [S1, S4, S5, unofficial].
*   **Memory Complexity**: $O(N)$ to store the grid and transformed coordinates [G].
*   **Measured Performance**: Vector-matrix transform requires ~20 $\mu$s per coordinate, while incremental transform costs < 1 $\mu$s per coordinate [S1, unofficial].
*   **Strengths**: Significant reduction in computational load; suitable for hardware with limited multiplication capabilities or high addition throughput (e.g., barrel shifters, vector processors) [S2][S3, unofficial].
*   **Limitations**: Requires transforming all volume elements, including empty ones, which increases computation for sparse data unless parallelized [S3, S4, S5, unofficial].
*   **When to Use**: When performing rigid or affine transformations on dense voxel grids, especially on parallel architectures or hardware where additions are cheaper than multiplications [S4, S5, unofficial].

## Background
The method originates from early voxel data processing research, specifically in the context of real-time visualization and hardware acceleration [S1, unofficial][S2]. It was described in TNO reports in the late 1980s and early 1990s, leveraging the linear properties of affine transformations to optimize voxel rendering pipelines [S1, unofficial]. It has been cited in various volume visualization tutorials and papers discussing optimization techniques for voxel frame buffer processors and parallel architectures [S2][S3, S4, S5, unofficial].

## Sources
[S1] DTIC ADA245410: Voxel Data Processing on a Transputer Network, https://archive.org/details/DTIC_ADA245410, fetched 2026-10-26 (unofficial)
[S2] The voxblt Engine: A Voxel Frame Buffer Processor, https://doi.org/10.2312/eggh/eggh88/085-102, fetched 2026-10-26
[S3] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S4] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S5] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
