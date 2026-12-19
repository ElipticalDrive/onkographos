# Table-Driven Transformation
Also called: Look-up table transformation, Pre-calculated tables
## Overview
Table-driven transformation is an optimization technique for volume rendering that replaces coordinate-by-matrix multiplication with look-up table accesses during the transformation stage [S1, unofficial][S2, unofficial]. It exploits the observation that volume transformation involves multiplying matrix elements with integer values bounded by the volume resolution [S1, unofficial][S2, unofficial]. This method computes each voxel's position independently via direct memory access, contrasting with incremental transformation which computes subsequent positions by adding deltas to the previous voxel's transformed position [S1, unofficial][S2, unofficial].

## How it works
### Inputs and Outputs
- **Input**: A transformation matrix $T$ and the volume resolution $N$ (the number of voxels along each axis) [S2, unofficial].
- **Output**: A set of look-up tables that allow the transformation of any voxel coordinate $(x, y, z)$ to its new position $(x', y', z')$ without performing floating-point multiplications during the rendering loop [S1, unofficial][S2, unofficial].

### Data Structures
The method allocates a look-up table for each element of the transformation matrix [S1, unofficial]. For each matrix element $t_{ij}$, a table $tab_{ij}$ is created [S2, unofficial].
- **Table Layout**: $tab_{ij}$ is an array storing pre-computed products [S2, unofficial].
- **Content**: The entry at index $k$ stores the product $t_{ij} \times k$ [S2, unofficial].
- **Index Range**: The sources specify the range $1 \leq k < N$ for table indexing [S2, unofficial].

### Steps
1. **Preprocessing**: Allocate a table for each matrix element [S1, unofficial]. For each matrix element $t_{ij}$, store values in a table $tab_{ij}$ such that $tab_{ij}[k] = t_{ij} \times k$ for $1 \leq k < N$ [S2, unofficial]. This stores all multiplication calculations required for the transformation matrix multiplication into the look-up table [S1, unofficial].
2. **Transformation**: During the transformation stage, access the look-up table entry depending on the $x$, $y$, and $z$ coordinates of the voxel to accomplish the transformation [S1, unofficial]. The standard coordinate-by-matrix multiplication is replaced by table lookup operations [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_transformation(matrix_T, resolution_N):
    """
    Pre-compute look-up tables for a transformation matrix.
    matrix_T: list of lists, 2D array of floats.
    resolution_N: int, volume resolution.
    Returns: dict of tables, keys are (i, j), values are lists of floats.
    """
    tables = {}
    rows = len(matrix_T)
    cols = len(matrix_T[0])
    for i in range(rows):
        for j in range(cols):
            t_ij = matrix_T[i][j]
            # Allocate table for this matrix element
            tab = [0.0] * resolution_N
            # Store pre-calculated product as specified by sources
            for k in range(1, resolution_N):
                tab[k] = t_ij * k
            tables[(i, j)] = tab
    return tables

def transform_voxel(x, y, z, tables):
    """
    Transform a voxel coordinate using pre-computed tables.
    x, y, z: int, voxel coordinates.
    tables: dict from preprocess_transformation.
    Returns: tuple (x_prime, y_prime, z_prime).
    """
    # Compute transformed coordinates using table lookups and additions
    # Sources specify 9 table lookup operations and 9 additions per coordinate transformation in 3D [S2, unofficial]
    x_prime = tables[(0, 0)][x] + tables[(0, 1)][y] + tables[(0, 2)][z]
    y_prime = tables[(1, 0)][x] + tables[(1, 1)][y] + tables[(1, 2)][z]
    z_prime = tables[(2, 0)][x] + tables[(2, 1)][y] + tables[(2, 2)][z]
    return (x_prime, y_prime, z_prime)
```

### Parameters and Edge Cases
- **Resolution $N$**: The size of the tables depends directly on the volume resolution [S2, unofficial].
- **Indexing**: The sources specify $1 \leq k < N$ [S2, unofficial]. Implementers must ensure the table indexing matches the coordinate system used by the renderer [G].
- **Precision**: Pre-computing multiplications stores static floating-point values in memory, avoiding per-voxel rounding accumulation during rendering [G].

## Operating characteristics
- **Time Complexity**: The transformation of a single voxel requires a fixed number of memory lookups and additions, independent of the matrix complexity [S2, unofficial]. Specifically, it requires nine table lookup operations and nine additions per coordinate transformation in 3D [S2, unofficial].
- **Memory Complexity**: Requires memory proportional to the volume resolution $N$ for each matrix element, resulting in $O(N)$ space per element [S2, unofficial].
- **Strengths**: Eliminates floating-point multiplications during the rendering loop, replacing them with direct memory accesses [S1, unofficial][S2, unofficial].
- **Limitations**: Memory consumption scales linearly with volume resolution, which can be substantial for high-resolution volumes [S2, unofficial]. The tables must be re-precomputed if the transformation matrix changes [G].
- **When to use**: Static volumes with fixed transformation matrices where memory bandwidth is a bottleneck [G].
- **When not to use**: Dynamic scenes with frequent transformation changes or very high-resolution volumes where memory constraints are tight [G].

## Background
The table-driven transformation method was introduced as an optimization for volume rendering, based on the observation that volume transformation involves multiplying matrix elements with integer values in the range of volume resolution [S1, unofficial][S2, unofficial]. It is cited in the context of optimizing voxel transformation stages, contrasting with incremental transformation methods [S1, unofficial][S2, unofficial]. The method is attributed to reference [59] in [S1, unofficial] and reference [24] in [S2, unofficial], though the specific authors are not detailed in the provided notes [S1, unofficial][S2, unofficial]. It is used in volume visualization techniques to accelerate the rendering of dense grids [S1, unofficial][S2, unofficial].

## Sources
[S1] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S2] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
