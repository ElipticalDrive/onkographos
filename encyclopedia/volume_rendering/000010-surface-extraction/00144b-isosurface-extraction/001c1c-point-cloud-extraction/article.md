# Point Cloud Extraction
## Overview
Point Cloud Extraction is a technique to convert isosurfaces to point clouds by evaluating chunks of voxels and extracting vertices at the center of edges where the isosurface passes, without generating face data [S1, unofficial]. Unlike surface reconstruction methods, this method does not contain any surface data; surfaces have to be reconstructed, ideally on the GPU itself [S1, unofficial]. It builds on [Isosurface extraction](30-isosurface-extraction.md) by skipping the mesh connectivity step entirely [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field defined on a grid [S1, unofficial].
*   **Output:** A set of 3D points representing the isosurface [S1, unofficial].

**Data Structures:**
The method uses a `PointCloud` struct containing a single field: `primal_grid` of type `PrimalGrid<D>` [S1, unofficial]. The grid is divided into chunks of size $S^3$ voxels, where $S$ is the `size` parameter [S1, unofficial].

**Steps:**
1.  Initialize the `PointCloud` with a specified `size` [S1, unofficial].
2.  Sample the source scalar field over the domain $(0,0,0)$ to $(1,1,1)$ using a number of steps determined by the constructor `size` [S1, unofficial].
3.  Traverse the `primal_grid`, invoking a callback for each chunk [S1, unofficial].
4.  The callback receives the chunk keys, the corner positions, and the scalar values at those corners [S1, unofficial].
5.  Classify the corners of the current voxel chunk using `classify_corners(&values)` to determine a `cube_index` [S1, unofficial].
6.  Check the `cube_index`:
    *   If `cube_index` is 0 or 255, no vertex is extracted, as these indices represent empty or fully filled cubes respectively [S1, unofficial].
    *   Otherwise, calculate the point $p$ by linearly interpolating between `corners[0]` and `corners[6]` at 0.5 [S1, unofficial].
7.  Extract the vertex $p$ via the extractor [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_point_cloud(source_field, size, isovalue=0.5):
    """
    Extracts a point cloud from a scalar field using chunk-based isosurface evaluation.
    """
    points = []
    steps = size
    step_size = 1.0 / steps

    # Sample the source in the range (0,0,0) to (1,1,1) with steps determined by size [S1, unofficial]
    grid = [[[source_field(i * step_size, j * step_size, k * step_size)
              for k in range(steps + 1)]
             for j in range(steps + 1)]
            for i in range(steps + 1)]

    def classify_corners(values):
        """Classify corners based on isovalue threshold [S1, unofficial]."""
        cube_index = 0
        for bit in range(8):
            if values[bit] > isovalue:
                cube_index |= (1 << bit)
        return cube_index

    # Traverse the primal grid, calling a callback for each chunk [S1, unofficial]
    for i in range(steps):
        for j in range(steps):
            for k in range(steps):
                # Retrieve corners and values for the current voxel cell
                cell_corners = [
                    (i * step_size, j * step_size, k * step_size),
                    ((i + 1) * step_size, j * step_size, k * step_size),
                    (i * step_size, (j + 1) * step_size, k * step_size),
                    ((i + 1) * step_size, (j + 1) * step_size, k * step_size),
                    (i * step_size, j * step_size, (k + 1) * step_size),
                    ((i + 1) * step_size, j * step_size, (k + 1) * step_size),
                    (i * step_size, (j + 1) * step_size, (k + 1) * step_size),
                    ((i + 1) * step_size, (j + 1) * step_size, (k + 1) * step_size)
                ]
                cell_values = [grid[i][j][k], grid[i+1][j][k], grid[i][j+1][k], grid[i+1][j+1][k],
                               grid[i][j][k+1], grid[i+1][j][k+1], grid[i][j+1][k+1], grid[i+1][j+1][k+1]]

                # Classify the corners using classify_corners(&values) to get a cube_index [S1, unofficial]
                cube_index = classify_corners(cell_values)

                # If cube_index is not 0 and not 255, calculate the point p [S1, unofficial]
                if cube_index != 0 and cube_index != 255:
                    # linearly interpolating between corners[0] and corners[6] at 0.5 [S1, unofficial]
                    p = (
                        0.5 * cell_corners[0][0] + 0.5 * cell_corners[6][0],
                        0.5 * cell_corners[0][1] + 0.5 * cell_corners[6][1],
                        0.5 * cell_corners[0][2] + 0.5 * cell_corners[6][2]
                    )
                    # Extract the vertex p via the extractor [S1, unofficial]
                    points.append(p)
    return points
```

**Parameters:**
*   `size`: Determines the chunk size $S^3$ and the number of sampling steps [S1, unofficial]. Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
*   If `cube_index` is 0 or 255, no vertex is extracted [S1, unofficial].

## Subtopics

### Instant-NGP Point Cloud Extraction (Voxel-based)
A method to extract 3D geometry by voxelizing the density field and applying a 3D edge detection filter to reduce noise and improve completeness [S2]. It differs from the basic method by using gradient-based edge detection rather than simple isosurface interpolation [S2]. Choose this variant when processing density fields extracted from NeRFs, as simple global density thresholding yields noisy and incomplete reconstructions [S2]. The pipeline involves:
1.  Preprocessing the voxelized 3D density field with Gaussian smoothing to minimize noise [S2].
2.  Calculating the gradient magnitude $M(x,y,z) = \sqrt{G_x^2 + G_y^2 + G_z^2}$ [S2].
3.  Applying a hysteresis method to suppress weak edges and detect strong edges [S2].
4.  Removing points inside the object by approximating visibility from a given viewpoint using five different lines of sight within a given radius [S2].
Pitfall: Simple global density thresholding yields noisy and incomplete reconstructions [S2].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Produces a point cloud directly without mesh connectivity overhead [S1, unofficial]. The variant using edge detection improves completeness and accuracy for noisy fields [S2].
*   **Limitations:** Does not generate surface data; surfaces must be reconstructed separately, ideally on the GPU [S1, unofficial].

**When to Use:**
Use when a point cloud representation is sufficient or when mesh generation is deferred to a GPU-based reconstruction step [S1, unofficial]. Use the variant when processing density fields extracted from NeRFs, as simple global density thresholding yields noisy and incomplete reconstructions [S2].

## Background
The basic Point Cloud Extraction method is described in the `isosurface` repository [S1, unofficial]. The variant is described in "Vision through Obstacles—3D Geometric Reconstruction and Evaluation of Neural Radiance Fields (NeRFs)" [S2].

## Sources
[S1] https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
[S2] Vision through Obstacles—3D Geometric Reconstruction and Evaluation of Neural Radiance Fields (NeRFs), https://doi.org/10.3390/rs16071188, fetched 2026-10-30
