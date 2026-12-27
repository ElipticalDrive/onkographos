# SDF-based Binary Voxelization

Also called: Binary Voxelization, Level Set Voxelization, SDF Voxelization

## Overview
SDF-based Binary Voxelization converts a continuous Signed Distance Field (SDF) into a discrete binary volume by classifying each voxel as inside or outside based on the sign of the distance value [S2, unofficial]. It implements spatial enumeration for the digitization of solids, aiming to generate N-separating, N-minimal, and covering sets where N is application dependent [S1, unofficial]. Builds on the shared principles of [Analytic and Algebraic Methods](7913-analytic-and-algebraic-methods.md) [G]. Unlike recursive subdivision methods, this direct voxelization approach avoids the computational expense of model decomposition into rectangular subspaces [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A continuous SDF grid (e.g., `MeshSignedDistanceGrid`) providing distance values at integer grid indices [S2, unofficial].
*   **Output:** A 3D boolean array (`Bitmap3`) where each cell stores a binary state [S2, unofficial].

**Data Structures:**
The output is a 3D boolean array indexed by integer coordinates $(i, j, k)$ [S2, unofficial]. The dimensions of the output grid exactly match the resolution of the input SDF grid [S2, unofficial]. Each element stores a single boolean value: `true` for inside, `false` for outside [S2, unofficial].

**Algorithm Steps:**
1. Initialize a 3D boolean array `voxels` with dimensions matching the input SDF grid [S2, unofficial].
2. Iterate through every integer coordinate index $(i, j, k)$ within the grid bounds [S2, unofficial].
3. Retrieve the signed distance value at the current index from the SDF [S2, unofficial].
4. Classify the voxel: set to `true` (inside) if the distance is negative, otherwise `false` (outside) [S2, unofficial].

**Formulas:**
$$ \text{voxels}[i, j, k] = \begin{cases} \text{true} & \text{if } d(i,j,k) < 0 \\ \text{false} & \text{if } d(i,j,k) \ge 0 \end{cases} $$
where $d(i,j,k)$ is the signed distance value at grid index $(i, j, k)$ [S2, unofficial].

**Parameters:**
*   **Threshold:** The classification threshold is fixed at $0$ [S2, unofficial].
*   **Boundary Condition:** The value $d = 0$ is explicitly treated as outside (`false`) [S2, unofficial].

**Edge Cases and Pitfalls:**
*   Subdivision techniques for model decomposition are computationally expensive and inappropriate for medium or high resolution grids [S1, unofficial].
*   The method assumes the SDF is precomputed; generating the SDF itself requires separate processing and is not covered by this step [S2, unofficial].
*   Not given in the sources [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sdf_to_binary_voxelization(sdf_grid):
    """
    Converts a Signed Distance Field grid to a binary voxel grid.
    
    Args:
        sdf_grid: An object supporting indexing sdf_grid[x, y, z] returning a float.
                  Must have .width, .height, and .depth properties.
    
    Returns:
        A 3D boolean array (Bitmap3 equivalent).
    """
    width = sdf_grid.width
    height = sdf_grid.height
    depth = sdf_grid.depth
    
    # Initialize output binary grid with False
    binary_voxels = [[[False] * depth for _ in range(height)] for _ in range(width)]
    
    # Iterate over all indices
    for x in range(width):
        for y in range(height):
            for z in range(depth):
                # Retrieve signed distance value
                distance = sdf_grid[x, y, z]
                
                # Classify: inside if negative, outside otherwise
                binary_voxels[x][y][z] = distance < 0
                    
    return binary_voxels
```

## Subtopics

### [LOD Ground Truth Generation from Surface Intersections](4466-lod-ground-truth-generation-from-surface-intersections.md)
Constructs a Level-of-Detail (LOD) representation for a scene by downsampling high-resolution binary voxels and Signed Distance Fields (SDFs), extracting surface intersections along axes, and storing them in a sparse pointer/data structure per grid cell.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Simple to implement; produces topologically consistent binary masks; leverages the accuracy of the underlying SDF [S2, unofficial].
*   **Limitations:** Does not handle partial volume information inherently; the binary result is discrete [S1, unofficial].
*   **When to use:** Not given in the sources [G].
*   **When not to use:** Not given in the sources [G].

## Background
Binary voxelization is an early technique for the digitization of solids, employing spatial enumeration or recursive subdivision [S1, unofficial]. Early algorithms for polygons used integer-based decision mechanisms within scan-line filling, parametric curves used forward differencing, and quadric objects used 'weaving' algorithms [S1, unofficial]. The SDF-based approach described here converts a `MeshSignedDistanceGrid` directly to a `Bitmap3` for applications like Minecraft-style mesh generation [S2, unofficial].

## Sources
[S1] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S2] 3D Bitmaps, Minecraft Cubes, and Mesh Winding Numbers — gradientspace, https://www.gradientspace.com/tutorials/2017/12/14/3d-bitmaps-and-minecraft-meshes, fetched 2026-10-29 (unofficial)
