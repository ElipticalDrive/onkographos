# 2D 6-Connected Intersection Target

Also called: Diagonal target for 2D 6-connectivity, 2D mesh ensuring 6 connectivity with diagonal target

## Overview
The 2D 6-Connected Intersection Target (Diagonal) creates a 2D intersection target (line array) for a single voxel to ensure 6-connectivity using diagonal lines [S1, S2, S3]. It consists of the four space diagonals of the voxel cube, connecting opposite corners [S1, S2, S3]. Unlike the outline target method which uses the 12 edges of the cube, this method uses only 4 internal diagonals [S2, S3]. It is chosen when a minimal set of intersection lines is required to guarantee that a 2D input intersects the voxel in a manner consistent with 6-connectivity, while reducing the number of intersection tests compared to the outline target [S2, S3].

## How it works
### Inputs and Outputs
- **Input**:
  - `VoxelPoint`: A 3D reference point for the voxel [S1, S2, S3].
  - `vSize`: A 3D vector $(S_x, S_y, S_z)$ representing the dimensions of the voxel [S1, S2, S3].
- **Output**:
  - `IT`: An array of 4 `Line` objects, where each `Line` is defined by two 3D points (endpoints) [S1, S2, S3].

### Data Structures
- **Point3d**: A structure with fields `x`, `y`, `z` of type `double` [G].
- **Line**: A structure with fields `p1`, `p2` of type `Point3d` [G].
- **VoxelPoint**: `Point3d` [S1, S2, S3].
- **vSize**: `Vector3d` (or `Point3d` used as vector) [S1, S2, S3].

### Steps
1. **Initialize**:
   - Create an array `IT` of size 4.
   - Create an array `VX` of size 8.
   - Calculate half-dimensions:
     $$ u = S_x / 2 $$
     $$ v = S_y / 2 $$
     $$ w = S_z / 2 $$ [S1, S2, S3].
2. **Create Vertices**:
   Define the 8 corners of the voxel relative to `VoxelPoint`:
   - $VX[0] = \text{VoxelPoint} + (u, v, w)$ [S1, S2, S3].
   - $VX[1] = \text{VoxelPoint} + (-u, v, w)$ [S1, S2, S3].
   - $VX[2] = \text{VoxelPoint} + (-u, -v, w)$ [S1, S2, S3].
   - $VX[3] = \text{VoxelPoint} + (u, -v, w)$ [S1, S2, S3].
   - $VX[4] = \text{VoxelPoint} + (-u, -v, -w)$ [S1, S2, S3].
   - $VX[5] = \text{VoxelPoint} + (u, -v, -w)$ [S1, S2, S3].
   - $VX[6] = \text{VoxelPoint} + (u, v, -w)$ [S1, S2, S3].
   - $VX[7] = \text{VoxelPoint} + (-u, v, -w)$ [S1, S2, S3].
3. **Create Edges (Diagonals)**:
   Connect opposite corners to form the 4 space diagonals:
   - $IT[0] = \text{Line}(VX[0], VX[4])$ [S1, S2, S3].
   - $IT[1] = \text{Line}(VX[1], VX[5])$ [S1, S2, S3].
   - $IT[2] = \text{Line}(VX[2], VX[6])$ [S1, S2, S3].
   - $IT[3] = \text{Line}(VX[3], VX[7])$ [S1, S2, S3].
4. **Return** `IT` [S1, S2, S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Point3d:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

class Line:
    def __init__(self, p1, p2):
        self.p1 = p1
        self.p2 = p2

def compute_2d_6_connected_intersection_target_diagonal(VoxelPoint, vSize):
    # 1. Initialize
    u = vSize.x / 2.0
    v = vSize.y / 2.0
    w = vSize.z / 2.0

    # 2. Create Vertices (8 corners)
    VX = [None] * 8
    VX[0] = Point3d(VoxelPoint.x + u, VoxelPoint.y + v, VoxelPoint.z + w)
    VX[1] = Point3d(VoxelPoint.x - u, VoxelPoint.y + v, VoxelPoint.z + w)
    VX[2] = Point3d(VoxelPoint.x - u, VoxelPoint.y - v, VoxelPoint.z + w)
    VX[3] = Point3d(VoxelPoint.x + u, VoxelPoint.y - v, VoxelPoint.z + w)
    VX[4] = Point3d(VoxelPoint.x - u, VoxelPoint.y - v, VoxelPoint.z - w)
    VX[5] = Point3d(VoxelPoint.x + u, VoxelPoint.y - v, VoxelPoint.z - w)
    VX[6] = Point3d(VoxelPoint.x + u, VoxelPoint.y + v, VoxelPoint.z - w)
    VX[7] = Point3d(VoxelPoint.x - u, VoxelPoint.y + v, VoxelPoint.z - w)

    # 3. Create Edges (4 space diagonals)
    IT = [None] * 4
    IT[0] = Line(VX[0], VX[4])
    IT[1] = Line(VX[1], VX[5])
    IT[2] = Line(VX[2], VX[6])
    IT[3] = Line(VX[3], VX[7])

    return IT
```

### Parameters and Edge Cases
- **Parameters**: Typical values are not given in the sources [S1, S2, S3]. The voxel size `vSize` must be positive; zero dimensions cause degenerate diagonals [G].
- **Precision**: Using floating-point arithmetic for $u, v, w$ and vertex coordinates may introduce small errors in intersection tests [G].
- **Connectivity**: This target ensures 6-connectivity by providing the minimal set of internal paths between opposite corners [S2, S3].

## Operating characteristics
- **Time Complexity**: $O(1)$ to construct the target for a single voxel, requiring a maximum of 4 line-triangle intersection tests per voxel [S2, S3].
- **Memory Complexity**: $O(1)$ per voxel, storing 4 lines and 8 points [S1, S2, S3].
- **Measured performance with hardware, resolution, and scene**: Not given in the sources [S1, S2, S3].
- **Scaling**: Not given in the sources [S1, S2, S3].
- **Strengths**: Uses only 4 lines compared to the 12 lines of the outline target, reducing computational cost during the intersection phase [S2, S3].
- **Limitations**: Only guarantees 6-connectivity (face-adjacency) and does not cover boundary edges or 26-connectivity paths [S1, S2, S3].
- **When to use**: When 6-connectivity is sufficient and minimizing intersection tests is critical [S2, S3].
- **When not to use**: When 26-connectivity is required (use [2D_26_intersectionTarget](23483-2d-26-intersectiontarget.md)) or when boundary accuracy is prioritized over connectivity speed (use the outline target method) [S2, S3].

## Background
This method originates from voxelization algorithms for geospatial applications [S1, S2, S3]. It is specifically designed for curve voxelization to ensure topological correctness and connectivity in voxelized representations of curves and lines [S1, S2, S3]. The distinction between the diagonal target and the outline target highlights the trade-off between the number of intersection tests and the connectivity guarantee [S2, S3].

## Sources
[S1] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
[S2] Voxelization algorithms for geospatial applications, https://www.sciencedirect.com/science/article/pii/S2215016116000029, fetched 2026-10-29
[S3] Voxelization Algorithms for Geospatial Applications, https://www.researchgate.net/publication/290507635_Voxelization_Algorithms_for_Geospatial_Applications, fetched 2026-11-07
