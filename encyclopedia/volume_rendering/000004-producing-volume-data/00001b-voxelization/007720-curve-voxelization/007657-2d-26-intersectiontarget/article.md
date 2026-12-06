# 2D_26_intersectionTarget
Also called: 2D mesh ensuring 26 connectivity, Diagonal line target for 2D inputs, Diagonal target for 2D inputs
## Overview
The 2D_26_intersectionTarget method generates a geometric intersection test primitive for voxelizing 2D surfaces into a 3D voxel grid with 26-connectivity [S1, S2, S3]. It constructs a line array consisting of three axis-aligned lines passing through the voxel center and connecting opposite face centers [S1, S2, S3]. This differs from the [2D 6-Connected Intersection Target](23484-2d-6-connected-intersection-target.md), which uses the voxel's face outlines, by providing a simpler cross-shaped target that still enforces 26-connectivity for surface voxelization [S1, S2, S3].
## How it works
### Inputs and Outputs
- **Input**: `voxel_point` (the reference corner of the voxel, typically the minimum corner), `vSize` (a `Vector3d` representing the voxel dimensions $w_x, w_y, w_z$) [S1, S2, S3].
- **Output**: An array `IntersecTarget` of 3 `Line` objects [S1, S2, S3].

### Data Structures
- `Point3d`: A structure with fields `x`, `y`, `z` (double precision) [G].
- `Vector3d`: A structure with fields `X`, `Y`, `Z` (double precision) [G].
- `Line`: A structure defined by two `Point3d` endpoints, `p1` and `p2` [G].
- `IntersecTarget`: An array of 3 `Line` objects [S1, S2, S3].
- `Vertices`: An array of 6 `Point3d` objects [S1, S2, S3].

### Steps
1. **Initialize**: Create `IntersecTarget` array of size 3 and `Vertices` array of size 6 [S1, S2, S3]. Calculate half-dimensions: $u = \frac{vSize.X}{2}$, $v = \frac{vSize.Y}{2}$, $w = \frac{vSize.Z}{2}$ [S1, S2, S3].
2. **Create Vertices**: Place vertices at the centers of the voxel's faces relative to `VoxelPoint` [S1, S2, S3].
   - $Vertices[0] = VoxelPoint + (u, 0, 0)$ [S1, S2, S3]
   - $Vertices[1] = VoxelPoint + (0, v, 0)$ [S1, S2, S3]
   - $Vertices[2] = VoxelPoint + (0, 0, w)$ [S1, S2, S3]
   - $Vertices[3] = VoxelPoint + (-u, 0, 0)$ [S1, S2, S3]
   - $Vertices[4] = VoxelPoint + (0, -v, 0)$ [S1, S2, S3]
   - $Vertices[5] = VoxelPoint + (0, 0, -w)$ [S1, S2, S3]
3. **Create Edges**: Connect opposite face centers through the voxel center [S1, S2, S3].
   - For $i$ from 0 to 2: $IntersecTarget[i] = Line(Vertices[i], Vertices[i+3])$ [S1, S2, S3].
4. **Return**: Return `IntersecTarget` [S1, S2, S3].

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

def d2_26_intersection_target(voxel_point, vSize):
    IntersecTarget = [None] * 3
    Vertices = [None] * 6
    u = vSize.X / 2
    v = vSize.Y / 2
    w = vSize.Z / 2
    Vertices[0] = Point3d(voxel_point.x + u, voxel_point.y, voxel_point.z)
    Vertices[1] = Point3d(voxel_point.x, voxel_point.y + v, voxel_point.z)
    Vertices[2] = Point3d(voxel_point.x, voxel_point.y, voxel_point.z + w)
    Vertices[3] = Point3d(voxel_point.x - u, voxel_point.y, voxel_point.z)
    Vertices[4] = Point3d(voxel_point.x, voxel_point.y - v, voxel_point.z)
    Vertices[5] = Point3d(voxel_point.x, voxel_point.y, voxel_point.z - w)
    for i in range(3):
        IntersecTarget[i] = Line(Vertices[i], Vertices[i + 3])
    return IntersecTarget
```

### Edge Cases and Pitfalls
- **Degenerate Voxels**: If any dimension of `vSize` is zero, the half-dimensions $u, v, w$ become zero, collapsing the lines to points [G].
- **Coordinate System**: The definition assumes `VoxelPoint` is the reference corner relative to which offsets are applied [S1, S2, S3].
- **Intersection Test**: The resulting lines are used in a `TriangleIntersectsLine` test to determine voxel occupancy [S1, S2, S3].

## Operating characteristics
- **Time Complexity**: The construction of the intersection target is $O(1)$, involving a fixed number of arithmetic operations and array assignments [G]. The intersection test itself depends on the number of surface primitives (e.g., triangles) tested against the 3 lines [S1, S2, S3].
- **Memory Complexity**: $O(1)$ for the intersection target structure (3 lines, 6 points) [G].
- **Strengths**: Ensures 26-connectivity for 2D surface inputs, which is crucial for preserving topology in voxelization [S1, S2, S3]. The diagonal target is 1.5 times faster than the cube outline target composed of 12 lines [S3].
- **Limitations**: It may mark voxels as occupied if the diagonal lines intersect the surface but the voxel body does not, which is inherent to 26-connectivity definitions [G].
- **When to use**: When 26-connectivity is required for the voxelized surface [S1, S2, S3].
- **When not to use**: When 6-connectivity is sufficient and performance is a higher priority [S1, S2, S3].

## Background
The method is presented as Algorithm 8 in the source literature [S1, S2, S3]. It is part of a family of intersection targets designed to ensure specific connectivity levels (6, 18, 26) in voxel grids [S1, S2, S3]. The 2D_26_intersectionTarget specifically addresses the need for 26-connectivity for 2D inputs (surfaces) in a 3D grid [S1, S2, S3].

## Sources
[S1] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
[S2] Voxelization algorithms for geospatial applications, https://www.sciencedirect.com/science/article/pii/S2215016116000029, fetched 2026-10-29
[S3] Voxelization Algorithms for Geospatial Applications, https://www.researchgate.net/publication/290507635_Voxelization_Algorithms_for_Geospatial_Applications, fetched 2026-11-07
