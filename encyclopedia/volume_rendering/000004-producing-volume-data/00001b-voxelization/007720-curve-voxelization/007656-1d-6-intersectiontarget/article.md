# 1D_6_intersectionTarget

Also called: 1D mesh ensuring 6-connectivity, Diagonal mesh target for 1D inputs

## Overview
The `1D_6_intersectionTarget` method generates a 3D mesh geometry used as an intersection target within each candidate voxel during the voxelization of 1D inputs (lines, polylines, or curves) [S1]. Its primary purpose is to guarantee 6-connectivity (face-adjacency) in the resulting voxel set by ensuring that any curve passing through a voxel intersects this internal mesh [S1]. Unlike the cube outline target, which traces the voxel edges, this method uses a diagonal mesh structure composed of triangles to determine intersection [S1]. It is a core component of the Curve Voxelization pipeline, specifically designed to resolve the topological connectivity of the output volume data [S1].

## How it works
The algorithm constructs a static mesh defined relative to the center of a voxel [S1]. This mesh consists of 9 vertices and 12 triangular faces [S1]. The construction relies on the voxel's center point and half-dimensions along the X, Y, and Z axes [S1].

### Inputs and Outputs
*   **Input:**
    *   `vSize`: A 3D vector representing the voxel dimensions $(X, Y, Z)$ [S1].
    *   `VoxelPoint`: A 3D point representing the center of the voxel [S1].
*   **Output:**
    *   `IntersectionTarget`: A mesh object containing the defined vertices and faces [S1].

### Data Structures
The mesh is defined by two arrays:
1.  **Vertices**: An array of 9 3D points (`Point3d[9]`) [S1].
2.  **Faces**: A list of 12 triangles, where each triangle is defined by three indices into the `Vertices` array [S1].

### Parameters
*   $u = \frac{vSize.X}{2}$
*   $v = \frac{vSize.Y}{2}$
*   $w = \frac{vSize.Z}{2}$

These represent the half-width, half-height, and half-depth of the voxel, respectively [S1].

### Steps
1.  **Initialize**: Create an empty mesh object `IntersectionTarget` [S1]. Calculate $u, v, w$ [S1]. Initialize the `Vertices` array of size 9 [S1]. Set `Vertices[0]` to `VoxelPoint` [S1].
2.  **Create Vertices**: Compute the remaining 8 vertices by adding or subtracting the half-dimensions from `VoxelPoint` [S1]. The indices correspond to specific corners/edges relative to the center:
    *   `Vertices[1]` = `VoxelPoint` $- (u, v, w)$
    *   `Vertices[2]` = `VoxelPoint` $- (-u, v, w)$
    *   `Vertices[3]` = `VoxelPoint` $- (-u, -v, w)$
    *   `Vertices[4]` = `VoxelPoint` $- (u, -v, w)$
    *   `Vertices[5]` = `VoxelPoint` $+ (-u, -v, w)$
    *   `Vertices[6]` = `VoxelPoint` $+ (u, -v, w)$
    *   `Vertices[7]` = `VoxelPoint` $+ (u, v, w)$
    *   `Vertices[8]` = `VoxelPoint` $+ (-u, v, w)$
    [S1]
3.  **Create Faces**: Add 12 triangles to the mesh using the vertex indices [S1]. The faces are defined as follows:
    *   $(0, 1, 2)$
    *   $(0, 2, 6)$
    *   $(0, 6, 5)$
    *   $(0, 5, 1)$
    *   $(0, 4, 1)$
    *   $(0, 5, 8)$
    *   $(0, 8, 7)$
    *   $(0, 7, 3)$
    *   $(0, 3, 4)$
    *   $(0, 4, 8)$
    *   $(0, 7, 6)$
    *   $(0, 2, 3)$
    [S1]
4.  **Return**: Attach the `Vertices` and `Faces` to the `IntersectionTarget` mesh and return it [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3d:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other):
        return Vector3d(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other):
        return Vector3d(self.x - other.x, self.y - other.y, self.z - other.z)
    def __neg__(self):
        return Vector3d(-self.x, -self.y, -self.z)

class Point3d(Vector3d):
    pass

class Mesh:
    def __init__(self):
        self.Vertices = []
        self.Faces = []

def _1d_6_intersection_target(vSize, voxel_point):
    # 1. Initialize
    u = vSize.x / 2.0
    v = vSize.y / 2.0
    w = vSize.z / 2.0
    
    # Vertices array of size 9
    vertices = [None] * 9
    vertices[0] = voxel_point
    
    # 2. Create vertices
    vertices[1] = voxel_point - Vector3d(+u, +v, +w)
    vertices[2] = voxel_point - Vector3d(-u, +v, +w)
    vertices[3] = voxel_point - Vector3d(-u, -v, +w)
    vertices[4] = voxel_point - Vector3d(+u, -v, +w)
    vertices[5] = voxel_point + Vector3d(-u, -v, +w)
    vertices[6] = voxel_point + Vector3d(+u, -v, +w)
    vertices[7] = voxel_point + Vector3d(+u, +v, +w)
    vertices[8] = voxel_point + Vector3d(-u, +v, +w)
    
    # 3. Create faces
    # Each tuple represents a triangle (v1, v2, v3)
    faces = [
        (0, 1, 2), (0, 2, 6),
        (0, 6, 5), (0, 5, 1),
        (0, 4, 1), (0, 5, 8),
        (0, 8, 7), (0, 7, 3),
        (0, 3, 4), (0, 4, 8),
        (0, 7, 6), (0, 2, 3)
    ]
    
    # 4. Return
    intersection_target = Mesh()
    intersection_target.Vertices = vertices
    intersection_target.Faces = faces
    return intersection_target
```

### Edge Cases and Pitfalls
*   **Triangle Count**: The source explicitly states that this target produces 12 triangles and that this number "cannot be reduced" for this specific 6-connected result type [S1].
*   **Quadrangular vs Triangular**: The source notes that a naive implementation might produce 12 quadrangular faces (24 triangles), but the algorithm described here specifically constructs 12 triangles [S1]. Implementers should ensure they use the triangular decomposition provided, not a quadrangular one, for efficiency and correctness as defined in the source [S1].

## Subtopics

### Cube Outline Target
An alternative intersection target that uses the edges of the voxel cube. It is compared against the diagonal mesh target in terms of performance, with the diagonal target being more efficient for 1D inputs. Choose this when edge-based intersection testing is preferred over triangular decomposition. See [Cube Outline Target](23485-cube-outline-target.md).

### 2D Diagonal Mesh Target
A 2D analog used for 2D inputs, producing 8 lines compared to 12 lines for the outline, yielding a 1.5× speedup in that context [S1]. Choose this when processing planar curves or 2D rasterization. See [2D 6-Connected Intersection Target](23484-2d-6-connected-intersection-target.md).

## Operating characteristics
*   **Complexity**: The construction of the mesh is $O(1)$ per voxel, as it involves a fixed number of arithmetic operations and array assignments (9 vertices, 12 faces) [S1].
*   **Performance**: The source compares the diagonal mesh target to the cube outline target, noting that the diagonal target has 12 triangles and cannot be reduced, implying a fixed computational cost per voxel for intersection testing [S1].
*   **Memory**: Requires storage for 9 vertices and 12 faces per voxel candidate [S1].
*   **Strengths**: Guarantees 6-connectivity for 1D inputs [S1].
*   **Limitations**: The fixed number of triangles (12) means it cannot be optimized further by reducing face count for this connectivity type [S1].

## Background
The `1D_6_intersectionTarget` algorithm is described in the context of voxelization algorithms for geospatial applications [S1]. It is part of a broader methodology for converting 1D geometric primitives (lines, polylines) into 3D voxel grids with guaranteed topological connectivity [S1]. The specific algorithm is labeled as "Algorithm 5" in the source literature [S1].

## Sources
[S1] Voxelization algorithms for geospatial applications, https://www.sciencedirect.com/science/article/pii/S2215016116000029, fetched 2026-10-29
