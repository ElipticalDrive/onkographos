# Tetrahedron Face Extraction
## Overview
Computes the four planar faces (unit normals and distances to the origin) from a tetrahedron specified by its four vertices [S1, unofficial]. It converts vertex-based geometry into half-space representations, differing from general polyhedral methods by operating directly on the simplest 3D simplex [S1, unofficial]. Builds on [Ray-Tetrahedron Intersection](2525-ray-tetrahedron-intersection.md).
## How it works
**Inputs and Outputs**
- **Input**: `verts`, an array of four 3D vectors defining the tetrahedron vertices [S1, unofficial].
- **Output**: `faces`, an array of four plane structures containing a normal vector $\mathbf{n}$ and a scalar distance $d$ [S1, unofficial].
**Data Structures**
- `Vec3`: A 3D vector with components $(x, y, z)$ [G].
- `Plane`: A plane structure with components $\mathbf{n}$ (unit normal) and $d$ (distance to origin) [G].
**Algorithm Steps**
For each face $i \in \{0, 1, 2, 3\}$:
1. Identify the three vertices forming the face opposite to vertex $i$ [S1, unofficial].
2. Compute two edge vectors from these vertices: $\mathbf{e}_1 = \text{verts}[j] - \text{verts}[k]$ and $\mathbf{e}_2 = \text{verts}[l] - \text{verts}[k]$ [G].
3. Compute the unnormalized normal vector: $\mathbf{n}_{\text{raw}} = \mathbf{e}_1 \times \mathbf{e}_2$ [G].
4. Normalize the normal vector: $\mathbf{n} = \mathbf{n}_{\text{raw}} / \|\mathbf{n}_{\text{raw}}\|$ [G].
5. Compute the distance from the origin to the plane: $d = -\mathbf{n} \cdot \text{verts}[k]$ [G].
6. Store $\mathbf{n}$ and $d$ in `faces[i]` [S1, unofficial].
**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def dot(self, other): return self.x * other.x + self.y * other.y + self.z * other.z
    def norm(self): return (self.x**2 + self.y**2 + self.z**2)**0.5

class Plane:
    def __init__(self, n, d): self.n, self.d = n, d

def cross_product(a, b):
    return Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)

def tetrahedron_face_extraction(verts):
    faces = [None] * 4
    face_indices = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]
    for i in range(4):
        idx = face_indices[i]
        v0, v1, v2 = verts[idx[0]], verts[idx[1]], verts[idx[2]]
        e1 = Vec3(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z)
        e2 = Vec3(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z)
        n_raw = cross_product(e1, e2)
        length = n_raw.norm()
        if length == 0:
            n = Vec3(0, 0, 0)
            d = 0.0
        else:
            n = Vec3(n_raw.x / length, n_raw.y / length, n_raw.z / length)
            d = -n.dot(v0)
        faces[i] = Plane(n, d)
    return faces
```
**Edge Cases and Pitfalls**
- **Degenerate Tetrahedra**: If vertices are coplanar or coincident, the cross product magnitude is zero [G]. The implementation must guard against division by zero [G].
- **Winding Order**: The normal direction depends on vertex ordering [G]. Consistent winding is required for reliable inside/outside tests [G].
- **Precision**: Floating-point errors may occur with near-collinear vertices [G].
## Subtopics

### [Tetrahedron Signed Volume Calculation](5923-tetrahedron-signed-volume-calculation.md)
Calculates the signed volume of a tetrahedron defined by four input vertices. Positive volume indicates a specific winding order, while a negative result indicates the opposite orientation. This method serves as a foundational geometric primitive for orientation checks and volume denominators, differing from general polyhedral methods by operating directly on the simplest 3D simplex. Choose it when orientation validation or volume-based weighting is required during tetrahedral traversal [G].

## Operating characteristics
- **Time Complexity**: $O(1)$ per tetrahedron, involving a fixed number of arithmetic operations [G].
- **Memory Complexity**: $O(1)$ auxiliary space, requiring storage for four plane structures [G].
- **Measured Performance**: Not given in the sources [S1, unofficial].
- **Scaling**: Not given in the sources [S1, unofficial].
- **Strengths**: Deterministic and fast for simple tetrahedral meshes [G].
- **Limitations**: Numerical stability depends on vertex distribution; degenerate inputs produce zero-magnitude normals [G].
- **When to Use**: When ray-tetrahedron intersection is required and geometry is defined by vertices [G].
- **When Not**: When higher-order elements or non-convex cells are used [G].
## Background
Originates from the `r3d` codebase [S1, unofficial]. It is used in ray casting through tetrahedral meshes to provide plane equations for intersection tests [S1, unofficial].
## Sources
[S1] devonmpowell/r3d, https://github.com/devonmpowell/r3d, fetched 2026-10-27 (unofficial)
