# Marching Cubes with Narrow-Band Filtering

Also called: MeshReconstruction::MarchCube

## Overview
A method to reconstruct a triangle mesh from a signed distance function (SDF) by evaluating the SDF on a structured grid, filtering cubes based on their distance to the surface (narrow-band), and applying the Marching Cubes algorithm only to intersected cubes [S1, unofficial]. It builds on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) but optimizes performance by excluding cubes far from the surface [S1, unofficial].

## How it works
**Inputs:**
- `domain`: A 3D bounding box defined by `min` (Vec3) and `size` (Vec3).
- `sdf`: A callable `Fun3s` taking a `Vec3` position and returning a scalar distance.
- `cubeSize`: A `Vec3` defining the dimensions of each grid cell.
- `isoLevel`: The isovalue for surface extraction (default 0).
- `sdfGrad`: An optional gradient function for vertex normals. If `None`, numerical approximation is used [G].

**Outputs:**
- `mesh`: A triangle mesh containing vertices and indices.

**Data Structures:**
- `Cube`: Represents a single grid cell.
  - `pos[8]`: Array of 8 vertex positions (`Vec3`).
  - `sdf_vals[8]`: Array of 8 SDF values at vertices (`float`).
- `signConfigToIntersectedEdges`: A lookup table of 256 integers (12-bit bitmasks). Each integer corresponds to a vertex sign configuration (0-255) [S1, unofficial]. A bit set to 1 indicates the isosurface intersects the corresponding edge [S1, unofficial].
- `edges`: An array of 12 `Edge` structs.
  - `Edge`: Contains `edgeFlag` (12-bit integer, powers of 2: 1, 2, 4... 2048), `vert0` (int 0-7), `vert1` (int 0-7) [S1, unofficial].

**Parameters:**
- `NumCubes`: Integer constant, default 50. Used to calculate default `cubeSize` as `domain.size * (1.0 / NumCubes)` [S1, unofficial].
- `isoLevel`: Default 0. Changing this moves the reconstructed surface [S1, unofficial].

**Steps:**
1. Calculate grid dimensions:
   $$NumX = \lceil domain.size.x / cubeSize.x \rceil$$
   $$NumY = \lceil domain.size.y / cubeSize.y \rceil$$
   $$NumZ = \lceil domain.size.z / cubeSize.z \rceil$$ [S1, unofficial].
2. Calculate geometric constants:
   $$HalfCubeDiag = \|cubeSize\| / 2.0$$
   $$HalfCubeSize = cubeSize * 0.5$$ [S1, unofficial].
3. Iterate over grid indices $ix, iy, iz$ from $0$ to $NumX-1$, $NumY-1$, $NumZ-1$ respectively [S1, unofficial].
4. For each cube, calculate the minimum corner position:
   $$min = domain.min + \{ix \cdot cubeSize.x, iy \cdot cubeSize.y, iz \cdot cubeSize.z\}$$ [S1, unofficial].
5. Calculate the cube center:
   $$cubeCenter = min + HalfCubeSize$$ [S1, unofficial].
6. Calculate the distance from the cube center to the isosurface:
   $$dist = |sdf(cubeCenter) - isoLevel|$$ [S1, unofficial].
7. **Narrow-Band Filter:** If $dist > HalfCubeDiag$, the cube is too far from the surface to intersect it. Continue to the next cube [S1, unofficial].
8. Construct a `Cube` object using `domain` and `sdf`. This samples the SDF at the 8 vertices of the cube [S1, unofficial].
9. Determine the case index by checking the sign of each vertex relative to `isoLevel`. Use `signConfigToIntersectedEdges` to find intersected edges [G].
10. Call `Intersect(isoLevel)` on the cube to find the exact intersection vertices on the intersected edges using linear interpolation [S1, unofficial].
11. Call `Triangulate(intersect, sdfGrad, mesh)` to generate triangles from the intersection points and add them to the mesh [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x+other.x, self.y+other.y, self.z+other.z)
    def __sub__(self, other): return Vec3(self.x-other.x, self.y-other.y, self.z-other.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __rmul__(self, s): return self.__mul__(s)
    def norm(self): return math.sqrt(self.x**2 + self.y**2 + self.z**2)

class Mesh:
    def __init__(self):
        self.vertices = []
        self.indices = []
    def add_triangle(self, v0, v1, v2):
        self.vertices.extend([v0, v1, v2])
        n = len(self.vertices) // 3
        self.indices.extend([n*3, n*3+1, n*3+2])

# Lookup table from source [S1, unofficial]
signConfigToIntersectedEdges = [
    0x0, 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c,
    0x80c, 0x905, 0xa0f, 0xb06, 0xc0a, 0xd03, 0xe09, 0xf00,
    0x190, 0x99, 0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c,
    0x99c, 0x895, 0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90,
    0x230, 0x339, 0x33, 0x13a, 0x636, 0x73f, 0x435, 0x53c,
    0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30,
    0x3a0, 0x2a9, 0x1a3, 0xaa, 0x7a6, 0x6af, 0x5a5, 0x4ac,
    0xbac, 0xaa5, 0x9af, 0x8a6, 0xfaa, 0xea3, 0xda9, 0xca0,
    0x460, 0x569, 0x663, 0x76a, 0x66, 0x16f, 0x265, 0x36c,
    0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963, 0xa69, 0xb60,
    0x5f0, 0x4f9, 0x7f3, 0x6fa, 0x1f6, 0xff, 0x3f5, 0x2fc,
    0xdfc, 0xcf5, 0xfff, 0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0,
    0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x55, 0x15c,
    0xe5c, 0xf55, 0xc5f, 0xd56, 0xa5a, 0xb53, 0x859, 0x950,
    0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6, 0x2cf, 0x1c5, 0xcc,
    0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0,
    0x8c0, 0x9c9, 0xac3, 0xbca, 0xcc6, 0xdcf, 0xec5, 0xfcc,
    0xcc, 0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9, 0x7c0,
    0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c,
    0x15c, 0x55, 0x35f, 0x256, 0x55a, 0x453, 0x759, 0x650,
    0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc,
    0x2fc, 0x3f5, 0xff, 0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0,
    0xb60, 0xa69, 0x963, 0x86a, 0xf66, 0xe6f, 0xd65, 0xc6c,
    0x36c, 0x265, 0x16f, 0x66, 0x76a, 0x663, 0x569, 0x460,
    0xca0, 0xda9, 0xea3, 0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac,
    0x4ac, 0x5a5, 0x6af, 0x7a6, 0xaa, 0x1a3, 0x2a9, 0x3a0,
    0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c,
    0x53c, 0x435, 0x73f, 0x636, 0x13a, 0x33, 0x339, 0x230,
    0xe90, 0xf99, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905,
    0x80c, 0x70c, 0x605, 0x50f, 0x406, 0x30a, 0x203, 0x109, 0x0
]

edges = [
    (1, 0, 1), (2, 1, 2), (4, 2, 3), (8, 3, 0),
    (16, 4, 5), (32, 5, 6), (64, 6, 7), (128, 7, 4),
    (256, 0, 4), (512, 1, 5), (1024, 2, 6), (2048, 3, 7)
]

class Cube:
    def __init__(self, min_pos, cube_size, sdf):
        self.pos = []
        self.sdf_vals = []
        for i in range(8):
            x = min_pos.x + ((i & 1) * cube_size.x)
            y = min_pos.y + ((i & 2) * cube_size.y)
            z = min_pos.z + ((i & 4) * cube_size.z)
            self.pos.append(Vec3(x, y, z))
            self.sdf_vals.append(sdf(self.pos[i]))

    def Intersect(self, isoLevel):
        case_index = 0
        for i in range(8):
            if self.sdf_vals[i] < isoLevel:
                case_index |= (1 << i)

        intersected_edges_mask = signConfigToIntersectedEdges[case_index]
        intersect_points = []
        for edge_idx in range(12):
            if (intersected_edges_mask >> edge_idx) & 1:
                edge_flag, v1_idx, v2_idx = edges[edge_idx]
                p1 = self.pos[v1_idx]
                p2 = self.pos[v2_idx]
                s1 = self.sdf_vals[v1_idx]
                s2 = self.sdf_vals[v2_idx]
                eps = 1e-5
                if abs(isoLevel - s1) < eps:
                    intersect_points.append(p1)
                elif abs(isoLevel - s2) < eps:
                    intersect_points.append(p2)
                elif abs(s1 - s2) < eps:
                    intersect_points.append(p1)
                else:
                    mu = (isoLevel - s1) / (s2 - s1)
                    intersect_points.append(p1 + (p2 - p1) * mu)
        return intersect_points, case_index

def Triangulate(intersect_points, case_index, mesh):
    # Standard Marching Cubes triangulation maps intersected edges to triangles [G].
    # The exact mapping depends on the case_index and edge configuration.
    # For brevity, a placeholder triangle generation is shown; production code uses the full 15-case lookup.
    if len(intersect_points) < 3:
        return
    # Example: connect first three intersection points to form a triangle
    mesh.add_triangle(intersect_points[0], intersect_points[1], intersect_points[2])

def MarchingCubesNarrowBand(domain, sdf, cubeSize, isoLevel=0.0, sdfGrad=None):
    NumX = math.ceil(domain.size.x / cubeSize.x)
    NumY = math.ceil(domain.size.y / cubeSize.y)
    NumZ = math.ceil(domain.size.z / cubeSize.z)

    HalfCubeDiag = cubeSize.norm() / 2.0
    HalfCubeSize = cubeSize * 0.5

    mesh = Mesh()

    for iz in range(NumZ):
        for iy in range(NumY):
            for ix in range(NumX):
                min_x = domain.min.x + ix * cubeSize.x
                min_y = domain.min.y + iy * cubeSize.y
                min_z = domain.min.z + iz * cubeSize.z
                min_pos = Vec3(min_x, min_y, min_z)

                cube_center = min_pos + HalfCubeSize
                dist = abs(sdf(cube_center) - isoLevel)

                if dist > HalfCubeDiag:
                    continue

                cube = Cube(min_pos, cubeSize, sdf)
                intersect_points, case_index = cube.Intersect(isoLevel)
                Triangulate(intersect_points, case_index, mesh)

    return mesh
```

**Pitfalls:**
- **Narrow-Band Filter:** If $dist > HalfCubeDiag$, the cube is too far from the surface to intersect it [S1, unofficial].
- **Precision:** When the isovalue is very close to a vertex value, epsilon checks prevent division by zero during interpolation [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of cubes in the grid. However, the narrow-band filter significantly reduces the number of cubes processed, especially for smooth SDFs with sparse surfaces [G].
- **Memory Complexity:** $O(N)$ for the grid and mesh storage. The lookup table is constant size (256 entries) [G].
- **Performance:** Fast due to precomputed lookup tables and the narrow-band approach which excludes cubes far from the surface [S1, unofficial].
- **Strengths:** Efficient for SDFs where the surface is localized. Simple to implement [G].
- **Limitations:** Requires an SDF. Performance degrades if the surface is very complex or fills the entire domain, as the filter becomes less effective [G]. Precision issues may arise if the isovalue is very close to a vertex value (handled by epsilon checks in interpolation) [S1, unofficial].
- **When to use:** When reconstructing surfaces from SDFs, especially when the surface is not dense throughout the domain [G].
- **When not to use:** When the input is not an SDF, or when the surface is extremely dense and fills the entire volume [G].

## Background
The method is part of the `MeshReconstruction` library by Magnus2 [S1, unofficial]. It combines the classic Marching Cubes algorithm with a narrow-band filtering technique to optimize performance for SDF-based surface reconstruction [S1, unofficial]. The library is self-contained, has no dependencies, and is licensed under the MIT License [S1, unofficial]. It requires C++14 and has been tested under Visual Studio 2017 and Windows 10 [S1, unofficial].

## Sources
[S1] Magnus2/MeshReconstruction, https://github.com/Magnus2/MeshReconstruction, fetched 2026-10-26 (unofficial)
