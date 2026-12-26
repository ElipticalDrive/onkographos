# Ray-Cast Style Voxel Filling

Also called: FillVolume, Front-to-Back Scanline Fill, Z-Direction Interior Fill

## Overview
Ray-Cast Style Voxel Filling determines interior voxels by casting rays along the +Z axis through the voxel grid and marking voxels as solid when the ray intersects an outward-facing triangle [S1, unofficial]. It solves the problem of distinguishing interior from exterior space using explicit geometric intersection tests rather than topological winding numbers or pre-computed surface flags [S1, unofficial][S2]. Unlike [Front/Back Face Flagging](1506-front-back-face-flagging.md), which relies on pre-computed normals, this method performs per-voxel ray casting [S1, unofficial]. It differs from [Stochastic Ray-Casting Voxelization](1067-stochastic-ray-casting-voxelization.md) by using deterministic, axis-aligned rays [S2].

## How it works
**Inputs and Outputs:**
- Input: A 3D voxel grid where surface voxels are marked as empty but identified as front-facing or back-facing relative to the Z-axis [S2]. A triangle mesh defined by vertex positions and triangle indices [S1, unofficial].
- Output: The voxel grid with interior voxels marked as solid (`isSolid = 1.0`) [S1, unofficial].

**Data Structures:**
- `Voxel`: Contains `isSolid` (float, 0.0 or 1.0) [S1, unofficial].
- `Triangle`: Struct with `a`, `b`, `c` (float3 vertices) [S1, unofficial].
- Grid dimensions: `_GridWidth`, `_GridHeight`, `_GridDepth` (int) [S1, unofficial].
- Bounds: `_BoundsMin` (float4, x/y/z components) and `_CellHalfSize` (float) [S1, unofficial].
- Transformation: `_WorldToLocalMatrix` (float4x4) [S1, unofficial].

**Parameters:**
- `_TriangleCount`: Total number of triangles in the mesh [S1, unofficial].
- `_CellHalfSize`: Half the side length of a voxel cell [S1, unofficial].
- `_BoundsMin`: Minimum corner of the voxelization bounds [S1, unofficial].

**Algorithm Steps:**
The method is implemented as a compute shader kernel [S1, unofficial].
1. **Dispatch Check**: Verify the thread ID does not exceed grid dimensions; if it does, return immediately [S1, unofficial].
2. **Index Calculation**: Compute the linear voxel index using row-major ordering: `voxelIndex = id.x + _GridWidth * (id.y + _GridHeight * id.z)` [S1, unofficial].
3. **Solid Check**: If `voxels[voxelIndex].isSolid > 0.0`, return immediately [S1, unofficial].
4. **Ray Setup**: Calculate `cellSize = _CellHalfSize * 2.0` [S1, unofficial]. Compute the voxel center in world space as `id * cellSize + _CellHalfSize + _BoundsMin`, then transform it via `_WorldToLocalMatrix` to obtain `rayOrigin` [S1, unofficial]. Set `rayDirection` to `(0, 0, 1)` [S1, unofficial].
5. **Intersection Search**: Initialize `minDistance` to `10000000.0`, `minDistanceNormal` to `(0, 0, 0)`, and `didIntersect` to `false` [S1, unofficial]. Iterate through all triangles in steps of 3, loading vertices from `_MeshVertices` and `_MeshTriangleIndices` [S1, unofficial]. Test each triangle for ray intersection; if a hit occurs at distance `d < minDistance`, update `minDistance`, `minDistanceNormal`, and set `didIntersect = true` [S1, unofficial].
6. **Mark Interior**: After the triangle loop, if `didIntersect` is true and the dot product of `minDistanceNormal` and `rayDirection` is positive, set `voxels[voxelIndex].isSolid = 1.0` [S1, unofficial].

**CPU Scanline Variant:**
An alternative CPU implementation scans along the Z-axis to identify intervals between front-facing and back-facing surface voxels [S2]. It iterates `x` from `0` to `width-1` and `y` from `0` to `height-1` [S2]. For each `(x, y)` column, it finds the first front-facing voxel `ifront` by incrementing `z` while `volume[x, y, z].IsFrontFace()` [S2]. It then finds the first back-facing voxel `iback` by continuing from `ifront` until `volume[x, y, iback].IsBackFace()` [S2]. It fills all voxels from `z2 = ifront` to `iback-1` by setting `voxel.fill = 1` [S2]. If `ifront >= depth` or `iback >= depth`, the column loop breaks [S2].

**Pseudocode (Compute Shader Style):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z
    def cross(self, o): return Vec3(self.y*o.z-self.z*o.y, self.z*o.x-self.x*o.z, self.x*o.y-self.y*o.x)
    def normalize(self): l = (self.dot(self))**0.5; return Vec3(self.x/l, self.y/l, self.z/l) if l > 0 else self

class Mat4:
    def __init__(self, data): self.data = data # 16 floats row-major
    def transform_point(self, p):
        x, y, z = p.x, p.y, p.z
        return Vec3(
            self.data[0]*x + self.data[4]*y + self.data[8]*z + self.data[12],
            self.data[1]*x + self.data[5]*y + self.data[9]*z + self.data[13],
            self.data[2]*x + self.data[6]*y + self.data[10]*z + self.data[14]
        )

def FillVolumeThread(id_x, id_y, id_z, grid_width, grid_height, grid_depth,
                     voxels, mesh_vertices, mesh_indices, triangle_count,
                     cell_half_size, bounds_min, world_to_local_matrix):
    # 1. Bounds check
    if id_x >= grid_width or id_y >= grid_height or id_z >= grid_depth:
        return

    # 2. Calculate voxel index (row-major)
    voxel_index = id_x + grid_width * (id_y + grid_height * id_z)

    # 3. Check if already solid
    if voxels[voxel_index].isSolid > 0.0:
        return

    # 4. Calculate ray origin in world space
    cell_size = cell_half_size * 2.0
    world_pos = Vec3(
        id_x * cell_size + cell_half_size + bounds_min.x,
        id_y * cell_size + cell_half_size + bounds_min.y,
        id_z * cell_size + cell_half_size + bounds_min.z
    )
    ray_origin = world_to_local_matrix.transform_point(world_pos)
    ray_direction = Vec3(0.0, 0.0, 1.0)

    # 5. Ray-Triangle Intersection
    min_distance = 10000000.0
    min_distance_normal = Vec3(0.0, 0.0, 0.0)
    did_intersect = False

    for i in range(0, triangle_count * 3, 3):
        idx0 = mesh_indices[i]
        idx1 = mesh_indices[i+1]
        idx2 = mesh_indices[i+2]

        v0 = mesh_vertices[idx0]
        v1 = mesh_vertices[idx1]
        v2 = mesh_vertices[idx2]

        hit_dist, hit_normal = IntersectsRayTriangle(ray_origin, ray_direction, v0, v1, v2)

        if hit_dist is not None and hit_dist < min_distance:
            min_distance = hit_dist
            min_distance_normal = hit_normal
            did_intersect = True

    # 6. Mark voxel if hit outward-facing surface
    if did_intersect and min_distance_normal.dot(ray_direction) > 0.0:
        voxels[voxel_index].isSolid = 1.0

def IntersectsRayTriangle(ray_origin, ray_direction, v0, v1, v2):
    # Standard Möller-Trumbore intersection test [G]
    epsilon = 0.0000001
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = ray_direction.cross(edge2)
    a = edge1.dot(h)

    if -epsilon < a < epsilon:
        return None, None

    f = 1.0 / a
    s = ray_origin - v0
    u = f * s.dot(h)

    if u < 0.0 or u > 1.0:
        return None, None

    q = s.cross(edge1)
    v = f * ray_direction.dot(q)

    if v < 0.0 or u + v > 1.0:
        return None, None

    t = f * edge2.dot(q)

    if t > epsilon:
        normal = edge1.cross(edge2).normalize()
        return t, normal

    return None, None
```

**Edge Cases and Pitfalls:**
- **Precision**: Ray-triangle intersection tests are sensitive to floating-point precision; a small epsilon is required for parallel checks [S1, unofficial].
- **Boundaries**: Threads outside the grid dimensions must be guarded to prevent out-of-bounds memory access [S1, unofficial].
- **Degenerate Input**: Collinear or zero-area triangles may produce division-by-zero in the intersection test; the epsilon guard handles this [G].

## Subtopics

### [Slice Filling (Simple)](1691-slice-filling-simple.md)
Slice Filling (Simple) fills a 2D slice of the voxel grid along one axis by scanning from both ends toward the center. It solves the problem of determining interior voxels by marking empty space in a buffer until an existing solid voxel is encountered, at which point the scan in that direction stops. It processes slices independently along the X, Y, or Z axis. Choose it when memory bandwidth is limited and 2D cache locality is preferred over 3D ray casting.

### [Solid Voxelization](1695-solid-voxelization.md)
Solid Voxelization fills the interior of a mesh with voxels, producing a fully occupied volume rather than just a surface shell. It extends surface voxelization by determining which interior voxels are enclosed by the mesh boundary. Unlike Ray-Cast Style Voxel Filling, which relies on Z-axis scanning to identify front-to-back intervals, Solid Voxelization employs a two-level grid model for GPU implementations or a 3D scan-filling operation for CPU implementations. Choose it when a fully dense volume representation is required for downstream simulation or rendering.

### Column Filling (Fill Under Cloud)
Column Filling (Fill Under Cloud) fills empty voxels below the first occupied voxel in each (x,z) column with the thermal value of that occupied voxel, marking them as `VOXEL_FREE` [S3, unofficial]. It iterates x and z, then decrements y from the top of the grid until a non-empty cell is found, then continues decrementing y to fill empty cells below with the thermal value of the first non-empty cell [S3, unofficial]. Choose it for atmospheric or thermal volume reconstruction where vertical stratification is physically meaningful.

## Operating characteristics
- **Strengths**: Geometrically accurate; does not rely on topological assumptions or pre-computed surface normals [S1, unofficial].
- **Limitations**: Per-voxel ray casting is computationally expensive for high-resolution grids due to the triangle intersection loop [S1, unofficial].

## Background
Ray-Cast Style Voxel Filling is a method for solid voxelization that uses ray casting to determine interior voxels [S1, unofficial][S2]. It was described in the context of GPU-based voxelization using Unity compute shaders [S1, unofficial] and in tutorials on real-time GPU voxelization [S2].

## Sources
[S1] bzgeb/UnityGPUMeshVoxelizerPart5, https://github.com/bzgeb/UnityGPUMeshVoxelizerPart5, fetched 2026-10-26 (unofficial)
[S2] Real-Time GPU-Based Voxelizer - GitHub Pages, https://freder.github.io/UnityGraphicsProgrammingBook1/html-translated/vol2/Chapter%201%20_%20Real-Time%20GPU-Based%20Voxelizer.html, fetched 2026-10-27
[S3] AlfonsoLRz/tpc-anomalies, https://github.com/AlfonsoLRz/tpc-anomalies, fetched 2026-10-27 (unofficial)
