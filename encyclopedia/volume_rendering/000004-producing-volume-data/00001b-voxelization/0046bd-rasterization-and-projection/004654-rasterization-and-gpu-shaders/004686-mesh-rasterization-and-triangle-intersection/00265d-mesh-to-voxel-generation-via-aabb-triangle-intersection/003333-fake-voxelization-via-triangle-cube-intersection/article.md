# Fake Voxelization via Triangle-Cube Intersection

Also called: Laine's method implementation, Mesh Voxelization (DGtal), MeshVoxelizer, Triangle Digitization, Triangle Rasterization into Voxels

## Overview
Fake Voxelization via Triangle-Cube Intersection is a surface-only voxelization technique that digitizes a triangulated mesh by independently testing each triangle against a grid of axis-aligned cubes (voxels) [S1, S3]. Unlike solid voxelization methods that fill the interior volume using Constructive Solid Geometry (CSG), this approach outputs only the voxels intersected by the mesh surface, making it computationally simpler and suitable for generating surface representations [S2, unofficial][S3]. It is distinguished from its siblings by its independence from tessellation depth and its reliance on a template-based intersection test to control topological separability (6- or 26-connectivity) [S1, S3].

## How it works
**Inputs:**
- A triangulated mesh $M$ consisting of vertices and triangles [S1, S3].
- A 3D domain defined by an origin $O$ and dimensions $D_x, D_y, D_z$, representing the voxel grid resolution [S1, S3].
- A scale factor $S$ (e.g., 15.0) defining the relationship between mesh coordinates and grid units [S1, S3].
- A separability parameter $K \in \{6, 26\}$ determining the topology of the resulting digital set [S1, S3].

**Outputs:**
- A digital set containing the grid points of all voxels intersected by at least one triangle in $M$ [S1, S3].

**Data Structures:**
- **Mesh:** List of triangles, where each triangle is defined by three 3D points $(v_1, v_2, v_3)$ [S1, S3].
- **DigitalSet:** A collection of integer grid points $(i, j, k)$ representing occupied voxels [S1, S3].
- **Template:** A geometric structure centered at a grid point, used to define the intersection criteria [S1, S3]. The geometry of the template controls the topology of the resulting digital set for 6- and 26-separability, but the exact geometric definition is implementation-specific [S1, S3][G].

**Algorithm Steps:**
1. **Preprocessing:** If the input mesh contains non-triangular faces, triangulate them using a naive fan approach [S1, S3].
2. **Initialization:** Create an empty digital set for the specified domain [S1, S3].
3. **Iteration:** For each triangle $t$ in the mesh:
    a. Compute the axis-aligned bounding box (AABB) of the triangle in grid coordinates [S2, unofficial].
    b. Iterate through all voxels $v$ within this bounding box [S2, unofficial].
    c. Perform an intersection test between triangle $t$ and the template centered at voxel $v$ [S1, S3].
    d. If the intersection test is true, add the grid point to the digital set [S1, S3].
4. **Parallelization:** The iteration over triangles can be parallelized using OpenMP [S1, S3].

**Intersection Test:**
The core operation is determining if a triangle intersects a template centered at a grid point [S1, S3]. This is typically implemented as a triangle-cube intersection test, potentially refined by the template geometry [S1, S3]. A common optimization is to limit the voxel iteration to the AABB of the triangle [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fake_voxelization(mesh, origin, size, scale_factor, separability):
    """
    Voxelize a mesh using fake voxelization via triangle-cube intersection.
    
    Args:
        mesh: List of faces, each face is a list of 3D points (x, y, z).
        origin: Tuple (ox, oy, oz) representing the grid origin.
        size: Tuple (dx, dy, dz) representing the grid dimensions.
        scale_factor: Float scaling mesh coordinates to grid units.
        separability: Integer, either 6 or 26.
        
    Returns:
        A set of voxel coordinates (ix, iy, iz).
    """
    voxels = set()
    
    # Preprocess mesh: ensure all faces are triangles using fan triangulation [G]
    triangles = []
    for face in mesh:
        if len(face) == 3:
            triangles.append(face)
        else:
            v0 = face[0]
            for i in range(1, len(face) - 1):
                triangles.append([v0, face[i], face[i+1]])
                
    for triangle in triangles:
        # Transform vertices to grid coordinates
        grid_verts = [((v[0] - origin[0]) / scale_factor, 
                       (v[1] - origin[1]) / scale_factor, 
                       (v[2] - origin[2]) / scale_factor) for v in triangle]
        
        # Determine bounding box of the triangle in grid coordinates [S2, unofficial]
        min_x = min(v[0] for v in grid_verts)
        max_x = max(v[0] for v in grid_verts)
        min_y = min(v[1] for v in grid_verts)
        max_y = max(v[1] for v in grid_verts)
        min_z = min(v[2] for v in grid_verts)
        max_z = max(v[2] for v in grid_verts)
        
        # Iterate through all voxels within this bounding box [S2, unofficial]
        for ix in range(math.floor(min_x), math.ceil(max_x) + 1):
            for iy in range(math.floor(min_y), math.ceil(max_y) + 1):
                for iz in range(math.floor(min_z), math.ceil(max_z) + 1):
                    # Compute voxel AABB in world coordinates
                    cx = origin[0] + (ix + 0.5) * scale_factor
                    cy = origin[1] + (iy + 0.5) * scale_factor
                    cz = origin[2] + (iz + 0.5) * scale_factor
                    half = scale_factor / 2.0
                    
                    # Perform an intersection test between triangle t and the template centered at voxel v [S1, S3]
                    if sat_triangle_aabb(triangle, cx - half, cx + half, cy - half, cy + half, cz - half, cz + half):
                        # If the intersection is true, add the grid point to the digital set [S1, S3]
                        voxels.add((ix, iy, iz))
                        
    return voxels

def sat_triangle_aabb(triangle, min_x, max_x, min_y, max_y, min_z, max_z):
    """
    Separating Axis Theorem for triangle vs AABB [G].
    Returns True if they intersect, False otherwise.
    """
    v0, v1, v2 = triangle
    bc = ((min_x + max_x)/2, (min_y + max_y)/2, (min_z + max_z)/2)
    be = ((max_x - min_x)/2, (max_y - min_y)/2, (max_z - min_z)/2)
    
    e1 = (v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2])
    e2 = (v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2])
    t_n = cross(e1, e2)
    
    # Test box axes (x, y, z)
    for axis in [(1,0,0), (0,1,0), (0,0,1)]:
        p0 = dot(v0, axis); p1 = dot(v1, axis); p2 = dot(v2, axis)
        min_p, max_p = min(p0, p1, p2), max(p0, p1, p2)
        c = dot(bc, axis)
        r = be[0]*abs(axis[0]) + be[1]*abs(axis[1]) + be[2]*abs(axis[2])
        if max_p < c - r or min_p > c + r: return False
        
    # Test triangle normal
    if dot(t_n, t_n) == 0: return True
    t_n_len = math.sqrt(dot(t_n, t_n))
    t_n = (t_n[0]/t_n_len, t_n[1]/t_n_len, t_n[2]/t_n_len)
    p0 = dot(v0, t_n); p1 = dot(v1, t_n); p2 = dot(v2, t_n)
    min_p, max_p = min(p0, p1, p2), max(p0, p1, p2)
    c = dot(bc, t_n)
    r = be[0]*abs(t_n[0]) + be[1]*abs(t_n[1]) + be[2]*abs(t_n[2])
    if max_p < c - r or min_p > c + r: return False
    
    # Test cross products of triangle edges with box axes
    axes = [cross(e1, (1,0,0)), cross(e1, (0,1,0)), cross(e1, (0,0,1)),
            cross(e2, (1,0,0)), cross(e2, (0,1,0)), cross(e2, (0,0,1))]
    for axis in axes:
        if dot(axis, axis) == 0: continue
        alen = math.sqrt(dot(axis, axis))
        axis = (axis[0]/alen, axis[1]/alen, axis[2]/alen)
        p0 = dot(v0, axis); p1 = dot(v1, axis); p2 = dot(v2, axis)
        min_p, max_p = min(p0, p1, p2), max(p0, p1, p2)
        c = dot(bc, axis)
        r = be[0]*abs(axis[0]) + be[1]*abs(axis[1]) + be[2]*abs(axis[2])
        if max_p < c - r or min_p > c + r: return False
        
    return True

def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
```

**Parameters:**
- **Separability ($K$):** Integer, 6 or 26. Determines the connectivity of the output digital set [S1, S3].
- **Scale Factor:** Float, e.g., 15.0. Defines the voxel size relative to the mesh coordinate system [S1, S3].
- **Domain:** Defined by origin and dimensions. Controls the spatial extent and resolution of the output [S1, S3].

**Edge Cases and Pitfalls:**
- **Non-triangular faces:** If the input mesh has non-triangular faces, they are triangulated using a naive fan approach. If the face is not planar or convex, the digitization may be incorrect [S1, S3].
- **Precision:** Intersection tests use floating-point arithmetic (double) as an approximation of $\mathbb{R}^3$. Digitization may not be exact for meshes with integer or rational vertices [S1, S3].
- **Empty Interior:** The method does not fill the interior of closed surfaces. Only surface voxels are output [S1, S3].

## Subtopics

### [Triangle Voxelization with Diagonal and Edge Checks](7477-triangle-voxelization-with-diagonal-and-edge-checks.md)
This method determines if a voxel is intersected by a triangle by checking if the voxel's diagonals cross the triangle's plane within the triangle bounds, and handling edge cases where the triangle lies entirely within or touches the voxel faces. It is a specific implementation of [Fake Voxelization via Triangle-Cube Intersection](6951-fake-voxelization-via-triangle-cube-intersection.md) that avoids complex Constructive Solid Geometry (CSG) operations by treating each triangle independently.

## Operating characteristics
- **Time Complexity:** Not given in the sources. Optimizations can reduce iteration count by limiting the voxel search to the triangle's bounding box [S2, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Performance:** The method is generally faster than solid voxelization due to the absence of CSG operations [S2, unofficial]. Parallelization is supported via OpenMP [S1, S3].
- **Strengths:** Simple implementation, no CSG required, suitable for surface representation, parallelizable [S2, unofficial][S3].
- **Limitations:** Does not produce solid interiors, precision issues with floating-point arithmetic, incorrect results for non-planar/non-convex faces [S1, S3].
- **When to use:** When only surface voxelization is needed, and computational simplicity is prioritized over topological accuracy of the interior [S2, unofficial][S3].
- **When not to use:** When solid interior filling is required, or when high precision is needed for integer/rational meshes [S1, S3].

## Background
The method is based on the approach described by Laine [S1, S3]. It is implemented in the DGtal library as the `MeshVoxelizer` class, part of the Shapes package [S1, S3]. The method is used for digital geometry processing, specifically for digitizing triangulated structures [S1, S3].

## Sources
[S1] DGtal: Mesh Voxelization, https://dgtal-team.github.io/doc-pr/pr1697/moduleMeshVoxelization.html, fetched 2026-10-26
[S2] In Python, how do I voxelize a 3D mesh - Stack Overflow, https://stackoverflow.com/questions/11851342/in-python-how-do-i-voxelize-a-3d-mesh, fetched 2026-10-26 (unofficial)
[S3] Mesh Voxelization - DGtal, https://www.dgtal.org/doc/1.4/moduleMeshVoxelization.html, fetched 2026-10-26
