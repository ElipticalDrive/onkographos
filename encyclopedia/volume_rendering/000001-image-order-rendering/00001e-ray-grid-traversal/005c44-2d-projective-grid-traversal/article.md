# 2D Projective Grid Traversal

Also called: 2D grid walk over depth heightfield, DepthMesh.raycast() optimization

## Overview
2D Projective Grid Traversal is a raycasting optimization for depth meshes that replaces brute-force triangle intersection checks with a traversal of a 2D projective grid [S1, unofficial]. It exploits the property that vertices of a DepthMesh lie along perspective unprojection rays from the camera origin, causing 3D triangles in a grid cell to project strictly inside that 2D cell under central projection [S1, unofficial]. Unlike standard 3D grid traversal methods which step through volumetric cells, this method projects the ray segment into 2D grid coordinates and visits only the cells crossed by the projected line segment, reducing the number of intersection checks from thousands to approximately 20–40 [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A local-space ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$; a DepthMesh geometry with precomputed rectilinear grid metadata (segments, min/max depth, rectilinear flag); the truncated depth frustum planes ($z_{min}, z_{max}, r_{x,min}, r_{x,max}, r_{y,min}, r_{y,max}$) [S1, unofficial].
*   **Output:** A list of intersection points, distances, face indices, and normals for triangles intersected by the ray [S1, unofficial].

**Data Structures:**
*   **Grid Metadata:** Per-geometry metadata tracked by `DepthGeometryUpdater` includes `segments` (grid dimensions, e.g., $39 \times 39$), `isRectilinear` (boolean), `minVertexDepth`, `maxVertexDepth`, and `hasDepthData` [S1, unofficial].
*   **Vertex Buffer:** Flat `Float32Array` containing vertex positions, accessed directly to avoid overhead [S1, unofficial].

**Algorithm Steps:**
1.  **Frustum Clipping:** Clip the local-space ray against the 6 planes of the truncated depth frustum ($z_{min}, z_{max}, r_{x,min}, r_{x,max}, r_{y,min}, r_{y,max}$) to determine the entry and exit points of the ray segment within the valid depth volume [S1, unofficial]. Let the clipped segment be defined by endpoints $\mathbf{p}_{entry}$ and $\mathbf{p}_{exit}$ [S1, unofficial].
2.  **2D Projection:** Project the clipped ray's entry and exit endpoints from 3D local space into 2D grid coordinates $(c, r)$ using the central projection formula [S1, unofficial]:
    $$
    c = \frac{x}{-z}, \quad r = \frac{y}{-z}
    $$
    where $(x, y, z)$ are the coordinates of the endpoint and $-z > 0$ [S1, unofficial]. This results in a 2D line segment in grid space [S1, unofficial].
3.  **2D Grid Traversal:** Traverse only the 2D grid cells crossed by the projected 2D line segment [S1, unofficial]. The grid is typically uniform (e.g., $39 \times 39$ cells) [S1, unofficial]. The traversal visits approximately 20–40 cells instead of all 1,521 cells in the full grid [S1, unofficial].
4.  **Intersection Testing:** For each visited 2D grid cell, identify the 3D triangles contained within that cell [S1, unofficial]. Read vertex positions directly from the flat `Float32Array` buffer into reusable scratch instances to avoid the overhead of repeated accessor calls [S1, unofficial]. Perform standard triangle-ray intersection tests for these triangles [S1, unofficial]. This significantly reduces the number of intersection checks [S1, unofficial].
5.  **Fallback:** If depth data has not yet been populated (`hasDepthData` is false) or if the projection is non-rectilinear (`isRectilinear` is false), fallback to standard `Mesh.prototype.raycast()` which tests all triangles [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return Vec3(self.x * s, self.y * s, self.z * s)
    def dot(self, other): return self.x * other.x + self.y * other.y + self.z * other.z
    def cross(self, other): return Vec3(self.y * other.z - self.z * other.y, self.z * other.x - self.x * other.z, self.x * other.y - self.y * other.x)

def projective_grid_traversal(ray_origin, ray_direction, grid_metadata, frustum_planes):
    """
    ray_origin: Vec3
    ray_direction: Vec3
    grid_metadata: dict with keys: segments (Nx, Ny), isRectilinear, minVertexDepth, maxVertexDepth, hasDepthData, vertex_buffer (list of floats)
    frustum_planes: list of 6 dicts, each with 'normal' (Vec3) and 'point' (Vec3)
    """
    # Fallback condition
    if not grid_metadata.get("hasDepthData") or not grid_metadata.get("isRectilinear"):
        # Fallback to brute-force triangle test as specified by source [S1, unofficial]
        return []

    # 1. Clip ray against frustum planes
    clipped_segment = clip_ray_to_frustum(ray_origin, ray_direction, frustum_planes)
    if clipped_segment is None:
        return []
    p_entry, p_exit = clipped_segment

    # 2. Project endpoints to 2D grid coordinates
    c_entry = p_entry.x / -p_entry.z
    r_entry = p_entry.y / -p_entry.z
    c_exit = p_exit.x / -p_exit.z
    r_exit = p_exit.y / -p_exit.z

    # 3. Traverse 2D grid cells crossed by the line segment
    visited_cells = traverse_2d_grid(c_entry, r_entry, c_exit, r_exit, grid_metadata["segments"])

    intersections = []
    vertex_buffer = grid_metadata["vertex_buffer"]

    # 4. For each visited cell, test contained triangles
    for cell in visited_cells:
        triangles_in_cell = get_triangles_in_cell(cell, grid_metadata)
        for tri in triangles_in_cell:
            v0 = read_vertex(vertex_buffer, tri[0])
            v1 = read_vertex(vertex_buffer, tri[1])
            v2 = read_vertex(vertex_buffer, tri[2])
            
            hit = ray_triangle_intersection(ray_origin, ray_direction, v0, v1, v2)
            if hit:
                intersections.append(hit)

    return intersections

def clip_ray_to_frustum(origin, direction, planes):
    """Clips a ray against 6 planes using parametric Liang-Barsky logic."""
    t_min, t_max = 0.0, 1.0
    for plane in planes:
        n = plane["normal"]
        p = plane["point"]
        denom = direction.dot(n)
        if abs(denom) < 1e-8:
            if (p - origin).dot(n) < 0:
                return None
        else:
            t = (p - origin).dot(n) / denom
            if denom < 0:
                t_min = max(t_min, t)
            else:
                t_max = min(t_max, t)
    if t_min > t_max:
        return None
    p_entry = origin + direction * t_min
    p_exit = origin + direction * t_max
    return (p_entry, p_exit)

def traverse_2d_grid(c1, r1, c2, r2, grid_size):
    """Traverses 2D grid cells crossed by a line segment using parametric DDA."""
    cells = []
    Nx, Ny = grid_size
    curr_c, curr_r = int(c1), int(r1)
    step_c = 1 if c2 > c1 else -1
    step_r = 1 if r2 > r1 else -1
    
    next_c = c1 if step_c < 0 else curr_c + 1.0
    next_r = r1 if step_r < 0 else curr_r + 1.0
    
    t_max_c = (next_c - c1) / (c2 - c1) if c2 != c1 else float('inf')
    t_max_r = (next_r - r1) / (r2 - r1) if r2 != r1 else float('inf')
    t_delta_c = abs(1.0 / (c2 - c1)) if c2 != c1 else float('inf')
    t_delta_r = abs(1.0 / (r2 - r1)) if r2 != r1 else float('inf')
    
    cells.append((curr_c, curr_r))
    
    while t_max_c < 1.0 or t_max_r < 1.0:
        if t_max_c < t_max_r:
            curr_c += step_c
            t_max_c += t_delta_c
        else:
            curr_r += step_r
            t_max_r += t_delta_r
        if 0 <= curr_c < Nx and 0 <= curr_r < Ny:
            cells.append((curr_c, curr_r))
        else:
            break
    return cells

def get_triangles_in_cell(cell, grid_metadata):
    """Returns triangles whose 2D projected bounding box overlaps the cell."""
    # Standard implementation: filter pre-indexed triangles by 2D bounding box overlap
    # Returns list of (v0_idx, v1_idx, v2_idx)
    return [] # Placeholder for precomputed spatial index lookup [G]

def read_vertex(buffer, index):
    """Reads a vertex from a flat Float32Array."""
    offset = index * 3
    return Vec3(buffer[offset], buffer[offset + 1], buffer[offset + 2])

def ray_triangle_intersection(origin, direction, v0, v1, v2):
    """Möller–Trumbore ray-triangle intersection."""
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = direction.cross(edge2)
    a = edge1.dot(h)
    if -1e-8 < a < 1e-8:
        return None
    f = 1.0 / a
    s = origin - v0
    u = f * s.dot(h)
    if u < 0.0 or u > 1.0:
        return None
    q = s.cross(edge1)
    v = f * direction.dot(q)
    if v < 0.0 or u + v > 1.0:
        return None
    t = f * edge2.dot(q)
    if t > 1e-8:
        return origin + direction * t
    return None
```

## Operating characteristics
*   **Time Complexity:** The traversal visits approximately 20–40 grid cells per ray, compared to testing all triangles in the mesh (e.g., 3,042 triangles for a downsampled mesh) [S1, unofficial]. This significantly reduces the number of intersection checks [S1, unofficial].
*   **Measured Performance:** On Android XR Chrome Trace, `DepthMesh.raycast()` time decreased from 1.177 ms/frame to 0.072 ms/frame, a 93.9% reduction (16.3x faster) [S1, unofficial]. `collectIntersections` (Scene Raycast) time decreased from 1.292 ms/frame to 0.187 ms/frame, an 85.5% reduction (6.9x faster) [S1, unofficial].
*   **Strengths:** Drastic reduction in intersection tests for depth meshes with rectilinear projections. Efficient use of GPU/CPU by minimizing memory access overhead through direct buffer reading [S1, unofficial].
*   **Limitations:** Only applicable to DepthMesh geometries with rectilinear projections and populated depth data. Requires fallback to brute-force raycasting if these conditions are not met [S1, unofficial].

## Background
This method was introduced in the context of optimizing raycasting for DepthMesh in the `xrblocks` project [S1, unofficial]. It was implemented in `src/depth/DepthMeshRaycast.ts` and merged into the main branch in October 2026 [S1, unofficial]. The optimization addresses the performance bottleneck of testing thousands of triangles per frame for controller rays in XR applications [S1, unofficial].

## Sources
[S1] perf(depth): use 2D projective grid traversal in DepthMesh.raycast(), https://github.com/google/xrblocks/pull/715, fetched 2026-10-25 (unofficial)
