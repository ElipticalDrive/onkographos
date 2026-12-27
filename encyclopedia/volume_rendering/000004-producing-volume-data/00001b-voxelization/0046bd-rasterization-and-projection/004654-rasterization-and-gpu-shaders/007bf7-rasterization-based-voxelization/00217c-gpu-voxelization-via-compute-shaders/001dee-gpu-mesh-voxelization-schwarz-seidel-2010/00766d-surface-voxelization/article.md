# Surface Voxelization

Also called: 2D inputs, 1D targets, GPU surface-voxelization, Triangle Mesh Voxelization, Voxelization for Spherical Parameterization, voxelizeSurface

## Overview
Surface Voxelization determines which voxels in a 3D grid are intersected by a triangle mesh surface [S2, S4, unofficial]. It operates on individual triangles and supports non-watertight meshes [S2, unofficial]. It sets itself apart from naive pipeline-based voxelization by explicitly testing geometric intersections with defined "intersection targets" (topological voxelization) or using efficient parallel bounding-box/BFS strategies, ensuring topological correctness (connectivity) or performance depending on the variant [S3][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh (list of triangles), voxel grid parameters (size, voxel size $vSize = [s_x, s_y, s_z]$), and connectivity level ($k \in \{6, 26\}$) [S3].
*   **Output:** A list of occupied voxel coordinates (3D points) or a bit-packed voxel table marking intersected cells [S2, unofficial][S3].

**Data Structures:**
*   **Voxel Grid:** A 3D array or bit-packed structure. In GPU implementations, this is often a `vTable1` (unsigned int pointer for occupancy) with associated `gridSize` and `gridVoxelSize` [S1, unofficial].
*   **Intersection Target:** A geometric primitive (lines or faces) defined within a voxel cell, dual to the surface input, used to test for intersection [S3].
    *   **6-Connected Target:** The 12 edges of the voxel cube [S3].
    *   **26-Connected Target:** A 3D crosshair centered at the voxel cube, consisting of three line segments passing through the face centers along the X, Y, and Z axes [S3].

**Algorithm Steps:**
1.  **Decomposition:** Decompose the surface input into individual triangles [S3].
2.  **Bounding Box Calculation:** For each triangle, compute its minimal axis-aligned bounding box (AABB) in world space [S2, unofficial][S3].
3.  **Voxel Range Mapping:** Convert the AABB bounds to voxel indices. Let $lb$ and $ub$ be the minimum and maximum voxel indices, and $[lx, ux] \times [ly, uy] \times [lz, uz]$ be the inclusive range [S2, unofficial][S3].
4.  **Candidate Selection:**
    *   *Method 1 (Bounding Box Check):* Iterate through every voxel $(x, y, z)$ within the triangle's minimal bounding box [S2, unofficial].
    *   *Method 2 (BFS Search):* Start at any voxel known to be collided with the triangle and perform a Breadth-First Search (BFS) to check neighboring voxels [S2, unofficial].
    *   *Hybrid:* Use Method 1 if the estimated dimension $esti = \min(ux-lx, uy-ly, uz-lz)$ is below a threshold $kThresholdBfsSurface$; otherwise use Method 2 [S2, unofficial].
5.  **Intersection Testing:** For each candidate voxel with center $P$:
    *   Construct the Intersection Target $T$ based on the desired connectivity $k$ and voxel size $vSize$ [S3].
    *   Test if the triangle intersects $T$. This is typically done by checking if any line segment of $T$ intersects the triangle [S3].
    *   If an intersection exists, mark the voxel as occupied [S3].
6.  **Optimization (BFS Expansion):** If using BFS, maintain a queue and a visited set. For a voxel $V$ popped from the queue:
    *   If $V$ is not marked OR $V$ collides with the triangle, add its 6-connected neighbors to the queue if they are within bounds and not visited [S2, unofficial].
    *   Mark $V$ as occupied only if it was not already marked [S2, unofficial].

**Pseudocode (Topological Variant):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from collections import deque

class VoxelGrid:
    def __init__(self, size):
        self.size = size
        self.data = [0] * (size[0] * size[1] * size[2])
    def get(self, idx):
        return (self.data[idx // 32] >> (idx % 32)) & 1
    def set(self, idx):
        self.data[idx // 32] |= (1 << (idx % 32))
    def index(self, x, y, z):
        return x + y * self.size[0] + z * self.size[0] * self.size[1]

def world_to_voxel(coord, vSize):
    return (math.floor(coord[0] / vSize[0]), math.floor(coord[1] / vSize[1]), math.floor(coord[2] / vSize[2]))

def voxel_to_world(idx, vSize):
    return (idx[0] * vSize[0] + vSize[0] / 2, idx[1] * vSize[1] + vSize[1] / 2, idx[2] * vSize[2] + vSize[2] / 2)

def get_6_neighbors(v):
    return [(v[0]+1, v[1], v[2]), (v[0]-1, v[1], v[2]),
            (v[0], v[1]+1, v[2]), (v[0], v[1]-1, v[2]),
            (v[0], v[1], v[2]+1), (v[0], v[1], v[2]-1)]

def is_in_bounds(v, lb, ub):
    return lb[0] <= v[0] <= ub[0] and lb[1] <= v[1] <= ub[1] and lb[2] <= v[2] <= ub[2]

def create_6_target(center, vSize):
    edges = []
    half = [vSize[0]/2, vSize[1]/2, vSize[2]/2]
    for axis in range(3):
        for sign1 in [-1, 1]:
            for sign2 in [-1, 1]:
                p1 = list(center)
                p2 = list(center)
                for d in range(3):
                    if d == axis:
                        p1[d] -= half[d]
                        p2[d] += half[d]
                    else:
                        p1[d] += sign1 * half[d]
                        p2[d] += sign1 * half[d]
                edges.append((p1, p2))
    return edges

def create_26_target(center, vSize):
    axes = []
    half = [vSize[0]/2, vSize[1]/2, vSize[2]/2]
    for axis in range(3):
        p1 = list(center)
        p2 = list(center)
        p1[axis] -= half[axis]
        p2[axis] += half[axis]
        axes.append((p1, p2))
    return axes

def triangle_intersects_line(tri, line):
    # [G] Standard line-triangle intersection test (e.g., Möller–Trumbore or Barycentric)
    # Returns True if the line segment intersects the triangle
    return False 

def voxelize_surface(triangles, voxel_size, connectivity, grid_size, kThresholdBfsSurface):
    grid = VoxelGrid(grid_size)
    voxels = []

    for tri in triangles:
        aabb_min, aabb_max = tri.compute_aabb()
        lb = world_to_voxel(aabb_min, voxel_size)
        ub = world_to_voxel(aabb_max, voxel_size)
        lx, ly, lz = lb
        ux, uy, uz = ub

        esti = min(ux - lx, min(uy - ly, uz - lz))

        if esti < kThresholdBfsSurface:
            for x in range(lx, ux + 1):
                for y in range(ly, uy + 1):
                    for z in range(lz, uz + 1):
                        v = (x, y, z)
                        if is_in_bounds(v, lb, ub):
                            center = voxel_to_world(v, voxel_size)
                            target = create_6_target(center, voxel_size) if connectivity == 6 else create_26_target(center, voxel_size)
                            collides = False
                            for seg in target:
                                if triangle_intersects_line(tri, seg):
                                    collides = True
                                    break
                            if collides:
                                idx = grid.index(x, y, z)
                                if not grid.get(idx):
                                    grid.set(idx)
                                    voxels.append(center)
        else:
            centroid = ((aabb_min[0]+aabb_max[0])/2, (aabb_min[1]+aabb_max[1])/2, (aabb_min[2]+aabb_max[2])/2)
            start_v = world_to_voxel(centroid, voxel_size)
            if not is_in_bounds(start_v, lb, ub): continue
            queue = deque([start_v])
            visited = {start_v}
            while queue:
                curr = queue.popleft()
                idx = grid.index(*curr)
                center = voxel_to_world(curr, voxel_size)
                target = create_6_target(center, voxel_size) if connectivity == 6 else create_26_target(center, voxel_size)
                collides = False
                for seg in target:
                    if triangle_intersects_line(tri, seg):
                        collides = True
                        break
                if not grid.get(idx) or collides:
                    if not grid.get(idx):
                        grid.set(idx)
                        voxels.append(center)
                    for nb in get_6_neighbors(curr):
                        if is_in_bounds(nb, lb, ub) and nb not in visited:
                            visited.add(nb)
                            queue.append(nb)
    return voxels
```

**Parameters:**
*   $kThresholdBfsSurface$: Integer threshold for switching between brute-force and BFS. Not given in the sources.
*   $vSize$: Voxel dimensions $[s_x, s_y, s_z]$.
*   $connectivity$: 6 or 26.

**Edge Cases and Pitfalls:**
*   **Non-Watertight Meshes:** The method does not require the input mesh to be watertight [S2, unofficial].
*   **Performance:** Naive per-triangle bounding box iteration is inefficient for complex meshes or when the ratio of triangle volume to bounding box volume is small [S2, S4, unofficial].
*   **BFS Logic:** The BFS expansion condition `if (GETBIT(tmp, top_voxel_index) || Collide(...))` allows expansion from already marked voxels, which may mark non-surface voxels if they were pre-marked or if the collision check is loose [S2, unofficial].
*   **Grid Initialization:** If `gridSize` or `gridVoxelSize` is 0, the grid constructor fails to initialize `vTable`, preventing invalid memory access [S1, unofficial].

## Subtopics

### [Point-Tessellated Voxelization](2290-point-tessellated-voxelization.md)
Uses hardware tessellation to subdivide triangles into points, rasterizing them to achieve gap-free voxelization. Chosen for real-time performance where strict topological accuracy is not required.

### [Topological Voxelization with Intersection Targets](2479-topological-voxelization-with-intersection-targets.md)
Determines voxel inclusion by testing geometric intersections with specific dual shapes (intersection targets). Chosen when strict topological properties (6/26 connectivity) and "minimally thin" voxelization are required.

## Operating characteristics
*   **Time Complexity:** $O(m \cdot c)$, where $m$ is the number of triangles and $c$ is the number of voxels in the bounding box (Method 1) or the constant overhead of BFS (Method 2) [S2, unofficial].
*   **Strengths:** Supports non-watertight meshes; topological variants guarantee connectivity; GPU acceleration is feasible via parallel thread pools [S2, S4, unofficial].
*   **Limitations:** Bounding box iteration is inefficient for large triangles relative to voxel size; BFS has high constant overhead; naive implementations may be slow for complex meshes [S2, S4, unofficial].
*   **When to Use:** When converting meshes for distance field computation or when a topological voxelization approach is required [S3][S4, unofficial].
*   **When Not to Use:** When strict watertightness is required without post-processing, or when performance is critical for very large meshes with simple geometry (consider rasterization-based methods) [S2, S4, unofficial].

## Background
Surface Voxelization is a preprocessing step for computing a volumetric distance function to guide mesh deformation [S4, unofficial]. The topological approach using intersection targets is based on the work of Laine [S3], who mathematically proved that intersecting dual targets ensures desired connectivity levels.

## Sources
[S1] ivandrodri/gpu-voxelizer, https://github.com/ivandrodri/gpu-voxelizer, fetched 2026-10-26 (unofficial)
[S2] topskychen/voxelizer, https://github.com/topskychen/voxelizer, fetched 2026-10-27 (unofficial)
[S3] Voxelization algorithms for geospatial applications, https://www.sciencedirect.com/science/article/pii/S2215016116000029, fetched 2026-10-29
[S4] How to project a 0 genus mesh model on a sphere?, https://scicomp.stackexchange.com/questions/21048, fetched 2026-10-30 (unofficial)
