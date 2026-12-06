# Solid Voxelization based on Octree

Also called: Polygon-to-Octree Rasterization, RFVoxelOctreeBuilder, voxelization via bounding box overlap

## Overview
Solid Voxelization based on Octree converts a polygon mesh (specifically OBJ format) into a voxelized octree representation by recursively partitioning space and checking for intersections with triangles [S1, S2, unofficial]. It builds on [Mesh Voxelization](6514-mesh-voxelization.md) by using an adaptive octree structure instead of a fixed grid, allowing for efficient handling of sparse scenes and varying detail levels [S2, unofficial]. It uses axis-aligned bounding box (AABB) overlap tests during subdivision and ray casting for sign determination and empty leaf classification [S1, S2, unofficial].

## How it works
**Inputs:** A triangular mesh in OBJ format (vertices, faces) and a target voxelization dimension $D$ (default 64) [S2, unofficial].
**Outputs:** An octree structure where leaf nodes store the distance to the surface and a sign indicating solid/empty status, which can be traversed to generate a voxel mesh [S2, unofficial].

**Data Structures:**
1.  **Octree Node (`RFVoxelOctreeNode`):**
    *   `m_kWorldAabb`: World-space AABB (`RFAABB3d`) [S2, unofficial].
    *   `m_kBuildAabb`: Build-space AABB with integer min/max (`RFAABB3d` with integer coordinates) [S2, unofficial].
    *   `m_pkChildren`: Array of 8 pointers to child nodes [S2, unofficial].
    *   `m_eNodeType`: Enum (`NT_EMPTY_LEAF`, `NT_LEAF`, `NT_INTERNAL`) [S2, unofficial].
    *   `m_fDistanceToSurface`: Double precision distance to the closest triangle surface [S2, unofficial].
2.  **Octree (`RFVoxelOctree`):**
    *   `m_uiOctreeDim`: Dimension of the voxel grid (power of 2) [S2, unofficial].
    *   `m_fVoxelSize`: Size of a single voxel [S2, unofficial].
    *   `m_kOctreeOrigin`: Origin of the octree in world space [S2, unofficial].
    *   `m_pkRoot`: Pointer to the root node [S2, unofficial].
    *   `m_uiNumberOfLeafs`, `m_uiNumberOfEmptyLeafs`, `m_uiNumberOfInternalNodes`: Counters [S2, unofficial].
3.  **Voxel (`vx_voxel`):** (Used in alternative implementation [S1, unofficial])
    *   `normals`: `int8_t[3]` [S1, unofficial].
    *   `colors`: `uint8_t[4]` [S1, unofficial].
    *   Padding fields [S1, unofficial].
4.  **Node Header (`vx_node`):** (Used in alternative implementation [S1, unofficial])
    *   `child_pointers`: `uint32_t[8]` [S1, unofficial].
    *   `valid_masks`: `uint8_t` [S1, unofficial].
    *   `leaf_mask`: `uint8_t` [S1, unofficial].

**Steps:**

1.  **Load and Normalize Mesh:**
    *   Parse the OBJ file to extract vertices and faces, tracking bounding box min/max coordinates [S1, S2, unofficial].
    *   OBJ face indices are 1-based; decrement by 1 to make them 0-based for array access [S1, S2, unofficial].
    *   Compute the mesh AABB ($kMin, kMax$) [S2, unofficial].
    *   Determine the longest axis of the mesh AABB: $fMaxDim = \max(kMax - kMin)$ [S2, unofficial].
    *   Calculate the octree dimension $D$: Find the smallest power of two greater than or equal to the requested dimension. If input is 0, return 2. Otherwise, use bitwise operations: decrement, then bitwise OR with right shifts of 16, 8, 4, 2, and 1 bits, then increment [S2, unofficial].
    *   Calculate voxel size: $fVoxelSize = fMaxDim / D$ [S2, unofficial].
    *   Calculate octree world size: $fOctreeWorldSize = D \times fVoxelSize$ [S2, unofficial].
    *   Set octree origin: $kOctreeOrigin = \text{Center}(kAabb) - \text{RFVector3d}(fOctreeWorldSize / 2.0)$ [S2, unofficial].
    *   (Alternative [S1, unofficial]: Normalize model to unit cube $[0,1]^3$ using offset $-min$ and scale $1.0/\max(width, height, depth)$).

2.  **Initialize Root Node:**
    *   Create root node [S2, unofficial].
    *   Set `m_kWorldAabb` from `kOctreeOrigin` to `kOctreeOrigin + RFVector3d(fOctreeWorldSize)` [S2, unofficial].
    *   Set `m_kBuildAabb.kMin` to $(0,0,0)$ and `kMax` to $(D, D, D)$ [S2, unofficial].
    *   Initialize triangle list for the root with all mesh triangles [S2, unofficial].

3.  **Recursive Subdivision:**
    *   For each node, if it is not a leaf and has triangles:
        *   Create 8 children [S2, unofficial].
        *   For each child $c \in \{0..7\}$ (mapped to $x,y,z \in \{0,1\}$):
            *   Set `m_kBuildAabb.kMin` = parent.min + $(iAabbDim \cdot x, iAabbDim \cdot y, iAabbDim \cdot z)$ [S2, unofficial].
            *   Set `m_kBuildAabb.kMax` = `kMin` + $iAabbDim$ [S2, unofficial].
            *   Calculate world AABB for the child using `kOctreeOrigin` and `fVoxelSize` [S2, unofficial].
            *   Assign triangles: For each triangle in the parent's list, check if `TriangleAabbIntersects(kTriangleVerts, kWorldAabb)` [S2, unofficial]. If true, add the triangle index to the child's list [S2, unofficial].
            *   (Alternative [S1, unofficial]: Expand triangle bounding box by one step size to handle boundary precision. Iterate grid cells within expanded box. Check overlap using `triBoxOverlap`. Create voxel if overlapping.)

4.  **Classify Node:**
    *   If child triangle list is empty:
        *   Set type to `NT_EMPTY_LEAF` [S2, unofficial].
    *   If `iAabbDim == 1` (leaf level):
        *   Set type to `NT_LEAF` [S2, unofficial].
        *   Call `UpdateLeafNodeDistanceValue` [S2, unofficial].
    *   Otherwise:
        *   Set type to `NT_INTERNAL` [S2, unofficial].
        *   Recursively call Subdivide on children [S2, unofficial].

5.  **Update Leaf Distance and Sign:**
    *   For a leaf node, initialize $fMinDist$ to max double [S2, unofficial].
    *   For each triangle in the leaf's list:
        *   Compute normal: $kNormal = \text{Cross}(v_2 - v_0, v_1 - v_0)$ [S2, unofficial].
        *   Find closest point on triangle to leaf center: $kClosestPoint = \text{ClosestPointOnTriangle}(verts, \text{leaf\_center})$ [S2, unofficial].
        *   Compute delta: $kDelta = kClosestPoint - \text{leaf\_center}$ [S2, unofficial].
        *   Compute sign: $fSign = (\text{Dot}(kDelta, kNormal) < 0.0) ? -1.0 : 1.0$ [S2, unofficial].
        *   Compute distance: $fDist = \text{Length}(kDelta)$ [S2, unofficial].
        *   If $fDist < |fMinDist|$, set $fMinDist = fDist \times fSign$ [S2, unofficial].
    *   Store $fMinDist$ in `m_fDistanceToSurface` [S2, unofficial]. If list is empty, distance remains max [S2, unofficial].

6.  **Update Internal Empty Leaf Signs (Ray Casting):**
    *   For `NT_INTERNAL` nodes, recurse to children [S2, unofficial].
    *   For `NT_EMPTY_LEAF` nodes (nodes with no triangles but potentially inside the mesh):
        *   Cast rays from node center using precomputed sample directions (200 directions generated via Hammersley2D and UniformSphericalSampling) [S2, unofficial].
        *   Count hits ($uiCoverage$) and misses ($uiMisses$) [S2, unofficial].
        *   Stop if $uiMisses \ge \text{size}/4$ (heuristic) [S2, unofficial].
        *   If coverage ratio $fCoverage = uiCoverage / \text{size} \ge fMinCoverage$ (default 0.8–0.9), set `m_fDistanceToSurface` = -1.0 (solid) [S2, unofficial]. Else, set to 1.0 (empty) [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def next_power_of_two(n):
    if n == 0: return 2
    n -= 1
    n |= n >> 16
    n |= n >> 8
    n |= n >> 4
    n |= n >> 2
    n |= n >> 1
    return n + 1

def hammersley_2d(i, N):
    x = i / N
    y = radical_inverse_vdc(i)
    return (x, y)

def radical_inverse_vdc(uiBits):
    uiBits = ((uiBits & 0xFFFF0000) >> 16) | ((uiBits & 0x0000FFFF) << 16)
    uiBits = ((uiBits & 0xFF00FF00) >> 8) | ((uiBits & 0x00FF00FF) << 8)
    uiBits = ((uiBits & 0xF0F0F0F0) >> 4) | ((uiBits & 0x0F0F0F0F) << 4)
    uiBits = ((uiBits & 0xCCCCCCCC) >> 2) | ((uiBits & 0x33333333) << 2)
    uiBits = ((uiBits & 0xAAAAAAAA) >> 1) | ((uiBits & 0x55555555) << 1)
    return uiBits * 2.3283064365386963e-10

def uniform_spherical_sampling(u, v):
    phi = v * 2.0 * math.pi
    cos_theta = 1.0 - u
    sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)
    return (math.cos(phi) * sin_theta, math.sin(phi) * sin_theta, cos_theta)

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def length(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def closest_point_on_triangle(v0, v1, v2, p):
    # Standard geometric primitive [G]
    pass

def triangle_aabb_intersects(tri_verts, aabb_min, aabb_max):
    # Standard geometric primitive [G]
    pass

def ray_intersects_mesh(origin, direction, triangles):
    # Standard geometric primitive [G]
    pass

class Node:
    def __init__(self):
        self.world_aabb_min = None
        self.world_aabb_max = None
        self.build_aabb_min = None
        self.build_aabb_max = None
        self.children = [None] * 8
        self.triangles = []
        self.node_type = None
        self.distance_to_surface = float('inf')

def solid_voxelization(mesh_vertices, mesh_faces, dim):
    # 1. Load and Normalize
    kAabb_min = (min(v[0] for v in mesh_vertices), min(v[1] for v in mesh_vertices), min(v[2] for v in mesh_vertices))
    kAabb_max = (max(v[0] for v in mesh_vertices), max(v[1] for v in mesh_vertices), max(v[2] for v in mesh_vertices))
    fMaxDim = max(kAabb_max[i] - kAabb_min[i] for i in range(3))
    D = next_power_of_two(dim)
    fVoxelSize = fMaxDim / D
    fOctreeWorldSize = D * fVoxelSize
    kOctreeOrigin = tuple(kAabb_min[i] + (kAabb_max[i] - kAabb_min[i]) / 2.0 - fOctreeWorldSize / 2.0 for i in range(3))

    # 2. Initialize Root
    root = Node()
    root.world_aabb_min = kOctreeOrigin
    root.world_aabb_max = tuple(kOctreeOrigin[i] + fOctreeWorldSize for i in range(3))
    root.build_aabb_min = (0, 0, 0)
    root.build_aabb_max = (D, D, D)
    root.triangles = mesh_faces

    # 3. Subdivide
    subdivide(root, D, kOctreeOrigin, fVoxelSize)

    return root

def subdivide(node, iAabbDim, kOctreeOrigin, fVoxelSize):
    if not node.triangles:
        node.node_type = 'NT_EMPTY_LEAF'
        return

    if iAabbDim == 1:
        node.node_type = 'NT_LEAF'
        update_leaf_distance(node)
        return

    node.node_type = 'NT_INTERNAL'
    half_dim = iAabbDim // 2

    for x in [0, 1]:
        for y in [0, 1]:
            for z in [0, 1]:
                child = Node()
                child.build_aabb_min = tuple(node.build_aabb_min[i] + half_dim * (x if i == 0 else y if i == 1 else z) for i in range(3))
                child.build_aabb_max = tuple(child.build_aabb_min[i] + half_dim for i in range(3))
                child.world_aabb_min = tuple(kOctreeOrigin[i] + child.build_aabb_min[i] * fVoxelSize for i in range(3))
                child.world_aabb_max = tuple(kOctreeOrigin[i] + child.build_aabb_max[i] * fVoxelSize for i in range(3))

                for tri in node.triangles:
                    if triangle_aabb_intersects(tri, child.world_aabb_min, child.world_aabb_max):
                        child.triangles.append(tri)

                node.children[x * 4 + y * 2 + z] = child
                subdivide(child, half_dim, kOctreeOrigin, fVoxelSize)

def update_leaf_distance(node):
    fMinDist = float('inf')
    leaf_center = tuple((node.world_aabb_min[i] + node.world_aabb_max[i]) / 2.0 for i in range(3))

    for tri in node.triangles:
        v0, v1, v2 = tri
        normal = cross(v2 - v0, v1 - v0)
        closest = closest_point_on_triangle(v0, v1, v2, leaf_center)
        delta = tuple(closest[i] - leaf_center[i] for i in range(3))
        sign = -1.0 if dot(delta, normal) < 0.0 else 1.0
        dist = length(delta)
        if dist < abs(fMinDist):
            fMinDist = dist * sign

    node.distance_to_surface = fMinDist

def update_internal_empty_leaf_signs(node, mesh_triangles):
    if node.node_type == 'NT_INTERNAL':
        for child in node.children:
            if child:
                update_internal_empty_leaf_signs(child, mesh_triangles)
    elif node.node_type == 'NT_EMPTY_LEAF':
        coverage = 0
        misses = 0
        size = 200
        ray_origin = tuple((node.world_aabb_min[i] + node.world_aabb_max[i]) / 2.0 for i in range(3))

        for i in range(size):
            u, v = hammersley_2d(i, size)
            direction = uniform_spherical_sampling(u, v)
            if ray_intersects_mesh(ray_origin, direction, mesh_triangles):
                coverage += 1
            else:
                misses += 1

            if misses >= size // 4:
                break

        if coverage / size >= 0.8:
            node.distance_to_surface = -1.0
        else:
            node.distance_to_surface = 1.0
```

## Subtopics

### [Octree-based 3D Voxelization with SAT Pruning](2588-octree-based-3d-voxelization-with-sat-pruning.md)
Uses Separating Axis Theorem for pruning instead of simple AABB overlap. Choose for robustness against floating-point errors in intersection tests.

### [Robust Inside and Outside Solid Voxelization](3376-robust-inside-and-outside-solid-voxelization.md)
Uses cube map rendering and visibility propagation for inside/outside status. Choose for non-watertight meshes where ray casting fails.

### [Solid Voxelization via Ray Casting](6829-solid-voxelization-via-ray-casting.md)
Explicitly computes solid intervals per pixel via ray-mesh intersection. Choose when precise interval calculation per pixel is required over hierarchical pruning.

### [Hierarchical Inside/Outside Propagation](9772-hierarchical-inside-outside-propagation.md)
Propagates bit flips in +x direction. Choose for resolving inconsistencies in adjacent nodes after initial voxelization.

### [Solid Voxelization based on Quadtree](13750-solid-voxelization-based-on-quadtree.md)
Uses 2D quadtree on projected planes. Choose for huge models or high resolutions where 3D octree memory is prohibitive.

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Performance:** On Apple M1 Pro, building an octree for Armadillo.obj (64 dim) took ~484ms before optimization, reduced to ~77ms for output after optimization [S2, unofficial].
**Strengths:** Adaptive resolution, handles sparse scenes well, robust AABB overlap tests [S2, unofficial].
**Limitations:** Only supports OBJ files with vertices ordered in triangles [S2, unofficial]. Ray casting for empty leaves can be inaccurate if misses exceed 25% of samples early [S2, unofficial].
**Overhead:** Octree structure adds overhead for node pointers [S2, unofficial]. Adaptive resolution reduces memory for sparse scenes compared to uniform grids [S2, unofficial].

## Background
Originated from Peter Trier Mikkelsen's work, presented in a tutorial and video [S2, unofficial]. The method is implemented in the `itsyouyi/Voxelizer` repository [S2, unofficial] and `rools/voxl` [S1, unofficial]. It is used for converting 3D mesh models into voxel representations for further processing in volume rendering [S2, unofficial].

## Sources
[S1] rools/voxl, https://github.com/rools/voxl, fetched 2026-10-26 (unofficial)
[S2] itsyouyi/Voxelizer, https://github.com/itsyouyi/Voxelizer, fetched 2026-10-27 (unofficial)
