# Mesh to Voxel Generation via AABB-Triangle Intersection

Also called: AABB-Triangle Voxelization, Triangle Voxelization via AABB-Triangle SAT, Voxelization via Triangle-Cube Intersection, Triangle-Cube Intersection Voxelization, Triangle-to-Voxel Conversion, Triangle Mesh Voxelization, Bounding Box Voxelization

## Overview
This method converts a triangle mesh into a discrete 3D voxel grid by iterating over the axis-aligned bounding box (AABB) of each triangle and testing every candidate voxel cube for intersection with the triangle using the Separating Axis Theorem (SAT) [S1, S3, S5, unofficial]. It solves the problem of generating a solid or surface volumetric representation from polygonal geometry, which is required for deep physical simulations like heat diffusion, fracture, and soft physics where hollow meshes are insufficient [S1, unofficial]. It sets itself apart from [Template-based Voxelization](7964-template-based-voxelization.md) by relying on explicit geometric intersection tests rather than precomputed templates, and from [Tessellation-based Voxelization](5430-tessellation-based-voxelization.md) by operating directly on the input tessellation without hardware subdivision [S1, S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh defined by a list of vertices $V$ and indices $I$, a world-space transformation matrix $M$, and a voxel size $s$ (physical length of one voxel edge) [S3, S5, unofficial].
*   **Output:** A voxel grid (occupancy array or sparse set) where each voxel is marked as occupied if it intersects the mesh surface [S2, S3, unofficial]. For solid voxelization, an interior fill step is added [S1, S4, unofficial].

**Data Structures:**
*   **Triangle:** A struct containing three 3D vertices $v_0, v_1, v_2$ [S5, unofficial].
*   **Voxel Grid:** A 3D array `int[y, z, x]` or a sparse hash set of integer coordinates $(x,y,z)$ [S2, S3, S5, unofficial]. Values are typically $0$ (empty), $1$ (surface intersection), or $2$ (filled interior) [S5, unofficial].
*   **Bounding Box:** Defined by minimum and maximum world-space coordinates [S5, unofficial].

**Algorithm Steps:**

1.  **Grid Initialization:**
    *   Transform all mesh vertices to world space using $M$ [S3, S5, unofficial].
    *   Compute the world-space bounding box of the mesh by finding the component-wise minimum ($min$) and maximum ($max$) of all transformed vertices [S3, S5, unofficial].
    *   Round $min$ down to the nearest multiple of $s$ and $max$ up to the nearest multiple of $s$ [S5, unofficial].
    *   If any dimension of $max$ equals $min$, add $s$ to $max$ to ensure non-zero grid dimensions [S5, unofficial].
    *   Calculate the grid origin (left-top-corner) $O = \lfloor min / s \rfloor \cdot s - s$ (subtracting one voxel size to ensure boundary triangles are captured) [S3, unofficial].
    *   Determine grid dimensions $N_x, N_y, N_z$ based on the bounding box size and $s$ [S1, S5, unofficial].

2.  **Surface Shell Generation (Intersection Test):**
    *   For each triangle $T$ in the mesh:
        *   Compute the triangle's local bounding box in world space [S3, unofficial].
        *   Determine the range of voxel indices $[x_{min}, x_{max}] \times [y_{min}, y_{max}] \times [z_{min}, z_{max}]$ that overlap with this bounding box [S2, S3, unofficial].
        *   Clamp indices to $[0, N-1]$ to prevent out-of-bounds writes [S2, unofficial].
        *   For each voxel index $(x, y, z)$ in the range:
            *   Compute the voxel's world-space center $c = (x \cdot s + s/2, y \cdot s + s/2, z \cdot s + s/2) + O$ [S5, unofficial].
            *   Perform an AABB-Triangle intersection test using SAT [S3, S5, unofficial].
            *   If they intersect, mark the voxel as occupied (e.g., `_voxels[y, z, x] = 1`) [S5, unofficial].

3.  **Interior Fill (Optional for Solid Voxelization):**
    *   If a solid model is required, perform a 3D scanline fill on the surface shell [S1, S4, unofficial].
    *   Iterate through the grid slice by slice (Z), row by row (Y), and voxel by voxel (X) [S1, S4, unofficial].
    *   Maintain a 'pen' state (Up/Down), initialized to Up [S1, S4, unofficial].
    *   For each voxel, if it is part of the surface shell:
        *   Cast a horizontal ray from left to right through the voxel center [S1, S4, unofficial].
        *   Identify the last triangle $T_{last}$ intersected by the ray [S4, unofficial].
        *   Let $n_x$ be the x-component of $T_{last}$'s normal. If $n_x < 0$ (facing left/outward relative to scan), set Pen = Down. If $n_x > 0$ (facing right/inward), set Pen = Up [S1, S4, unofficial].
    *   If Pen is Down, mark the current voxel as filled (solid) [S1, S4, unofficial].

**AABB-Triangle Intersection (SAT):**
The intersection test determines if a triangle and an AABB overlap [S3, S5, unofficial].
1.  Translate triangle vertices $v_i$ relative to the AABB center $c$: $v_i \leftarrow v_i - c$ [S3, unofficial].
2.  Compute triangle edge vectors: $f_0 = v_1 - v_0$, $f_1 = v_2 - v_1$, $f_2 = v_0 - v_2$ [S3, unofficial].
3.  Define AABB axes $u_0=(1,0,0), u_1=(0,1,0), u_2=(0,0,1)$ [S3, unofficial].
4.  Test separation on 13 axes:
    *   **AABB Face Normals ($u_0, u_1, u_2$):**
        *   Project triangle vertices onto axis $u_k$: $p_i = v_i \cdot u_k$ [S3, unofficial].
        *   Compute projection radius $r = e_k$, where $e$ is the AABB half-extent vector [S3, unofficial].
        *   Separation if $\max(\min(p_0,p_1,p_2), -\max(p_0,p_1,p_2)) > r$ [S3, unofficial].
    *   **Triangle Face Normal ($n_{tri} = f_0 \times f_1$):**
        *   Project vertices onto $n_{tri}$: $p_i = v_i \cdot n_{tri}$ [S3, unofficial].
        *   Compute radius $r = |n_{tri} \cdot u_0|e_x + |n_{tri} \cdot u_1|e_y + |n_{tri} \cdot u_2|e_z$ [S3, unofficial].
        *   Separation if $\max(\min(p_0,p_1,p_2), -\max(p_0,p_1,p_2)) > r$ [S3, unofficial].
    *   **Edge Cross Products ($u_i \times f_j$):**
        *   Compute 9 axes $a_{ij} = u_i \times f_j$ for $i,j \in \{0,1,2\}$ [S3, unofficial].
        *   Project vertices onto $a_{ij}$: $p_k = v_k \cdot a_{ij}$ [S3, unofficial].
        *   Compute radius $r = |a_{ij} \cdot u_0|e_x + |a_{ij} \cdot u_1|e_y + |a_{ij} \cdot u_2|e_z$ [S3, unofficial].
        *   Separation if $\max(\min(p_0,p_1,p_2), -\max(p_0,p_1,p_2)) > r$ [S3, unofficial].
5.  If no axis separates the triangle and the box, they intersect [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxelize_mesh(vertices, indices, transform_matrix, voxel_size):
    # 1. Transform and Bounds
    world_vertices = [transform_matrix * v for v in vertices]
    min_coord = min(world_vertices, key=lambda v: v.x).min() # Component-wise min
    max_coord = max(world_vertices, key=lambda v: v.x).max() # Component-wise max
    
    # Round bounds to voxel grid
    min_coord = floor(min_coord / voxel_size) * voxel_size
    max_coord = ceil(max_coord / voxel_size) * voxel_size
    
    # Ensure non-zero size
    if max_coord.x == min_coord.x: max_coord.x += voxel_size
    if max_coord.y == min_coord.y: max_coord.y += voxel_size
    if max_coord.z == min_coord.z: max_coord.z += voxel_size
    
    # Grid origin (left-top-corner)
    origin = min_coord - voxel_size
    
    # Grid dimensions
    dims = (
        int(ceil((max_coord.x - min_coord.x) / voxel_size)),
        int(ceil((max_coord.y - min_coord.y) / voxel_size)),
        int(ceil((max_coord.z - min_coord.z) / voxel_size))
    )
    
    # Initialize grid (0: empty, 1: surface, 2: solid)
    grid = [[[0 for _ in range(dims[0])] for _ in range(dims[1])] for _ in range(dims[2])]
    
    # 2. Surface Shell Generation
    triangles = []
    for i in range(0, len(indices), 3):
        v0 = world_vertices[indices[i]]
        v1 = world_vertices[indices[i+1]]
        v2 = world_vertices[indices[i+2]]
        triangles.append((v0, v1, v2))
        
    for t_idx, (v0, v1, v2) in enumerate(triangles):
        # Triangle AABB
        t_min = min(v0, v1, v2, key=lambda v: v.x).min()
        t_max = max(v0, v1, v2, key=lambda v: v.x).max()
        
        # Voxel index range
        x_min = int(floor((t_min.x - origin.x) / voxel_size))
        x_max = int(ceil((t_max.x - origin.x) / voxel_size))
        y_min = int(floor((t_min.y - origin.y) / voxel_size))
        y_max = int(ceil((t_max.y - origin.y) / voxel_size))
        z_min = int(floor((t_min.z - origin.z) / voxel_size))
        z_max = int(ceil((t_max.z - origin.z) / voxel_size))
        
        # Clamp to grid bounds
        x_min = max(0, x_min)
        x_max = min(dims[0]-1, x_max)
        y_min = max(0, y_min)
        y_max = min(dims[1]-1, y_max)
        z_min = max(0, z_min)
        z_max = min(dims[2]-1, z_max)
        
        for z in range(z_min, z_max + 1):
            for y in range(y_min, y_max + 1):
                for x in range(x_min, x_max + 1):
                    # Voxel center
                    center = Vector3(
                        (x + 0.5) * voxel_size + origin.x,
                        (y + 0.5) * voxel_size + origin.y,
                        (z + 0.5) * voxel_size + origin.z
                    )
                    
                    if aabb_triangle_intersection(center, voxel_size, v0, v1, v2):
                        grid[z][y][x] = 1
                        
    return grid, origin, voxel_size

def aabb_triangle_intersection(center, size, v0, v1, v2):
    # Translate vertices relative to AABB center
    tv0 = v0 - center
    tv1 = v1 - center
    tv2 = v2 - center
    
    # Edge vectors
    e0 = tv1 - tv0
    e1 = tv2 - tv1
    e2 = tv0 - tv2
    
    # Half extents
    h = size / 2.0
    
    # Test 13 axes
    axes = []
    # AABB axes
    axes.append(Vector3(1,0,0))
    axes.append(Vector3(0,1,0))
    axes.append(Vector3(0,0,1))
    # Triangle normal
    axes.append(cross(e0, e1))
    # Edge cross products
    for edge in [e0, e1, e2]:
        for axis in [Vector3(1,0,0), Vector3(0,1,0), Vector3(0,0,1)]:
            axes.append(cross(axis, edge))
            
    for axis in axes:
        # Project vertices
        p0 = dot(tv0, axis)
        p1 = dot(tv1, axis)
        p2 = dot(tv2, axis)
        
        min_p = min(p0, p1, p2)
        max_p = max(p0, p1, p2)
        
        # Project AABB radius
        r = abs(axis.x) * h + abs(axis.y) * h + abs(axis.z) * h
        
        # Separation test
        if min_p > r or max_p < -r:
            return False
            
    return True
```

## Subtopics

### [Level 1 Triangle-Voxel Classification](4872-level-1-triangle-voxel-classification.md)
Level 1 Triangle-Voxel Classification classifies input triangles into a coarse 3D voxel grid by mapping vertices to voxel indices and testing overlap with all candidate voxels the triangle spans. It solves the problem of spatial indexing for volume rendering by creating a list of candidate triangles for every voxel, enabling efficient downstream processing.

### [Tessellation-based Voxelization](5430-tessellation-based-voxelization.md)
Tessellation-based Voxelization is a GPU-accelerated method for generating 3D voxel grids from triangle meshes by leveraging the hardware tessellation pipeline to subdivide geometry before rasterization. It differs from fixed-function or CPU-based voxelizers by enabling adaptive triangle density and displacement mapping during the generation phase, allowing for higher fidelity in complex regions.

### [Fake Voxelization via Triangle-Cube Intersection](6951-fake-voxelization-via-triangle-cube-intersection.md)
Fake Voxelization via Triangle-Cube Intersection is a surface-only voxelization technique that digitizes a triangulated mesh by independently testing each triangle against a grid of axis-aligned cubes (voxels). Unlike solid voxelization methods that fill the interior volume using Constructive Solid Geometry (CSG), this approach outputs only the voxels intersected by the mesh surface, making it computationally simpler and suitable for generating surface representations. It is distinguished from its siblings by its independence from tessellation depth and its reliance on a template-based intersection test to control topological separability (6- or 26-connectivity).

### [Robust Mesh Voxelization via Exact Predicates](8770-robust-mesh-voxelization-via-exact-predicates.md)
A mesh-native voxelizer that produces an occupancy grid or a signed-distance field (SDF) over a Piecewise Linear Complex (PLC)'s bounding box, using exact-predicate classification to avoid epsilon-ray speckle. It sets itself apart from its siblings by relying on Shewchuk's exact geometric predicates for robust inside/outside determination, ensuring watertight meshes classify correctly in single precision without the artifacts common in epsilon-based ray casting. Unlike B-Rep CAD kernels such as OCCT which classify against exact analytic surfaces, this method classifies against the input tessellation, meaning its fidelity is bounded by the input faceting accuracy.

### [Triangle Subdivision for Voxelization](11480-triangle-subdivision-for-voxelization.md)
Triangle Subdivision for Voxelization is a pre-processing method that recursively splits mesh triangles to ensure they are small enough to be voxelized efficiently and predictably. It solves the problem of variable voxel counts per triangle, which complicates memory allocation and parallel processing in out-of-core or batch-based voxelization pipelines. Unlike general-purpose mesh smoothing or tessellation, this method is geometry-driven, targeting specific edge-length or area thresholds relative to the voxel resolution to guarantee homogeneous voxel generation and compact Morton index ranges. It differs from [Level 1 Triangle-Voxel Classification](4872-level-1-triangle-voxel-classification.md) by actively modifying the mesh geometry rather than just classifying existing triangles, and from [Tessellation-based Voxelization](5430-tessellation-based-voxelization.md) by using a deterministic, CPU/GPU-friendly iterative queue rather than hardware tessellation pipelines.

### [Voxel Plane Intersection via Vertex Weights](15504-voxel-plane-intersection-via-vertex-weights.md)
This method rasterizes a triangle into a voxel grid by testing candidate voxels within the triangle's axis-aligned bounding box (AABB) against the triangle's plane and its three edge tangent planes. It is distinguished from sibling methods by using a discrete vertex-weight summation algorithm instead of continuous geometric intersection tests or tessellation, providing a brute-force but highly parallelizable approach suitable for CPU implementation.

### Mesh-based VCP Grid Generation
Computes a Vector-to-Closest-Point (VCP) from grid points to triangles using barycentric coordinates of the perpendicular projection [S7, unofficial]. If the projection falls outside the triangle, it computes the closest point on the edges [S7, unofficial]. Triangles are inserted into an empty grid, updating grid points if the current VCP distance is smaller [S7, unofficial]. The data is expanded using region growing, where empty points adopt the triangle of their neighbors, and existing points update if a neighbor's triangle is closer [S7, unofficial].

### Exact Voxelization Method
An alternative voxelization method implemented in binvox, using triangle overlap code by Tomas Akenine-Möller [S8]. A bug existed in version 1.17 where triangles completely at max x/y/z were not voxelized correctly, and in version 1.02, the `-e` option caused triangles to be voxelized too thick [S8].

### Sparse Voxelization via Scanline Parity Fill
Memory is proportional to crossings plus output, not bounding box volume [S9, unofficial]. Uses the even-odd rule, so face winding is irrelevant and enclosed cavities are correctly left empty [S9, unofficial]. Voxel $i$ covers $[(i - 0.5) \cdot spacing, (i + 0.5) \cdot spacing)$, with center at $i \cdot spacing$ [S9, unofficial]. It rasterizes a trimesh into integer voxel coordinates via exact conservative rasterization (emitting a voxel iff the triangle genuinely intersects its cube using SAT) followed by a scanline parity fill in the XY projection, sorting Z crossings per column and emitting cells between pairs as runs [S9, unofficial]. Unlike `trimesh.voxelized`, this library fills sparsely, avoiding dense array allocation for bounding boxes [S9, unofficial].

### Polygon-to-Voxel Initialization
Converts a polygonal mesh input into a voxel-set representation to prepare non-voxel models for the carving simulator [S10, book]. It identifies the voxel-space volume bounding the triangle by finding which voxels contain each vertex of the model's bounding box, iterates through all voxels within the bounding volume to perform a fast 3D triangle-box overlap test (Akenine-Möller) to find intersecting voxels, and uses these to form a boundary around the mesh volume, then fills the interior volume using a 3D scanline filling algorithm [S10, book].

## Operating characteristics
*   **Time Complexity:** $O(N_t \cdot N_v)$, where $N_t$ is the number of triangles and $N_v$ is the average number of voxels in a triangle's bounding box. In the worst case (large triangles covering the whole grid), this is $O(N_t \cdot N_x N_y N_z)$ [S1, S5, unofficial].
*   **Memory Complexity:** $O(N_x N_y N_z)$ for the grid storage [S5, unofficial]. Sparse variants reduce this to $O(N_{occupied})$ [S9, unofficial].
*   **Performance:** The described algorithm produces almost 100 million voxels per second per thread [S6, unofficial].
*   **Strengths:** Simple to implement; robust intersection test (SAT) handles arbitrary triangle orientations; suitable for CPU and GPU parallelization [S1, S3, S5, unofficial].
*   **Limitations:** Performance degrades with large triangles relative to voxel size; requires careful handling of floating-point precision (epsilon) to avoid gaps or speckle [S2, S6, unofficial].
*   **When to use:** When a simple, robust surface or solid voxelization is needed without complex preprocessing or hardware-specific pipelines [S1, S3, unofficial].
*   **When not to use:** For very large scenes with high-resolution grids where sparse representations are necessary, or when signed distance fields are required directly from the intersection test (which requires additional stabbing methods) [S6, S9, unofficial].

## Background
The method was popularized by David Rosen in a 2009 blog post describing voxelization for the game *Overgrowth* [S1, S4, unofficial]. It relies on the Separating Axis Theorem (SAT) for robust AABB-triangle intersection, a technique widely used in collision detection [S3, S5, unofficial]. Variants and implementations exist in various tools, including binvox (using Akenine-Möller overlap code) [S8], and sparse voxelization libraries like `sparse-cubes` [S9, unofficial].

## Sources
[S1] Triangle mesh voxelization, http://blog.wolfire.com/2009/11/Triangle-mesh-voxelization, fetched 2026-10-26 (unofficial)
[S2] WildPixelGames/voxelis, https://github.com/WildPixelGames/voxelis, fetched 2026-10-26 (unofficial)
[S3] mkmarek/svo-rs, https://github.com/mkmarek/svo-rs, fetched 2026-10-26 (unofficial)
[S4] Triangle Mesh Voxelization - Game Developer, https://www.gamedeveloper.com/programming/triangle-mesh-voxelization, fetched 2026-10-26 (unofficial)
[S5] MeshからVoxel生成, https://qiita.com/fukaken5050/items/cba76aa593372dc135b7, fetched 2026-10-27 (unofficial)
[S6] Mesh to Voxel data Algorithm? : r/VoxelGameDev - Reddit, https://www.reddit.com/r/VoxelGameDev/comments/1426pgd/mesh_to_voxel_data_algorithm/, fetched 2026-10-30 (unofficial)
[S7] Vector-to-Closest-Point Octree for Surface Ray-Casting, https://doi.org/10.2312/vmv.20151259, fetched 2026-10-26 (unofficial)
[S8] binvox 3D mesh voxelizer, keywords: voxelization, voxelisation, 3D model, https://www.patrickmin.com/binvox/, fetched 2026-10-29
[S9] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
[S10] Haptic-Based 3D Carving Simulator, https://doi.org/10.5772/8682, fetched 2026-10-26 (book)
