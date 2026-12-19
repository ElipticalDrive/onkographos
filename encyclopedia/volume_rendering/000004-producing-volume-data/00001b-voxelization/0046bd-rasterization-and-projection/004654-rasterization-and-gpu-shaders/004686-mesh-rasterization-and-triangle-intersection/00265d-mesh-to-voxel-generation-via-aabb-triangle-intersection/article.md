# Mesh to Voxel Generation via AABB-Triangle Intersection

Also called: AABB-Triangle Voxelization, Triangle Voxelization via AABB-Triangle SAT, Voxelization via Triangle-Cube Intersection, Triangle-Cube Intersection Voxelization, Triangle-to-Voxel Conversion, Triangle Mesh Voxelization, Bounding Box Voxelization

## Overview
This method converts a triangle mesh into a 3D voxel grid by iterating over the axis-aligned bounding box (AABB) of each triangle and testing every candidate voxel cube against the triangle using the Separating Axis Theorem (SAT) [S1, S3, S5, unofficial]. It solves the problem of spatial indexing for volume rendering by creating a list of occupied voxels that intersect the mesh surface [S1, unofficial]. Unlike [Template-based Voxelization](7964-template-based-voxelization.md) which relies on pre-computed templates, or [Tessellation-based Voxelization](5430-tessellation-based-voxelization.md) which subdivides geometry, this method performs direct geometric intersection tests on the input triangles [S1, S3, unofficial]. It is distinguished from [Fake Voxelization via Triangle-Cube Intersection](6951-fake-voxelization-via-triangle-cube-intersection.md) by its explicit use of SAT for robust overlap detection, ensuring topological separability [S1, S3, unofficial].

## How it works
**Inputs:** A triangle mesh defined by vertices $V$ and indices $I$, a world-space transformation matrix $M$, a voxel size $s$ (edge length of a cube), and an optional epsilon $\epsilon$ for precision [S2, S3, S5, unofficial].
**Outputs:** A set of occupied voxel coordinates, typically stored as a sparse hash set or a dense 3D integer array where $1$ indicates intersection and $0$ indicates empty [S2, S3, S5, unofficial].

**Data Structures:**
*   `Triangle`: Contains three 3D vectors `p1`, `p2`, `p3` representing vertices in world space [S5, unofficial].
*   `VoxelGrid`: A 3D array `int[y, z, x]` or a `HashSet<UVec3>` storing voxel indices [S3, S5, unofficial].
*   `AABB`: Defined by a center point $c$ and half-extents $e = (s/2, s/2, s/2)$ [S5, unofficial].

**Steps:**

1.  **Grid Initialization:**
    Compute the world-space bounding box of the mesh vertices by transforming them with $M$ and finding the component-wise minimum ($min$) and maximum ($max$) [S3, S5, unofficial].
    Round $min$ down to the nearest multiple of $s$ and $max$ up to the nearest multiple of $s$ [S5, unofficial].
    If any dimension of $max$ equals $min$, add $s$ to that dimension to ensure non-zero size [S5, unofficial].
    Calculate the grid origin (left-top-corner) $O$ by rounding $min$ down and subtracting $s$ to ensure boundary triangles are captured [S3, unofficial].
    Determine grid dimensions $D_x, D_y, D_z$ based on the bounding box size divided by $s$ [S1, S5, unofficial].

2.  **Voxel Iteration:**
    For each triangle $T$ in the mesh:
    a. Compute the triangle's world-space bounding box $[t_{min}, t_{max}]$ [S3, unofficial].
    b. Calculate the voxel index range $[i_{min}, i_{max}]$ that overlaps this bounding box:
       $$i_{min} = \lfloor \frac{t_{min} - O}{s} \rfloor$$
       $$i_{max} = \lceil \frac{t_{max} - O}{s} \rceil$$
    c. Clamp $i_{min}$ and $i_{max}$ to the grid bounds $[0, D-1]$ [S2, unofficial].
    d. Iterate through all voxel indices $(x, y, z)$ in the inclusive range $[i_{min}, i_{max}]$ [S2, S3, unofficial].

3.  **Intersection Test (SAT):**
    For each voxel $(x, y, z)$, compute its world-space center $c_v$ and AABB $[v_{min}, v_{max}]$ [S2, S3, unofficial].
    $$c_v = O + (x, y, z) \times s + (s/2, s/2, s/2)$$
    Test if the triangle intersects the voxel AABB using the Separating Axis Theorem [S3, S5, unofficial]:
    a. Translate triangle vertices relative to the box center: $v_i' = v_i - c_v$ [S3, unofficial].
    b. Compute triangle edge vectors: $f_0 = v_1' - v_0'$, $f_1 = v_2' - v_1'$, $f_2 = v_0' - v_2'$ [S3, unofficial].
    c. Define AABB axes: $u_0=(1,0,0)$, $u_1=(0,1,0)$, $u_2=(0,0,1)$ [S3, unofficial].
    d. Compute the triangle normal: $n_{tri} = f_0 \times f_1$ [S3, unofficial].
    e. Test separation on 13 axes:
       i. The 3 AABB axes ($u_0, u_1, u_2$).
       ii. The triangle normal ($n_{tri}$).
       iii. The 9 cross products of AABB axes and triangle edges ($u_i \times f_j$ for $i,j \in \{0,1,2\}$) [S3, unofficial].
    f. For each axis $A$, project the translated triangle vertices and the AABB half-extents $e$:
       Triangle projection interval: $p_i = v_i' \cdot A$ for $i \in \{0,1,2\}$. Let $p_{min} = \min(p_0, p_1, p_2)$ and $p_{max} = \max(p_0, p_1, p_2)$ [S3, unofficial].
       AABB projection radius: $r = e_x |u_0 \cdot A| + e_y |u_1 \cdot A| + e_z |u_2 \cdot A|$ [S3, unofficial].
       Separation condition: $\max(\min(p_0,p_1,p_2), -\max(p_0,p_1,p_2)) > r$ [S3, unofficial].
    g. If all 13 axes pass the test (no separation), the triangle intersects the voxel [S3, unofficial].

4.  **Marking:**
    If an intersection is detected, mark the voxel as occupied in the output structure [S2, S3, S5, unofficial].
    If using a dense array, set `_voxels[y, z, x] = 1` [S5, unofficial].
    If using a hash set, insert the voxel coordinate [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mesh_to_voxel(mesh_vertices, mesh_triangles, apply_transform, voxel_size):
    # Helper: 3D vector operations
    def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
    def add(a, b): return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
    def scale(a, s): return (a[0]*s, a[1]*s, a[2]*s)
    def min_vec(a, b): return (min(a[0], b[0]), min(a[1], b[1]), min(a[2], b[2]))
    def max_vec(a, b): return (max(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2]))
    def floor_vec(a, s): return (int(a[0]//s), int(a[1]//s), int(a[2]//s))
    def ceil_vec(a, s): return (int(-(-a[0]//s)), int(-(-a[1]//s)), int(-(-a[2]//s)))

    # 1. Compute World Bounds
    vertices_world = [apply_transform(v) for v in mesh_vertices]
    min_coord = vertices_world[0]
    max_coord = vertices_world[0]
    for v in vertices_world[1:]:
        min_coord = min_vec(min_coord, v)
        max_coord = max_vec(max_coord, v)
        
    # Round bounds to voxel grid
    grid_min = scale(floor_vec(min_coord, voxel_size), voxel_size)
    grid_max = scale(ceil_vec(max_coord, voxel_size), voxel_size)
    
    # Ensure non-zero dimensions
    if grid_max[0] == grid_min[0]: grid_max = add(grid_max, (voxel_size, 0, 0))
    if grid_max[1] == grid_min[1]: grid_max = add(grid_max, (0, voxel_size, 0))
    if grid_max[2] == grid_min[2]: grid_max = add(grid_max, (0, 0, voxel_size))
    
    # Grid origin offset to capture boundary triangles
    origin = sub(grid_min, (voxel_size, voxel_size, voxel_size))
    
    # Compute grid dimensions
    grid_size = sub(grid_max, grid_min)
    grid_width = int(grid_size[0] / voxel_size)
    grid_height = int(grid_size[1] / voxel_size)
    grid_depth = int(grid_size[2] / voxel_size)
    
    occupied_voxels = set()
    
    for triangle in mesh_triangles:
        v0, v1, v2 = [apply_transform(p) for p in triangle]
        
        # Compute triangle AABB
        t_min = min_vec(v0, min_vec(v1, v2))
        t_max = max_vec(v0, max_vec(v1, v2))
        
        # Compute voxel index range
        ix_min = floor_vec(sub(t_min, origin), voxel_size)[0]
        ix_max = ceil_vec(sub(t_max, origin), voxel_size)[0]
        iy_min = floor_vec(sub(t_min, origin), voxel_size)[1]
        iy_max = ceil_vec(sub(t_max, origin), voxel_size)[1]
        iz_min = floor_vec(sub(t_min, origin), voxel_size)[2]
        iz_max = ceil_vec(sub(t_max, origin), voxel_size)[2]
        
        # Clamp to grid bounds
        ix_min = max(0, ix_min)
        ix_max = min(grid_width - 1, ix_max)
        iy_min = max(0, iy_min)
        iy_max = min(grid_height - 1, iy_max)
        iz_min = max(0, iz_min)
        iz_max = min(grid_depth - 1, iz_max)
        
        # 3. Test Voxels
        for x in range(ix_min, ix_max + 1):
            for y in range(iy_min, iy_max + 1):
                for z in range(iz_min, iz_max + 1):
                    # Voxel center
                    center = add(add(origin, scale((x, y, z), voxel_size)), scale((voxel_size, voxel_size, voxel_size), 0.5))
                    
                    if aabb_triangle_intersection(center, voxel_size, v0, v1, v2):
                        occupied_voxels.add((x, y, z))
                        
    return occupied_voxels

def aabb_triangle_intersection(center, size, v0, v1, v2):
    # Translate vertices relative to AABB center
    tv0 = sub(v0, center)
    tv1 = sub(v1, center)
    tv2 = sub(v2, center)
    
    # Edge vectors
    e0 = sub(tv1, tv0)
    e1 = sub(tv2, tv1)
    e2 = sub(tv0, tv2)
    
    # Triangle normal
    normal = cross(e0, e1)
    
    # AABB half-extents
    half = scale((size, size, size), 0.5)
    
    # Test 13 axes
    axes = [
        (1, 0, 0), (0, 1, 0), (0, 0, 1), # AABB axes
        normal, # Triangle normal
        cross((1, 0, 0), e0), cross((1, 0, 0), e1), cross((1, 0, 0), e2),
        cross((0, 1, 0), e0), cross((0, 1, 0), e1), cross((0, 1, 0), e2),
        cross((0, 0, 1), e0), cross((0, 0, 1), e1), cross((0, 0, 1), e2)
    ]
    
    for axis in axes:
        # Project triangle vertices
        p0 = dot(tv0, axis)
        p1 = dot(tv1, axis)
        p2 = dot(tv2, axis)
        
        min_p = min(p0, p1, p2)
        max_p = max(p0, p1, p2)
        
        # Project AABB (radius is sum of absolute projections of half-extents)
        r = half[0]*abs(axis[0]) + half[1]*abs(axis[1]) + half[2]*abs(axis[2])
        
        # Check separation: matches evidence formula max(min(p), -max(p)) > r
        if max(min_p, -max_p) > r:
            return False
            
    return True
```

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point errors can cause gaps or overlaps. An epsilon $\epsilon$ is often added to voxel bounds during testing to prevent missed intersections due to precision limits [S2, unofficial].
*   **Boundary Conditions:** Triangles touching the grid boundary must be fully captured. Subtracting one voxel size from the rounded minimum origin ensures this [S3, unofficial].
*   **Zero-Size Bounds:** If the mesh bounding box has zero extent in any dimension, the voxel size must be added to prevent zero-dimension arrays [S5, unofficial].
*   **Non-Watertight Meshes:** Simple intersection tests produce a surface shell. To fill the interior, a scanline fill algorithm is required [S1, S4, unofficial].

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
Computes the Vector-to-Closest-Point (VCP) from a grid point to a triangle using barycentric coordinates of the perpendicular projection [S7, unofficial]. If the projection falls outside the triangle, it computes the closest point on the triangle edges [S7, unofficial]. Triangles are inserted into an empty grid by updating grid points within the triangle's bounding box if the current VCP distance is greater [S7, unofficial]. The VCP data is expanded using region growing, where empty points adopt the triangle of their neighbors, and existing points update if a neighbor's triangle is closer [S7, unofficial].

### Exact Voxelization Method
An alternative voxelization method implemented in binvox, using triangle overlap code by Tomas Akenine-Möller [S8]. A bug existed in version 1.17 where triangles completely at max x/y/z were not voxelized correctly [S8]. In version 1.02, the `-e` option caused triangles to be voxelized too thick [S8].

### Sparse Voxelization via Scanline Parity Fill
Memory is proportional to crossings plus output, not bounding box volume [S9, unofficial]. Uses the even-odd rule, so face winding is irrelevant and enclosed cavities are correctly left empty [S9, unofficial]. Voxel $i$ covers $[(i - 0.5) \times spacing, (i + 0.5) \times spacing)$, with center at $i \times spacing$ [S9, unofficial]. It rasterizes a trimesh into integer voxel coordinates by performing exact conservative rasterization (emitting a voxel iff the triangle genuinely intersects its cube using SAT) and then performing a scanline parity fill by sorting Z crossings per column and emitting cells between pairs as runs [S9, unofficial]. Unlike dense methods, this library fills sparsely, avoiding dense array allocation for bounding boxes [S9, unofficial].

### Polygon-to-Voxel Initialization
Converts a polygonal mesh input into a voxel-set representation to prepare non-voxel models for the carving simulator [S10, book]. It identifies the voxel-space volume that bounds the triangle by finding which voxels contain each vertex of the model's bounding box [S10, book]. It iterates through all voxels within the bounding volume and performs a fast 3D triangle-box overlap test (Akenine-Möller) to find intersecting voxels [S10, book]. The intersecting voxels form a boundary around the mesh volume, which is then filled using a 3D scanline filling algorithm [S10, book].

## Operating characteristics
**Time Complexity:** $O(N \cdot K)$, where $N$ is the number of triangles and $K$ is the average number of voxels in a triangle's bounding box. Each voxel test involves 13 axis checks [S3, S5, unofficial].
**Memory Complexity:** $O(D_x D_y D_z)$ for a dense grid, or $O(V)$ for a sparse hash set [S2, S3, unofficial].
**Performance:** The described algorithm produces almost 100 million voxels per second per thread [S6, unofficial].
**Strengths:** Simple to implement; robust intersection detection via SAT; suitable for both CPU and GPU [S3, S5, unofficial].
**Limitations:** Performance degrades with high triangle counts and large bounding boxes; does not inherently fill interior volume without a secondary scanline pass [S1, S4, unofficial].
**When to use:** When creating non-hollow representations for deep physical simulations like heat diffusion or fracture [S1, unofficial].
**When not to use:** When signed distance fields are needed directly from the intersection test (requires "Voxel stabbing" or similar methods) [S6, unofficial].

## Background
Originating from early game development techniques for creating destructible environments and physical simulations, this method was popularized by David Rosen in 2009 for use in the game *Overgrowth* [S1, S4, unofficial]. It is used to create non-hollow representations of triangle meshes for deep physical simulations like heat diffusion, fracture, and soft physics [S1, unofficial]. The method relies on the Separating Axis Theorem for robust intersection testing, a standard technique in computational geometry [S3, S5, unofficial].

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
