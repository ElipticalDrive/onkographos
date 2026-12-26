# CPU Mesh Voxelization

Also called: Triangle Rasterization to Grid, Triangle-to-Voxel Rasterization, Triangle rasterization into voxel grid, 3D Triangle Rasterization into Voxel Grid, AABB voxel traversal with plane/edge tests

## Overview

CPU Mesh Voxelization converts a triangle mesh into a 3D grid of voxels by iterating over the bounding box of each triangle and testing each voxel center against the triangle's plane and edge constraints [S2, S3, S5, unofficial]. It differs from its parent [Rasterization-based Voxelization](908-rasterization-based-voxelization.md) by rasterizing triangles into a hash table or bit array of voxel centers and colors, rather than immediately generating a cube mesh for each occupied voxel [S2, unofficial]. It differs from [3D Grid Rasterization](903-3d-grid-rasterization.md) by using exact geometric overlap tests (plane and edge constraints) rather than simple grid cell containment, and from [GPU Volume Kernel Voxelization](1496-gpu-volume-kernel-voxelization.md) by executing sequentially on the CPU without parallel compute shaders [S3, S5, unofficial].

## How it works

### Inputs and Outputs
- **Input**: A triangle mesh defined by vertices $V = \{v_0, v_1, \dots, v_{N-1}\}$ and face indices. A target grid resolution $res$ (integer, typically 32, 64, or 128) [S3, unofficial].
- **Output**: A voxel grid data structure. Common layouts include:
    - A 1D array of `unsigned int` or `uint8_t` of size $res^3$, where value 1 indicates an occupied voxel [S3, unofficial].
    - A bit-packed array `voxel_table` where each bit represents a voxel [S5, unofficial].
    - A `Vec<u128>` where each element packs a $4 \times 4 \times 8$ voxel block [S2, unofficial].

### Data Structures
- **Voxel Grid**:
    - Linear index mapping: $idx = x + y \cdot res + z \cdot res^2$ for coordinates $(x, y, z)$ [S3, unofficial].
    - If using Morton codes, index is computed via `mortonEncode_LUT(x, y, z)` [S5, unofficial].
- **Bounding Box**: Axis-Aligned Bounding Box (AABB) defined by min/max coordinates $(X_0, X_1, Y_0, Y_1, Z_0, Z_1)$ in grid space [S4, unofficial].
- **Buffers (for DDA variant)**: Left/Right buffers `lx[vsz], ly[vsz], lz[vsz]` and `rx[vsz], ry[vsz], rz[vsz]` where $vsz = \max(vxs, vys, vzs)$ [S4, unofficial].

### Steps

1. **Preprocessing**:
    - Parse the mesh (e.g., PLY/OFF) and extract vertices and indices [S2, S3, unofficial].
    - Compute the global AABB of the mesh vertices [S2, unofficial].
    - Normalize the mesh to fit the grid:
        - Calculate scale: $scale = \frac{res}{\max(\text{extent}_x, \text{extent}_y, \text{extent}_z)}$ [S1, unofficial].
        - Transform vertices to grid space: $p' = (p - \text{min\_bound}) \cdot scale$ [S1, unofficial].
        - Clamp transformed coordinates to $[0, res-1]$ or $res_{next\_down}$ to prevent out-of-bounds access [S1, S2, unofficial].
    - Compute triangle normal: $n = \text{normalize}((v_1 - v_0) \times (v_2 - v_0))$ [S5, unofficial].

2. **Iteration**:
    - For each triangle face $f$:
        - Compute the voxel AABB bounds $[bounds.min\_x, bounds.max\_x] \times [bounds.min\_y, bounds.max\_y] \times [bounds.min\_z, bounds.max\_z]$ in grid coordinates [S3, unofficial].
        - Iterate voxel coordinates $vx, vy, vz$ within these bounds [S3, unofficial].

3. **Voxel Test (SAT/Plane-Edge)**:
    - Compute voxel center: $c = (\frac{vx + 0.5}{res}, \frac{vy + 0.5}{res}, \frac{vz + 0.5}{res})$ [S3, unofficial].
    - **Plane Test**:
        - Compute distance from plane: $d = n \cdot c$ [S2, unofficial].
        - Determine plane bounds using the normal's signum vector $s = \text{signum}(n)$:
          $$lower = n \cdot v_0 - (n \cdot \mathbf{1} + n \cdot s) \cdot 0.5$$
          $$upper = n \cdot v_0 - (n \cdot \mathbf{1} - n \cdot s) \cdot 0.5$$
          where $\mathbf{1}$ is a vector of ones [S2, unofficial].
        - If $d < lower$ or $d > upper$, the voxel is outside the triangle's slab [S2, unofficial].
    - **Edge Tests**:
        - Compute edge vectors $e_0 = v_1 - v_0$, $e_1 = v_2 - v_1$, $e_2 = v_0 - v_2$ [S5, unofficial].
        - For each projection plane (XY, YZ, ZX), compute edge normals. For example, in XY: $n_{xy, e0} = (-e_{0,y}, e_{0,x})$ [S5, unofficial].
        - Flip signs if the triangle normal points opposite to the projection axis [S5, unofficial].
        - Compute distances $d_{proj} = n_{proj} \cdot p_{proj}$ [S5, unofficial].
        - If any edge test fails (voxel is outside the edge constraint), skip the voxel [S5, unofficial].
    - **Alternative DDA Method**:
        - Select the major axis (dimension with largest AABB span) [S4, unofficial].
        - Rasterize edges into left/right buffers using a 3D DDA line algorithm [S4, unofficial].
        - Fill the interior by connecting left and right buffer entries for each major axis index [S4, unofficial].

4. **Marking**:
    - If the voxel passes all tests, mark it as occupied in the grid [S3, unofficial].
    - If using bit-packing, set the corresponding bit in `voxel_table` [S5, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cpu_mesh_voxelization(mesh_vertices, mesh_faces, resolution):
    # 1. Preprocessing
    min_bound = [min(v[i] for v in mesh_vertices) for i in range(3)]
    max_bound = [max(v[i] for v in mesh_vertices) for i in range(3)]
    extent = [max_bound[i] - min_bound[i] for i in range(3)]
    scale = resolution / max(extent)
    
    grid_vertices = []
    for v in mesh_vertices:
        p = [(v[i] - min_bound[i]) * scale for i in range(3)]
        p = [max(0.0, min(resolution - 1.0, coord)) for coord in p]
        grid_vertices.append(p)
        
    grid_size = resolution ** 3
    grid = [0] * grid_size
    
    # 2. Iterate Triangles
    for face in mesh_faces:
        v0 = grid_vertices[face[0]]
        v1 = grid_vertices[face[1]]
        v2 = grid_vertices[face[2]]
        
        e0 = [v1[i] - v0[i] for i in range(3)]
        e1 = [v2[i] - v1[i] for i in range(3)]
        n = cross(e0, e1)
        n_len = sqrt(dot(n, n))
        if n_len == 0: continue
        n = [n[i] / n_len for i in range(3)]
        
        bounds_min = [int(min(v0[i], v1[i], v2[i])) for i in range(3)]
        bounds_max = [int(max(v0[i], v1[i], v2[i])) for i in range(3)]
        
        # 3. Iterate Voxels in AABB
        for vx in range(bounds_min[0], bounds_max[0] + 1):
            for vy in range(bounds_min[1], bounds_max[1] + 1):
                for vz in range(bounds_min[2], bounds_max[2] + 1):
                    cx = (vx + 0.5) / resolution
                    cy = (vy + 0.5) / resolution
                    cz = (vz + 0.5) / resolution
                    center = [cx, cy, cz]
                    
                    # Plane Test
                    signum_n = [1.0 if n[i] > 0 else -1.0 for i in range(3)]
                    sum_n = sum(n)
                    dot_signum = dot(n, signum_n)
                    
                    lower = dot(n, v0) - (sum_n + dot_signum) * 0.5
                    upper = dot(n, v0) - (sum_n - dot_signum) * 0.5
                    
                    d = dot(n, center)
                    if d < lower or d > upper:
                        continue
                        
                    # Edge Tests (XY, YZ, ZX projections)
                    if not check_edge_constraints(center, v0, v1, v2, n):
                        continue
                        
                    idx = vx + vy * resolution + vz * resolution * resolution
                    grid[idx] = 1
                    
    return grid

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def dot(a, b):
    return sum(a[i]*b[i] for i in range(3))

def check_edge_constraints(center, v0, v1, v2, n):
    # Check projections on XY, YZ, ZX planes against edge constraints [S5, unofficial]
    edges = [(v0, v1), (v1, v2), (v2, v0)]
    proj_axes = [(0, 1), (1, 2), (2, 0)]
    for ax, ay in proj_axes:
        p_proj = [center[ax], center[ay]]
        for v_start, v_end in edges:
            e = [v_end[i] - v_start[i] for i in range(3)]
            n_proj = [-e[ay], e[ax]]
            if n[ax] < 0: n_proj[0] = -n_proj[0]
            if n[ay] < 0: n_proj[1] = -n_proj[1]
            d_proj = dot(n_proj, p_proj)
            if d_proj < 0.0:
                return False
    return True
```

### Parameters
- `resolution`: Grid dimension per axis. Type: integer. Typical: 32, 64, 128 [S3, unofficial].
- `float_error`: Tolerance for floating-point comparisons. Value: $10^{-6}$ [S5, unofficial].
- `morton_order`: Boolean. If true, use Morton codes for indexing; otherwise, linear indexing [S5, unofficial].
- `half`: Half-voxel offset for center calculation, computed as $0.5 / res$ [S3, unofficial].

### Edge Cases and Pitfalls
- **Degenerate Triangles**: Triangles with zero area (collinear vertices) must be skipped to prevent division by zero in normal calculation or barycentric interpolation [S1, unofficial].
- **Boundary Conditions**: Vertices exactly at `resolution` would index out of bounds. Coordinates must be clamped to `resolution - 1` or `resolution.next_down()` [S2, unofficial].
- **Non-Triangle Faces**: Quads or n-gons must be triangulated or skipped [S1, unofficial].
- **Precision**: Floating-point precision errors in plane/edge tests can cause holes or leaks. Using a small epsilon tolerance is recommended [S5, unofficial].
- **Clipping**: Edges or the triangle may extend outside the voxel grid. The code handles this by checking bounds inside the DDA loop, though clipping before iteration is faster [S4, unofficial].
- **Degenerate Lines**: If the line length is 0 (single pixel), the code handles it separately to avoid division by zero or infinite loops in the DDA [S4, unofficial].

## Subtopics

### [Voxelization via Triangle Scattering](3779-voxelization-via-triangle-scattering.md)
Voxelization via Triangle Scattering converts a triangle mesh into a 3D grid of voxels to identify the air region for acoustic simulation. It rasterizes surface triangles into the grid using an exact overlap test and isolates the connected air volume via flood fill, avoiding acceleration structures like BVHs. It differs from its parent [CPU Mesh Voxelization](3137-cpu-mesh-voxelization.md) by scattering triangles into cells rather than iterating cells against triangles, and from [Inner Loop Optimizations for CPU Mesh Voxelization](4048-inner-loop-optimizations-for-cpu-mesh-voxelization.md) by prioritizing exact geometric overlap over conservative bounding box approximations.

### [Inner Loop Optimizations for CPU Mesh Voxelization](4048-inner-loop-optimizations-for-cpu-mesh-voxelization.md)
This method applies structural and algorithmic optimizations to the core inner loop of `MeshProcessor::voxelize` to reduce constant overhead when processing millions of grid cells. It distinguishes itself from sibling methods by focusing on pre-allocating the `hit_xs` array to avoid dynamic reallocations, hoisting loop-invariant calculations, and replacing binary searches with rolling indices to achieve amortized $O(1)$ lookups, rather than changing the fundamental rasterization approach.

### [Vertex-Based Simple Voxelization](19351-vertex-based-simple-voxelization.md)
Vertex-Based Simple Voxelization converts a triangle mesh into a 3D voxel grid by marking only the voxels that contain the mesh's vertices, ignoring edges and faces to maximize speed. Unlike its sibling [Voxelization via Triangle Scattering](3779-voxelization-via-triangle-scattering.md), which rasterizes triangle surfaces, this method is strictly point-based, making it significantly faster but prone to leaving large empty regions in thin geometry or large triangles.

### Accurate Method for Voxelizing Polygon Meshes
A method for transforming a polygon mesh into a 3D grid/voxel data set that produces a mathematically correct, thin voxel model with configurable separability [S6, unofficial]. It performs a spherical test on every vertex, a cylindrical test on every edge, and a test with 6 planes forming a closed volume around the given face [S6, unofficial]. It requires 3 relatively simple tests per polygon and processes 3 million polygons per second [S6, unofficial]. Optimization involves re-using computed normals and cross products [S6, unofficial].

### Binary Voxelization Algorithms
Spatial enumeration employs point or cell classification methods in exhaustive fashion or by recursive subdivision [S7, book]. Efficient algorithms for polygons use an integer-based decision mechanism embedded within a scan-line filling algorithm [S7, book]. Algorithms for parametric curves, surfaces, and volumes use an integer-based forward differencing technique [S7, book]. Algorithms for quadric objects (cylinders, spheres, cones) use 'weaving' algorithms where a discrete circle/line sweeps along a discrete circle/line [S7, book]. Huang et al. devised an algorithm for polygon meshes employing a geometric measure for each candidate voxel to determine its N-simplicity [S7, book]. Subdivision techniques are computationally expensive and inappropriate for medium or high resolution grids [S7, book].

## Operating characteristics

- **Time Complexity**: $O(T \cdot V_{bb})$, where $T$ is the number of triangles and $V_{bb}$ is the average number of voxels in each triangle's bounding box [S2, unofficial]. Each voxel test performs a constant number of dot products (10 total) [S2, unofficial].
- **Memory Complexity**: $O(res^3)$ for the voxel grid [S3, unofficial].
- **Performance**: Measured performance depends on resolution and scene complexity. For a resolution of 128, the grid size is $2,097,152$ voxels [S2, unofficial]. The method processes 3 million polygons per second in optimized implementations [S6, unofficial].
- **Strengths**: Simple to implement, exact geometric overlap [S1, unofficial].
- **Limitations**: Slow for high-resolution grids due to $O(res^3)$ memory and $O(T \cdot V_{bb})$ time complexity. Subdivision techniques are computationally expensive and inappropriate for medium or high resolution grids [S7, book].

## Background

CPU Mesh Voxelization originated as a sequential baseline for parallel voxelization projects [S3, unofficial]. It is commonly used in offline rendering, acoustic simulation, and manufacturing process simulation [S4, S1, unofficial]. The method has been implemented in various forms, including OpenMP and CUDA variants, to compare performance across different backends [S3, unofficial].

## Sources

[S1] rayferric/voxel-engine, https://github.com/rayferric/voxel-engine, fetched 2026-10-24 (unofficial)
[S2] GitHub - DeadlockCode/voxel_ray_traversal, https://github.com/DeadlockCode/voxel_ray_traversal, fetched 2026-10-25 (unofficial)
[S3] simenzzz/Parallel-Project, https://github.com/simenzzz/Parallel-Project, fetched 2026-10-26 (unofficial)
[S4] 3D triangle rasterization into voxel grid, https://stackoverflow.com/questions/74251620/3d-triangle-rasterization-into-voxel-grid, fetched 2026-10-27 (unofficial)
[S5] GitHub - Forceflow/cuda_voxelizer: CUDA Voxelizer to convert polygon ..., https://github.com/Forceflow/cuda_voxelizer, fetched 2026-10-27 (unofficial)
[S6] An accurate method for Voxelizing Polygon Meshes - Jeroen Baert's Blog, https://www.forceflow.be/2012/10/26/an-accurate-method-for-voxelizing-polygon-meshes/, fetched 2026-10-30 (unofficial)
[S7] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
