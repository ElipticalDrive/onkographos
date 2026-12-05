# GPU Mesh Voxelization (Schwarz & Seidel 2010)

Also called: GPU Mesh Voxelization via Compute Shaders, Schwarz and Seidel Surface Voxelization, GPU Surface Voxelization

## Overview
GPU Mesh Voxelization converts a triangle mesh into a set of occupied voxel coordinates within a 3D grid by dispatching compute threads to test voxel-triangle intersections [S1, unofficial][S5, unofficial]. It sets itself apart from [Multi-channel Surface Voxelization](1899-multi-channel-surface-voxelization.md) and [GPU Rasterization-based Octree Building](2406-gpu-rasterization-based-octree-building.md) by using explicit geometric containment tests (plane and projection planes) rather than rasterization or ray casting, ensuring exact surface coverage without depth-buffer artifacts [S1, unofficial][S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh defined by vertices $V$ and face indices $F$. The mesh is typically normalized to a bounding box $B=[0,1]^3$ or transformed to local coordinates relative to its minimum bound [S1, unofficial][S5, unofficial].
*   **Output:** A sparse list of occupied voxel coordinates $(x,y,z)$ or a dense bit-packed occupancy grid [S1, unofficial].

**Data Structures:**
1.  **Triangle Data Buffer:** A flat array of floats with 9 floats per triangle ($v_{0x}, v_{0y}, v_{0z}, v_{1x}, \dots, v_{2z}$) [S1, unofficial].
2.  **Voxel Table (`vtable`):** A 1D array of 32-bit unsigned integers [S1, unofficial]. Each bit represents one voxel. The bit index $i$ corresponds to the linear voxel index $i = x + y \cdot G_x + z \cdot G_x \cdot G_y$ [S1, unofficial]. Total size is $\lceil (G_x G_y G_z) / 32 \rceil$ integers [S1, unofficial].
3.  **Info Struct (`voxinfo`):** Contains `bbox` (AABox<float3>), `gridsize` (uint3), `n_triangles` (size_t), and `unit` (float3, computed as $(bbox.max - bbox.min) / gridsize$) [S1, unofficial].
4.  **Output Coordinates:** A 1D integer array of size $N_{voxels} \times 3$ storing $(x,y,z)$ for each occupied voxel [S1, unofficial].

**Parameters:**
*   `resolution` ($G$): The side length of the cubic voxel grid. Dimensions are $(G, G, G)$ [S1, unofficial].
*   `halfSize` ($h$): The half-width of a single voxel cell. Typical value: $0.05$ [S2, unofficial][S3, unofficial].
*   `cellSize` ($s$): $2 \times h$ [S3, unofficial].

**Algorithm Steps:**

1.  **Preprocessing:** Construct the flat triangle data array from vertices and indices [S1, unofficial]. Normalize vertices to the $[0,1]$ range matching the bounding box $[0,1]$ used in the kernel [S1, unofficial]. Calculate grid dimensions $G_x, G_y, G_z$ from mesh bounds and voxel half-size: $G_x = \lceil \text{extents}_x / h \rceil$, etc. [S2, unofficial][S3, unofficial].

2.  **Voxelization Kernel Launch:** Dispatch a compute kernel `voxelize_kernel` with one thread per triangle (stride-based iteration) [S1, unofficial]. Block size is fixed at 256 threads [S4, unofficial] or dynamically determined [S1, unofficial].

3.  **Triangle Processing (per thread):**
    a.  Read triangle vertices $v_0, v_1, v_2$ from global memory [S1, unofficial]. Transform to local coordinates by subtracting the mesh bounding box minimum: $v_i = V_i - \text{bbox.min}$ [S1, unofficial][S5, unofficial].
    b.  Compute edges: $e_0 = v_1 - v_0$, $e_1 = v_2 - v_1$, $e_2 = v_0 - v_2$ [S1, unofficial][S5, unofficial].
    c.  Compute normal $n = e_0 \times e_1$. If $|n| > 10^{-20}$, normalize $n$; otherwise, leave as zero to handle degenerate triangles [S1, unofficial].
    d.  Compute world AABB of the triangle: $t_{world} = \text{AABox}(\min(v_0,v_1,v_2), \max(v_0,v_1,v_2))$ [S1, unofficial].
    e.  Convert to grid coordinates: $t_{grid}.min = \text{clamp}(\lfloor t_{world}.min / \text{unit} \rfloor, 0, G-1)$, $t_{grid}.max = \text{clamp}(\lfloor t_{world}.max / \text{unit} \rfloor, 0, G-1)$ [S1, unofficial].

4.  **Geometric Tests (per voxel in $t_{grid}$):**
    For each voxel $(x,y,z)$ in the bounding box:
    a.  **Plane Test:** Compute corner offset $c$: $c_i = \text{unit}_i$ if $n_i > 0$, else $0$ [S1, unofficial]. Compute $d_1 = n \cdot (c - v_0)$ and $d_2 = n \cdot (\delta_p - c - v_0)$, where $\delta_p = \text{unit}$ [S1, unofficial]. Let $p = (x \cdot \text{unit}_x, y \cdot \text{unit}_y, z \cdot \text{unit}_z)$ [S1, unofficial]. If $(n \cdot p + d_1)(n \cdot p + d_2) > 0$, the voxel is outside the triangle slab; skip [S1, unofficial][S5, unofficial].
    b.  **Projection Tests:** Compute 2D edge normals and constants for XY, YZ, and ZX planes [S1, unofficial].
        *   **XY:** $n_{xy\_e0} = (-e_{0y}, e_{0x})$. If $n_z < 0$, negate all $n_{xy\_e}$. Compute $d_{xy\_e0} = -(n_{xy\_e0} \cdot v_{0xy}) + \max(0, \text{unit}_x n_{xy\_e0x}) + \max(0, \text{unit}_y n_{xy\_e0y})$ [S1, unofficial]. Check if $n_{xy\_ei} \cdot p_{xy} + d_{xy\_ei} < 0$ for any edge $i$ [S1, unofficial]. If so, skip [S1, unofficial][S5, unofficial].
        *   **YZ:** $n_{yz\_e0} = (-e_{0z}, e_{0y})$. If $n_x < 0$, negate. Check similarly [S1, unofficial][S5, unofficial].
        *   **ZX:** $n_{zx\_e0} = (-e_{0x}, e_{0z})$. If $n_y < 0$, negate. Check similarly [S1, unofficial][S5, unofficial].
    c.  **Mark Voxel:** If all tests pass, compute linear index $loc = x + y G_x + z G_x G_y$ and set the bit in `vtable` using `atomicOr` [S1, unofficial].

5.  **Sparse Extraction:** Launch `extract_kernel` to iterate over `vtable` [S1, unofficial]. If a bit is set, atomically increment a counter and store $(x,y,z)$ in the output array [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mesh_to_voxels_gpu(vertices, faces, resolution):
    """
    vertices: list of [x, y, z] floats
    faces: list of [i0, i1, i2] ints
    resolution: int, grid dimension G
    Returns: list of [x, y, z] ints for occupied voxels
    """
    n_faces = len(faces)
    
    # 1. Preprocessing: Build triangle data and normalize to [0,1]
    # Compute global bbox
    min_v = [min(v[j] for v in vertices) for j in range(3)]
    max_v = [max(v[j] for v in vertices) for j in range(3)]
    
    # Normalize vertices to [0,1]
    norm_vertices = []
    for v in vertices:
        norm_vertices.append([(v[j] - min_v[j]) / (max_v[j] - min_v[j]) for j in range(3)])
        
    # Build flat triangle array (9 floats per tri)
    tri_data = []
    for f in faces:
        v0 = norm_vertices[f[0]]
        v1 = norm_vertices[f[1]]
        v2 = norm_vertices[f[2]]
        tri_data.extend(v0 + v1 + v2)
        
    # Grid info
    G = resolution
    unit = [1.0 / G] * 3  # Since bbox is [0,1]
    
    # 2. Voxel Table (Bit-packed)
    total_voxels = G * G * G
    vtable_size = (total_voxels + 31) // 32
    vtable = [0] * vtable_size
    
    # 3. Voxelization Kernel Simulation (CPU equivalent for clarity)
    # In GPU, this is parallelized per triangle
    for t_idx in range(n_faces):
        base = t_idx * 9
        v0 = [tri_data[base+j] for j in range(3)]
        v1 = [tri_data[base+3+j] for j in range(3)]
        v2 = [tri_data[base+6+j] for j in range(3)]
        
        # Edges
        e0 = [v1[j] - v0[j] for j in range(3)]
        e1 = [v2[j] - v1[j] for j in range(3)]
        e2 = [v0[j] - v2[j] for j in range(3)]
        
        # Normal
        cr = [
            e0[1]*e1[2] - e0[2]*e1[1],
            e0[2]*e1[0] - e0[0]*e1[2],
            e0[0]*e1[1] - e0[1]*e1[0]
        ]
        len_n = math.sqrt(sum(c*c for c in cr))
        if len_n > 1e-20:
            n = [c/len_n for c in cr]
        else:
            n = [0.0, 0.0, 0.0]
            
        # Triangle BBox
        t_min = [min(v0[j], v1[j], v2[j]) for j in range(3)]
        t_max = [max(v0[j], v1[j], v2[j]) for j in range(3)]
        
        # Grid BBox
        t_grid_min = [max(0, int(t_min[j] / unit[j])) for j in range(3)]
        t_grid_max = [min(G-1, int(t_max[j] / unit[j])) for j in range(3)]
        
        # Plane Test Setup
        c = [0.0, 0.0, 0.0]
        for j in range(3):
            if n[j] > 0.0:
                c[j] = unit[j]
        
        # d1 = n . (c - v0)
        d1 = sum(n[j] * (c[j] - v0[j]) for j in range(3))
        # d2 = n . (delta_p - c - v0), delta_p = unit
        d2 = sum(n[j] * (unit[j] - c[j] - v0[j]) for j in range(3))
        
        # Projection Constants
        # XY Plane
        n_xy_e0 = [-e0[1], e0[0]]
        n_xy_e1 = [-e1[1], e1[0]]
        n_xy_e2 = [-e2[1], e2[0]]
        if n[2] < 0.0:
            n_xy_e0 = [-x for x in n_xy_e0]
            n_xy_e1 = [-x for x in n_xy_e1]
            n_xy_e2 = [-x for x in n_xy_e2]
            
        def proj_const(edge, v, u):
            return -(edge[0]*v[0] + edge[1]*v[1]) + max(0.0, u[0]*edge[0]) + max(0.0, u[1]*edge[1])
            
        d_xy_e0 = proj_const(n_xy_e0, v0, unit)
        d_xy_e1 = proj_const(n_xy_e1, v1, unit)
        d_xy_e2 = proj_const(n_xy_e2, v2, unit)
        
        # YZ Plane
        n_yz_e0 = [-e0[2], e0[1]]
        n_yz_e1 = [-e1[2], e1[1]]
        n_yz_e2 = [-e2[2], e2[1]]
        if n[0] < 0.0:
            n_yz_e0 = [-x for x in n_yz_e0]
            n_yz_e1 = [-x for x in n_yz_e1]
            n_yz_e2 = [-x for x in n_yz_e2]
            
        d_yz_e0 = proj_const(n_yz_e0, [v0[1], v0[2]], [unit[1], unit[2]])
        d_yz_e1 = proj_const(n_yz_e1, [v1[1], v1[2]], [unit[1], unit[2]])
        d_yz_e2 = proj_const(n_yz_e2, [v2[1], v2[2]], [unit[1], unit[2]])
        
        # ZX Plane
        n_zx_e0 = [-e0[0], e0[2]]
        n_zx_e1 = [-e1[0], e1[2]]
        n_zx_e2 = [-e2[0], e2[2]]
        if n[1] < 0.0:
            n_zx_e0 = [-x for x in n_zx_e0]
            n_zx_e1 = [-x for x in n_zx_e1]
            n_zx_e2 = [-x for x in n_zx_e2]
            
        d_zx_e0 = proj_const(n_zx_e0, [v0[2], v0[0]], [unit[2], unit[0]])
        d_zx_e1 = proj_const(n_zx_e1, [v1[2], v1[0]], [unit[2], unit[0]])
        d_zx_e2 = proj_const(n_zx_e2, [v2[2], v2[0]], [unit[2], unit[0]])
        
        # Iterate Voxels
        for z in range(t_grid_min[2], t_grid_max[2] + 1):
            for y in range(t_grid_min[1], t_grid_max[1] + 1):
                for x in range(t_grid_min[0], t_grid_max[0] + 1):
                    p = [x * unit[0], y * unit[1], z * unit[2]]
                    
                    # Plane Test
                    n_dot_p = sum(n[j] * p[j] for j in range(3))
                    if (n_dot_p + d1) * (n_dot_p + d2) > 0.0:
                        continue
                        
                    # XY Check
                    p_xy = [p[0], p[1]]
                    if (n_xy_e0[0]*p_xy[0] + n_xy_e0[1]*p_xy[1] + d_xy_e0) < 0.0: continue
                    if (n_xy_e1[0]*p_xy[0] + n_xy_e1[1]*p_xy[1] + d_xy_e1) < 0.0: continue
                    if (n_xy_e2[0]*p_xy[0] + n_xy_e2[1]*p_xy[1] + d_xy_e2) < 0.0: continue
                    
                    # YZ Check
                    p_yz = [p[1], p[2]]
                    if (n_yz_e0[0]*p_yz[0] + n_yz_e0[1]*p_yz[1] + d_yz_e0) < 0.0: continue
                    if (n_yz_e1[0]*p_yz[0] + n_yz_e1[1]*p_yz[1] + d_yz_e1) < 0.0: continue
                    if (n_yz_e2[0]*p_yz[0] + n_yz_e2[1]*p_yz[1] + d_yz_e2) < 0.0: continue
                    
                    # ZX Check
                    p_zx = [p[2], p[0]]
                    if (n_zx_e0[0]*p_zx[0] + n_zx_e0[1]*p_zx[1] + d_zx_e0) < 0.0: continue
                    if (n_zx_e1[0]*p_zx[0] + n_zx_e1[1]*p_zx[1] + d_zx_e1) < 0.0: continue
                    if (n_zx_e2[0]*p_zx[0] + n_zx_e2[1]*p_zx[1] + d_zx_e2) < 0.0: continue
                    
                    # Mark Voxel
                    loc = x + y * G + z * G * G
                    int_loc = loc // 32
                    bit_pos = 31 - (loc % 32)
                    vtable[int_loc] |= (1 << bit_pos)
                    
    # 4. Sparse Extraction
    occupied = []
    for i in range(total_voxels):
        int_loc = i // 32
        bit = 31 - (i % 32)
        if vtable[int_loc] & (1 << bit):
            x = i % G
            y = (i // G) % G
            z = i // (G * G)
            occupied.append([x, y, z])
            
    return occupied
```

**Edge Cases and Pitfalls:**
*   **Degenerate Triangles:** If the triangle normal length is $\le 10^{-20}$, the normal is not normalized [S1, unofficial]. This prevents division by zero and treats the triangle as having no orientation [S1, unofficial].
*   **Boundary Clamping:** Grid coordinates are clamped to $[0, G-1]$ to prevent out-of-bounds memory access when triangles extend slightly outside the $[0,1]$ bounding box [S1, unofficial][S5, unofficial].
*   **Precision:** The SAT implementation in some variants normalizes triangle edges before computing cross products, which can introduce precision issues for very small or degenerate triangles [S2, unofficial].

## Subtopics

### [Sparse Voxel DAG Voxelization via Bounding Box Grid and Plane Projections](1680-sparse-voxel-dag-voxelization-via-bounding-box-grid-and-plan.md)
This method voxelizes a triangle mesh into a Sparse Voxel Octree (SVO) or DAG by iterating over a 2D grid (XY) within a triangle's bounding box, determining the Z-range of voxels intersecting the triangle plane, and filling only those voxels that pass containment tests in the XY, ZX, and YZ projections. It is adapted for Morton-code-based subgrids, serving as the core rasterization step within the Sparse Voxel DAG Voxelization via Bounding Box Grid and Plane Projections framework. It sets itself apart from siblings like [Surface Voxelization](1683-surface-voxelization.md) by using explicit plane projection tests rather than ray casting or SDFs, and from [GPU Mesh Voxelization via Plane/Projection Tests](6744-gpu-mesh-voxelization-via-plane-projection-tests.md) by its specific integration with Morton-coded sparse subgrids and side-array sparseness optimization.

### [Surface Voxelization](1683-surface-voxelization.md)
Surface Voxelization determines which voxels in a 3D grid are intersected by the surface of a triangle mesh. It operates on individual triangles independently, supporting non-watertight meshes without requiring the input geometry to be closed. Unlike naive pipeline-based voxelization that samples only triangle centers, this method ensures coverage by checking collisions within the triangle's bounding volume, either via brute-force iteration or Breadth-First Search (BFS).

### [GPU Mesh Voxelization via Plane/Projection Tests](6744-gpu-mesh-voxelization-via-plane-projection-tests.md)
This method converts a triangle mesh into a solid 3D voxel grid on the GPU by explicitly testing every voxel within a triangle's bounding box against the triangle's plane equation and its 2D projections on the XY, YZ, and ZX planes. It is distinguished from its sibling [GPU Voxelization via Projection and Bitmasking](13349-gpu-voxelization-via-projection-and-bitmasking.md) by using full 3D plane and projection tests for every voxel rather than a compact bitmask per voxel to store depth occupancy, making it suitable for general solid voxelization where explicit geometric containment is required.

### [GPU-based Voxelization via Compute Shader](17936-gpu-based-voxelization-via-compute-shader.md)
A technique to convert 3D triangle meshes into a voxel grid representation using a GPU compute shader. It solves the problem of generating a 3D boolean occupancy grid from mesh geometry by offloading the rasterization or projection logic to the GPU. Unlike CPU-based voxelization, this method leverages parallel compute shaders to mark occupied cells in a global grid buffer.

## Operating characteristics
*   **Time Complexity:** $O(T \cdot V_{local})$, where $T$ is the number of triangles and $V_{local}$ is the average number of voxels in a triangle's bounding box [S2, unofficial][S3, unofficial]. The brute-force triangle-by-voxel approach is $O(V \cdot T)$ in the worst case without spatial acceleration [S2, unofficial][S3, unofficial].
*   **Memory Complexity:** $O(G^3 / 32)$ for the bit-packed voxel table, plus $O(T)$ for triangle data and $O(N_{occupied})$ for the output coordinates [S1, unofficial].
*   **Performance:** Supports resolutions up to $256^3$ with real-time performance (10 fps or higher) for models with up to 2 million triangles [S7, unofficial].
*   **Strengths:** Exact geometric containment; no rasterization artifacts; supports surface and solid variants (with optional propagation pass) [S4, unofficial][S5, unofficial].
*   **Limitations:** Computationally expensive for high triangle counts due to lack of spatial acceleration structures like BVH or grids [S2, unofficial][S3, unofficial].
*   **When to Use:** When exact surface coverage is required and the mesh triangle count is moderate, or when rasterization-based methods are unsuitable [S1, unofficial][S7, unofficial].
*   **When Not to Use:** For very high-poly meshes where $O(V \cdot T)$ becomes prohibitive, or when approximate voxelization is sufficient [S2, unofficial].

## Background
GPU Mesh Voxelization was introduced by M. Schwarz and H.P. Seidel in 2010 in the paper "Fast Parallel Surface and Solid Voxelization on GPU's" [S6]. It is used in applications including volume-based modelling, transparent rendering, and collision detection [S7, unofficial].

## Sources
[S1] yuyujunjun/mesh-voxelize, https://github.com/yuyujunjun/mesh-voxelize, fetched 2026-10-26 (unofficial)
[S2] bzgeb/UnityGPUMeshVoxelizerPart3, https://github.com/bzgeb/UnityGPUMeshVoxelizerPart3, fetched 2026-10-26 (unofficial)
[S3] NotABottle/Voxel-Shader, https://github.com/NotABottle/Voxel-Shader, fetched 2026-10-26 (unofficial)
[S4] michschw/GpuPro3Vox, https://github.com/michschw/GpuPro3Vox, fetched 2026-10-26 (unofficial)
[S5] ivandrodri/gpu-voxelizer, https://github.com/ivandrodri/gpu-voxelizer, fetched 2026-10-26 (unofficial)
[S6] CudaVox · PyPI, https://pypi.org/project/CudaVox/, fetched 2026-10-27
[S7] PDF Real-time Voxelization for Complex Models - GitHub Pages, https://wo1fsea.github.io/files/About_NavMesh/P2_Real-time_Voxelization_for_Complex_Models.pdf, fetched 2026-10-29 (unofficial)
