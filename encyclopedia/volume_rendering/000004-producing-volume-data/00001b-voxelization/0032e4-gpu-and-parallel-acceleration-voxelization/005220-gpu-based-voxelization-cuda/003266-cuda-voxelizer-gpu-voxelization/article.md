# CUDA Voxelizer GPU Voxelization

Also called: CUDA Voxelizer

## Overview
CUDA Voxelizer is a GPU-accelerated method for converting polygon meshes into voxel grids, supporting both surface (faces) and solid (filled volume) voxelization [S3, S5, unofficial]. It implements the rasterization-based approach described by Schwarz and Seidel [S1, S4], optimized for high throughput using CUDA [S3, S5, unofficial]. Unlike CPU-based voxelizers, it leverages parallel atomic operations and persistent threads to handle large triangle counts efficiently [S1, S4]. It differs from [Hash-Table Voxelization (SYCL)](19773-hash-table-voxelization-sycl.md) by using a dense, bit-packed 3D grid rather than a sparse hash structure, and from [Sparse Voxel Octree Construction (Bottom-Up)](21329-sparse-voxel-octree-construction-bottom-up.md) by producing a uniform grid output directly [S3, unofficial].

## How it works
**Inputs:**
*   Indexed triangle set: Vertex buffer (float3 per vertex) and index buffer (uint32 per triangle) [S1, S4].
*   Grid size ($N$): Length of the cubical voxel grid (default 256) [S3, unofficial].
*   Solid flag: Boolean indicating whether to perform surface or solid voxelization [S3, unofficial].

**Outputs:**
*   Voxel grid: A 3D array of bits representing occupied voxels [S2, S3, unofficial].
*   Metadata: Bounding box and delta (voxel size) [S2, unofficial].

**Data Structures:**
1.  **Voxel Storage:** A bit-packed 1D array. A voxel at $(x, y, z)$ maps to index:
    $$ \text{index} = (x + y \cdot N) \cdot \lceil N/32 \rceil + \lfloor z/32 \rfloor $$
    The specific bit within the integer is $z \pmod{32}$ [S2, unofficial]. Each `uint32` stores 32 voxels along the Z-axis [S2, unofficial].
2.  **Voxel Info Struct:** Contains `bbox_mesh_cubed` (AABox<float3>), `gridsize` (uint3), `num_faces` (size_t), `delta`, and `inv_delta` [S3, unofficial].
3.  **Device Triangles:** Flat float array on GPU. Layout: 9 floats per triangle ($v_0.x, v_0.y, v_0.z, v_1.x, \dots, v_2.z$) [S3, unofficial]. Total size: $9 \cdot N_{\text{triangles}} \cdot 4$ bytes [S3, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Compute the bounding box of the input mesh [S3, unofficial].
    *   Pad the bounding box to form a cube (AABox) [S3, unofficial].
    *   Transform vertices to voxel space (divide by voxel size, subtract min) [S1].
    *   Initialize the voxel grid to zero [S1].

2.  **Kernel Launch Configuration:**
    *   Block size: 128 threads [S2, unofficial].
    *   Block count: $\lceil N_{\text{triangles}} / 128 \rceil$ [S2, unofficial].
    *   Launch `voxelize_kernel` with triangle data, voxel info, and grid pointers [S2, unofficial].

3.  **Per-Triangle Processing (Device Kernel):**
    *   Threads process triangles, employing persistent threads for varying workloads [S1, S4].
    *   Compute the triangle's bounding box in grid coordinates [S3, unofficial].
    *   Calculate the triangle normal $\mathbf{n}$ and edge vectors $\mathbf{e}_0, \mathbf{e}_1, \mathbf{e}_2$ [S3, unofficial].
    *   Determine plane constants $d_1, d_2$ for the depth test along the dominant axis [S3, unofficial].
    *   Iterate through voxels in the triangle's bounding box [S3, unofficial].
    *   **Depth Test:** For each voxel $p$, check if it lies within the triangle's depth range using:
        $$ (\mathbf{n} \cdot \mathbf{p} + d_1) \cdot (\mathbf{n} \cdot \mathbf{p} + d_2) > 0 $$
        If false, skip the voxel [S2, unofficial].
    *   **Projection Tests:** If inside depth range, perform 2D projection tests on the YZ and ZX planes (or XY depending on normal) to verify the point is inside the triangle's silhouette [S3, unofficial].
    *   **Atomic Set:** If the point passes all tests, set the corresponding bit in the voxel grid using atomic operations [S1].

4.  **Solid Voxelization (Optional):**
    *   If the solid flag is true, the algorithm fills the volume enclosed by the mesh [S3, unofficial].
    *   This typically involves ray casting or scan-line filling within the bounding box, ensuring watertight input [S3, unofficial].

5.  **Post-Processing (Optional):**
    *   Sort voxels using radix sort (e.g., CUDPP), processing only significant bits [S1, S4].
    *   Compaction using scan operations (e.g., chag::pp) [S1, S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def point_in_triangle_2d(p, v0, v1, v2):
    e0 = (v1[0]-v0[0], v1[1]-v0[1])
    e1 = (v2[0]-v1[0], v2[1]-v1[1])
    e2 = (v0[0]-v2[0], v0[1]-v2[1])
    v = (p[0]-v0[0], p[1]-v0[1])
    d00 = e0[0]**2 + e0[1]**2
    d01 = e0[0]*e1[0] + e0[1]*e1[1]
    d11 = e1[0]**2 + e1[1]**2
    d20 = e2[0]*e0[0] + e2[1]*e0[1]
    d21 = e2[0]*e1[0] + e2[1]*e1[1]
    denom = d00 * d11 - d01 * d01
    if denom == 0: return False
    inv = 1.0 / denom
    u = (d11 * d20 - d01 * d21) * inv
    v_val = (d00 * d21 - d01 * d20) * inv
    return u >= 0.0 and v_val >= 0.0 and u + v_val <= 1.0

def voxelize_kernel(vertices, triangles, num_triangles, gridsize, delta, voxel_grid):
    block_size = 128
    block_num = (num_triangles + block_size - 1) // block_size
    for b in range(block_num):
        for t in range(block_size):
            tri_idx = b * block_size + t
            if tri_idx >= num_triangles:
                break
            v0_idx, v1_idx, v2_idx = triangles[tri_idx*3], triangles[tri_idx*3+1], triangles[tri_idx*3+2]
            v0 = (vertices[v0_idx*3], vertices[v0_idx*3+1], vertices[v0_idx*3+2])
            v1 = (vertices[v1_idx*3], vertices[v1_idx*3+1], vertices[v1_idx*3+2])
            v2 = (vertices[v2_idx*3], vertices[v2_idx*3+1], vertices[v2_idx*3+2])

            e0 = (v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2])
            e1 = (v2[0]-v1[0], v2[1]-v1[1], v2[2]-v1[2])
            e2 = (v0[0]-v2[0], v0[1]-v2[1], v0[2]-v2[2])
            n = cross(e0, e1)
            n_len = math.sqrt(n[0]**2 + n[1]**2 + n[2]**2)
            n = (n[0]/n_len, n[1]/n_len, n[2]/n_len)

            min_v = (min(v0[0], v1[0], v2[0]), min(v0[1], v1[1], v2[1]), min(v0[2], v1[2], v2[2]))
            max_v = (max(v0[0], v1[0], v2[0]), max(v0[1], v1[1], v2[1]), max(v0[2], v1[2], v2[2]))
            bbox_min = (max(0, int(math.floor(min_v[0]/delta[0]))), max(0, int(math.floor(min_v[1]/delta[1]))), max(0, int(math.floor(min_v[2]/delta[2]))))
            bbox_max = (min(gridsize[0]-1, int(math.ceil(max_v[0]/delta[0]))), min(gridsize[1]-1, int(math.ceil(max_v[1]/delta[1]))), min(gridsize[2]-1, int(math.ceil(max_v[2]/delta[2]))))

            p_min = (bbox_min[0]*delta[0], bbox_min[1]*delta[1], bbox_min[2]*delta[2])
            p_max = (bbox_max[0]*delta[0], bbox_max[1]*delta[1], bbox_max[2]*delta[2])
            d1 = dot(n, (p_min[0]-v0[0], p_min[1]-v0[1], p_min[2]-v0[2]))
            d2 = dot(n, (p_max[0]-v0[0], p_max[1]-v0[1], p_max[2]-v0[2]))

            for z in range(bbox_min[2], bbox_max[2]+1):
                for y in range(bbox_min[1], bbox_max[1]+1):
                    for x in range(bbox_min[0], bbox_max[0]+1):
                        p = (x*delta[0], y*delta[1], z*delta[2])
                        n_dot_p = dot(n, p)
                        if (n_dot_p + d1) * (n_dot_p + d2) <= 0:
                            continue
                        if not point_in_triangle_2d((p[1], p[2]), (v0[1], v0[2]), (v1[1], v1[2]), (v2[1], v2[2])):
                            continue
                        if not point_in_triangle_2d((p[2], p[0]), (v0[2], v0[0]), (v1[2], v1[0]), (v2[2], v2[0])):
                            continue
                        grid_idx = (x + y * gridsize[0]) * ((gridsize[2] + 31) // 32) + (z // 32)
                        bit = z % 32
                        voxel_grid[grid_idx] |= (1 << bit)
```

**Parameters:**
*   `epsilon`: Floating-point constant for error checking, value 0.00001 [S2, unofficial].
*   `gridsize`: Default 256 [S3, unofficial].
*   `block_size`: 128 [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Atomic Contention:** Conservative voxelization requires setting a voxel by all overlapping triangles, causing conflicting atomic writes. On older hardware (GT200), this dominates runtime [S1, S4]. Mitigation: Use warp-stride access to triangles to spread atomic targets [S1, S4].
*   **Bit Manipulation:** When setting a range of bits, special care is needed for the last integer. If `bit_end` is 31, use `-1 << bit_begin`. Otherwise, use `(1 << (bit_end + 1)) - (1 << bit_begin)` [S2, unofficial].
*   **Degenerate Triangles:** If start and end coordinates match on an axis, handle bit setting along the Z-axis or other axes accordingly [S2, unofficial].
*   **Hardware Requirements:** Requires CUDA-compatible GPU with Compute Capability 2.0 or higher (Fermi or better) [S3, S5, unofficial].

## Subtopics

### [Parallel CPU/GPU Voxelization](7027-parallel-cpu-gpu-voxelization.md)
Hybrid approach distributing tetrahedral mesh voxelization between CPU (OpenMP) and GPU (CUDA) to handle high-density meshes, addressing the bottleneck of iterating over tetrahedra.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of triangles and the volume of the bounding box [S1, S4].
*   **Memory Complexity:** $O(N^3)$ for the voxel grid, where $N$ is the grid size [S3, unofficial].
*   **Performance:** On a GTX 1060 with the Stanford Bunny Model (70k triangles), including GPU memory transfers:
    *   128³: 4.2 ms [S5, unofficial]
    *   256³: 6.2 ms [S5, unofficial]
    *   512³: 13.4 ms [S5, unofficial]
    *   1024³: 38.6 ms [S5, unofficial]
    *   Note: Other benchmarks on GTX 1050 Ti show faster times (e.g., 0.6 ms for 256³) without transfer overhead [S3, unofficial].
*   **Strengths:** High throughput for real-time applications; supports both surface and solid voxelization [S3, S5, unofficial].
*   **Limitations:** Dense grid memory usage; atomic contention on older GPUs; requires watertight mesh for solid voxelization [S1][S3, unofficial][S4].
*   **When to use:** Real-time voxelization of polygon meshes; when a dense uniform grid is required [S5, unofficial].
*   **When not to use:** Sparse scenes (use [Hash-Table Voxelization (SYCL)](19773-hash-table-voxelization-sycl.md)); non-polygonal inputs (use [Parallel CPU/GPU Voxelization](7027-parallel-cpu-gpu-voxelization.md) for tetrahedral meshes) [S1].

## Background
The method is based on "Fast Parallel Surface and Solid Voxelization on GPUs" by M. Schwarz and H.P. Seidel (2010) [S1][S3, unofficial][S4]. It was implemented as part of the `cuda_voxelizer` project by Jeroen Baert, which also incorporated Morton ordering techniques from the author's 2013 HPG paper on Sparse Voxel Octrees [S3, S5, unofficial]. The implementation utilizes parallel primitives from CUDPP and chag::pp [S1, S4].

## Sources
[S1] Fast parallel surface and solid voxelization on GPUs, https://doi.org/10.1145/1882261.1866201, fetched 2026-11-03
[S2] hpsoar/voxelizer, https://github.com/hpsoar/voxelizer, fetched 2026-10-26 (unofficial)
[S3] GitHub - Forceflow/cuda_voxelizer: CUDA Voxelizer to convert polygon ..., https://github.com/Forceflow/cuda_voxelizer, fetched 2026-10-27 (unofficial)
[S4] PDF Fast Parallel Surface and Solid Voxelization on GPUs, https://www.michael-schwarz.com/research/publ/files/vox-siga10.pdf, fetched 2026-10-27
[S5] CUDA Voxelizer v0.1 - Jeroen Baert's Blog, https://www.forceflow.be/2016/10/02/cuda-voxelizer-v0-1/, fetched 2026-10-30 (unofficial)
