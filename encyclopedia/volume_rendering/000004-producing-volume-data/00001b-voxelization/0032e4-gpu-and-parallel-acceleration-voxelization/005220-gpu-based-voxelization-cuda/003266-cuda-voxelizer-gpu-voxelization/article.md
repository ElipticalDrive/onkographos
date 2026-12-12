# CUDA Voxelizer GPU Voxelization

Also called: CUDA Voxelizer

## Overview
CUDA Voxelizer is a GPU-accelerated method for converting polygon meshes into voxel grids, supporting both surface (faces) and solid (filled volume) voxelization [S3, S5, unofficial]. It implements the parallel rasterization techniques described by Schwarz and Seidel [S1, S4], optimized for real-time performance [S3, S5, unofficial]. Unlike CPU-based approaches, it leverages CUDA parallelism to process triangles concurrently, using atomic operations to resolve overlaps in a bit-packed voxel grid [S1, S4]. It is distinct from sparse construction methods like [Sparse Voxel Octree Construction (Bottom-Up)](21329-sparse-voxel-octree-construction-bottom-up.md) by producing a dense or semi-dense grid directly [G].

## How it works
**Inputs and Outputs:**
*   **Input:** An indexed triangle set (vertex buffer and index buffer) [S1, S4].
*   **Output:** A voxel grid. Default output is `.binvox` format or a morton-ordered grid [S5, unofficial]. The internal representation is a bit-packed 3D array [S2, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D grid of size $N \times N \times N$ (where $N$ is `gridsize`) [S3, unofficial]. Voxels are stored in a bit-packed format where each 32-bit integer stores 32 voxels along the Z-axis [S2, unofficial].
    *   **Layout:** The coordinate mapping is $(x, y, z) \rightarrow (x + y \cdot N) \cdot (N // 32) + z // 32$, where $z \% 32$ is the bit index within the integer [S2, unofficial].
    *   **Size:** $\lceil N^3 / 32 \rceil \times 4$ bytes [S3, unofficial].
*   **Triangle Data:** A flat array of floats on the GPU. Layout is 9 floats per triangle (3 vertices $\times$ 3 coordinates) [S3, unofficial]. Total size: $9 \cdot N_{\text{triangles}} \cdot 4$ bytes [S3, unofficial].
*   **Bounding Boxes:**
    *   **Mesh Bounding Box:** A cubical bounding box (`AABox<float3>`) enclosing the mesh, padded to be a cube [S3, unofficial].
    *   **Triangle Bounding Boxes:** Pre-computed bounding boxes for each triangle in voxel space [S2, unofficial].
*   **Voxinfo Struct:** Passed to kernels. Contains:
    *   `bbox_mesh_cubed`: The cubical bounding box of the mesh [S3, unofficial].
    *   `gridsize`: The dimension of the voxel grid ($N$) [S3, unofficial].
    *   `num_faces`: The number of triangles [S3, unofficial].
    *   `delta`: The size of one voxel [S3, unofficial].
    *   `inv_delta`: The inverse of the voxel size [S3, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Compute the bounding box of the input mesh [S3, unofficial].
    *   Pad the bounding box to form a cube (`bbox_mesh_cubed`) [S3, unofficial].
    *   Calculate voxel grid dimensions (`gridsize`) based on the bounding box size and desired resolution [S3, unofficial].
    *   Allocate the voxel table (`vtable`) in unified memory [S3, unofficial].
    *   Transform vertices to voxel space [S1].

2.  **Kernel Launch Configuration:**
    *   Block size: 128 threads [S2, unofficial].
    *   Block number: $\lceil N_{\text{triangles}} / 128 \rceil$ [S2, unofficial].
    *   Launch `voxelize_kernel` with these parameters [S2, unofficial].

3.  **Voxelization Kernel (Per Triangle):**
    *   Each thread processes one triangle [S2, unofficial].
    *   **Bounding Box Culling:** Determine the integer bounding box of the triangle in voxel space. Clamp to grid bounds [S3, unofficial].
    *   **Plane Test (Depth):**
        *   Compute the triangle normal $\mathbf{n}$ and edge vectors $\mathbf{e}_0, \mathbf{e}_1, \mathbf{e}_2$ [S3, unofficial].
        *   Compute plane constants $d_1$ and $d_2$ for the depth range [S3, unofficial].
        *   Iterate through Z coordinates within the triangle's bounding box [S2, unofficial].
        *   For each Z, evaluate $(\mathbf{n} \cdot \mathbf{p} + d_1)(\mathbf{n} \cdot \mathbf{p} + d_2) > 0$ to skip voxels outside the triangle's depth range [S2, unofficial].
    *   **Projection Tests:**
        *   For voxels passing the depth test, perform projection tests on the YZ and ZX planes [S2, unofficial].
        *   Compute edge normals for the projection plane (e.g., for XY projection, $\mathbf{n}_{xy\_e0} = (-e_{0y}, e_{0x})$) [S3, unofficial].
        *   Flip edge normals if the triangle normal's perpendicular component has the opposite sign to ensure consistent winding [S3, unofficial].
        *   Compute edge constants $d_{e0}, d_{e1}, d_{e2}$ using the max function to handle positive/negative directions [S3, unofficial].
        *   Check if the voxel center satisfies the projection tests for all three edges [S3, unofficial].
    *   **Bit Setting:**
        *   If the voxel is inside the triangle, set the corresponding bit in the `vtable` [S2, unofficial].
        *   **Bit Manipulation:** To set a range of bits from `bit_begin` to `bit_end` in an integer:
            *   If `bit_end == 31`: `val |= (-1 << bit_begin)` [S2, unofficial].
            *   Otherwise: `val |= ((1 << (bit_end + 1)) - (1 << bit_begin))` [S2, unofficial].
        *   Use atomic operations to update the voxel grid, as multiple triangles may overlap the same voxel [S1, S4].

4.  **Post-Processing (Optional):**
    *   If solid voxelization is requested, the mesh must be watertight [S3, unofficial].
    *   The output can be sorted using radix sort (e.g., CUDPP) if a morton-ordered grid is required [S1, S4].
    *   Scan and compaction can be performed using `chag::pp` [S1, S4].

**Parameters:**
*   `gridsize`: Length of the cubical voxel grid. Default: 256 [S3, unofficial].
*   `epsilon`: Floating-point constant for error checking. Value: 0.00001 [S2, unofficial].
*   `solidVoxelization`: Boolean flag. If true, performs solid voxelization [S3, unofficial].
*   `stride`: Used to mitigate atomic contention by making warps access triangles with a stride [S1, S4].

**Edge Cases and Pitfalls:**
*   **Atomic Contention:** Atomic operations are expensive on older hardware (GT200) and can dominate runtime if multiple threads update the same memory location [S1, S4]. Mitigation: Use persistent threads and stride-based triangle access [S1, S4]. Newer GPUs (GF100+) offer improved atomic performance [S1, S4].
*   **Degenerate Triangles:** Handle cases where start and end coordinates match on one or more axes by setting bits along the remaining axis [S2, unofficial].
*   **Conservative Voxelization:** Requires setting a voxel if *any* part of the triangle overlaps it, not just the center. Unlike conventional rasterization which uses fixed-function ROP units, this method relies on atomic memory operations to set bits [S1].
*   **Hardware Requirements:** CUDA-compatible video card with Compute Capability 2.0 or higher (Nvidia Fermi or better) [S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def cross(v1, v2):
    return [
        v1[1] * v2[2] - v1[2] * v2[1],
        v1[2] * v2[0] - v1[0] * v2[2],
        v1[0] * v2[1] - v1[1] * v2[0]
    ]

def normalize(v):
    mag = math.sqrt(sum(x * x for x in v))
    return [x / mag for x in v]

def clamp(val, min_val, max_val):
    return max(min_val, min(max_val, val))

def is_inside_projection(point, triangle, axis, unit):
    # Computes projection test for a specific axis (0=X, 1=Y, 2=Z)
    # Based on Schwarz & Seidel [S3, unofficial]
    v0, v1, v2 = triangle
    e0 = [v1[i] - v0[i] for i in range(3)]
    e1 = [v2[i] - v1[i] for i in range(3)]
    e2 = [v0[i] - v2[i] for i in range(3)]
    n = normalize(cross(e0, e1))

    # Select perpendicular axes for projection
    p_axes = [(axis + 1) % 3, (axis + 2) % 3]
    n_e0 = [-e0[p_axes[1]], e0[p_axes[0]]]
    n_e1 = [-e1[p_axes[1]], e1[p_axes[0]]]
    n_e2 = [-e2[p_axes[1]], e2[p_axes[0]]]

    # Flip normals based on triangle normal's perpendicular component
    if n[axis] < 0.0:
        n_e0 = [-x for x in n_e0]
        n_e1 = [-x for x in n_e1]
        n_e2 = [-x for x in n_e2]

    # Compute edge constants
    def compute_d(n_e, v):
        return -dot(n_e, [v[p_axes[0]], v[p_axes[1]]]) + \
               max(0.0, unit[p_axes[0]] * n_e[0]) + max(0.0, unit[p_axes[1]] * n_e[1])

    d0 = compute_d(n_e0, v0)
    d1 = compute_d(n_e1, v1)
    d2 = compute_d(n_e2, v2)

    # Check point against all three edges
    p_proj = [point[p_axes[0]], point[p_axes[1]]]
    return (dot(n_e0, p_proj) + d0 >= 0.0) and \
           (dot(n_e1, p_proj) + d1 >= 0.0) and \
           (dot(n_e2, p_proj) + d2 >= 0.0)

def voxelize_kernel(vertices, triangles, num_triangles, tri_bbox0, tri_bbox1,
                    grid, delta, inv_delta, grid_size, stride):
    # Each thread processes one triangle
    tri_idx = (blockIdx.x * blockDim.x + threadIdx.x) * stride % num_triangles
    if tri_idx >= num_triangles:
        return

    v0 = vertices[triangles[tri_idx * 3] * 3 : (triangles[tri_idx * 3] + 1) * 3]
    v1 = vertices[triangles[tri_idx * 3 + 1] * 3 : (triangles[tri_idx * 3 + 1] + 1) * 3]
    v2 = vertices[triangles[tri_idx * 3 + 2] * 3 : (triangles[tri_idx * 3 + 2] + 1) * 3]

    e0 = [v1[i] - v0[i] for i in range(3)]
    e1 = [v2[i] - v1[i] for i in range(3)]
    e2 = [v0[i] - v2[i] for i in range(3)]
    n = normalize(cross(e0, e1))

    min_v = [min(v0[i], v1[i], v2[i]) for i in range(3)]
    max_v = [max(v0[i], v1[i], v2[i]) for i in range(3)]

    grid_min = [0, 0, 0]
    grid_max = [grid_size - 1, grid_size - 1, grid_size - 1]

    bbox_min = [clamp(math.floor(min_v[i] * inv_delta[i]), grid_min[i], grid_max[i]) for i in range(3)]
    bbox_max = [clamp(math.ceil(max_v[i] * inv_delta[i]), grid_min[i], grid_max[i]) for i in range(3)]

    c = [0.0, 0.0, 0.0]
    if n[0] > 0.0: c[0] = delta[0]
    if n[1] > 0.0: c[1] = delta[1]
    if n[2] > 0.0: c[2] = delta[2]

    d1 = dot(n, [c[i] - v0[i] for i in range(3)])
    d2 = dot(n, [delta[i] - c[i] - v0[i] for i in range(3)])

    for z in range(bbox_min[2], bbox_max[2] + 1):
        z_pos = (z + 0.5) * delta[2]
        n_dot_p_z = n[2] * z_pos
        if (n_dot_p_z + d1) * (n_dot_p_z + d2) <= 0.0:
            continue

        for y in range(bbox_min[1], bbox_max[1] + 1):
            y_pos = (y + 0.5) * delta[1]
            for x in range(bbox_min[0], bbox_max[0] + 1):
                x_pos = (x + 0.5) * delta[0]
                p = [x_pos, y_pos, z_pos]

                # Check projection on YZ (axis 0) and ZX (axis 1) planes [S2, unofficial]
                if is_inside_projection(p, [v0, v1, v2], 0, delta) and \
                   is_inside_projection(p, [v0, v1, v2], 1, delta):
                    voxel_idx = (x + y * grid_size) * (grid_size // 32) + z // 32
                    bit_idx = z % 32
                    # In CUDA, this is an atomicOr operation [S1, S4]
                    grid[voxel_idx] |= (1 << bit_idx)
```

## Subtopics

### [Parallel CPU/GPU Voxelization](7027-parallel-cpu-gpu-voxelization.md)
Accelerates tetrahedral mesh voxelization by distributing work between CPU (OpenMP) and GPU (CUDA). Chosen for high-density meshes where hybrid throughput outweighs memory transfer overhead.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of triangles and the volume of the bounding box in voxels. The kernel launch overhead is constant [G].
*   **Memory Complexity:** $O(N^3)$ for the voxel grid, where $N$ is `gridsize`. Triangle data is $O(T)$ where $T$ is the number of triangles [S3, unofficial].
*   **Performance:** On a GTX 1060 for the Stanford Bunny Model (70k triangles), including GPU memory transfers:
    *   $128^3$: 4.2 ms [S5, unofficial]
    *   $256^3$: 6.2 ms [S5, unofficial]
    *   $512^3$: 13.4 ms [S5, unofficial]
    *   $1024^3$: 38.6 ms [S5, unofficial]
    *   Note: Other benchmarks on GTX 1050 Ti show faster times (e.g., 0.6 ms for $256^3$ without I/O) [S3, unofficial].
*   **Strengths:** High performance for real-time applications; supports both surface and solid voxelization; bit-packed storage is memory efficient [S3, S5, unofficial].
*   **Limitations:** Atomic contention can degrade performance on older GPUs; requires watertight mesh for solid voxelization; dense grid storage may be inefficient for sparse scenes compared to octree methods [S1, S4][S5, unofficial].
*   **When to use:** Real-time voxelization of polygon meshes; when dense grid output is required [S5, unofficial].
*   **When not to use:** Sparse scenes where memory efficiency is critical (use [Sparse Voxel Octree Construction (Bottom-Up)](21329-sparse-voxel-octree-construction-bottom-up.md)); non-watertight meshes for solid voxelization [S3, unofficial].

## Background
The method is an implementation of the algorithm described in "Fast Parallel Surface and Solid Voxelization on GPU's" by M. Schwarz and H.P. Seidel (2010) [S1, S4]. The specific CUDA implementation, known as CUDA Voxelizer, was developed by Jeroen Baert and released in 2016 [S3, S5, unofficial]. It builds on the parallel rasterization techniques from the 2010 paper and incorporates morton ordering from Baert's 2013 HPG paper on sparse voxel octrees [S3, S5, unofficial]. It is designed for use as a per-frame voxelization step in real-time applications [S3, S5, unofficial].

## Sources
[S1] Fast parallel surface and solid voxelization on GPUs, https://doi.org/10.1145/1882261.1866201, fetched 2026-11-03
[S2] hpsoar/voxelizer, https://github.com/hpsoar/voxelizer, fetched 2026-10-26 (unofficial)
[S3] GitHub - Forceflow/cuda_voxelizer: CUDA Voxelizer to convert polygon ..., https://github.com/Forceflow/cuda_voxelizer, fetched 2026-10-27 (unofficial)
[S4] PDF Fast Parallel Surface and Solid Voxelization on GPUs, https://www.michael-schwarz.com/research/publ/files/vox-siga10.pdf, fetched 2026-10-27
[S5] CUDA Voxelizer v0.1 - Jeroen Baert's Blog, https://www.forceflow.be/2016/10/02/cuda-voxelizer-v0-1/, fetched 2026-10-30 (unofficial)
