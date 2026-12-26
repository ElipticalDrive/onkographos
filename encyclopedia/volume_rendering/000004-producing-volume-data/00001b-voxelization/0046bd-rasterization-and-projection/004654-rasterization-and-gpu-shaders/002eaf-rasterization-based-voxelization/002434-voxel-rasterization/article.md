# Voxel Rasterization

Also called: CUDA Voxel Rasterization, CUDA Volume Rasterization

## Overview
Voxel Rasterization is a GPU-accelerated method for converting a set of 3D primitives (typically Gaussians or triangle meshes) into a dense 3D voxel grid volume [S1, S6, unofficial]. It solves the problem of efficiently computing the occupancy, color, or density contribution of complex geometry within a discrete volumetric space by leveraging the parallelism of CUDA thread blocks [S1, S2, unofficial]. Unlike ray-marching approaches that traverse voxels per-camera, this method iterates over the voxel grid itself, assigning each thread block a tile of voxels and accumulating contributions from all relevant primitives [S1, S3, unofficial]. It differs from [3D Grid Rasterization](903-3d-grid-rasterization.md) by using a tile-based shared memory optimization for Gaussian splatting, and from [Conservative Voxelization](3247-conservative-voxelization.md) by relying on standard rasterization logic rather than boundary-expansion to guarantee coverage [S1, S6, unofficial].

## How it works
The method primarily refers to the CUDA kernel implementation for rasterizing 3D Gaussians into a voxel volume, though triangle mesh variants exist [S1, S6, unofficial]. The Gaussian variant is the most detailed in the sources and serves as the primary implementation reference [S1, S2, unofficial].

### Inputs and Outputs
**Inputs:**
*   `point_list`: `uint32*`, array of Gaussian IDs, bit-sorted by tile range [S1, unofficial].
*   `points_xyz_vol`: `float3*`, Gaussian centers in voxel space [S1, unofficial].
*   `conic_opacity`: `float*`, 7 floats per Gaussian: inverse conic matrix elements ($a, b, c, d, e, f$) and opacity ($opa$) [S1, unofficial].
*   `ranges`: `uint2*`, start and end indices in `point_list` for each tile [S1, unofficial].
*   `nVoxel_x, nVoxel_y, nVoxel_z`: Dimensions of the voxel grid [S1, unofficial].
*   `BLOCK3D_X, BLOCK3D_Y, BLOCK3D_Z`: Tile dimensions in voxels, defining the thread block size [S1, unofficial].
*   `CHANNELS`: Number of output channels (template parameter) [S1, unofficial].

**Outputs:**
*   `out_volume`: `float*`, accumulated color/density per voxel per channel. Layout: `out_volume[ch * nVoxel_x * nVoxel_y * nVoxel_z + voxel_id]` [S1, unofficial].
*   `n_contrib`: `uint32*`, count of contributing Gaussians per voxel [S1, unofficial].

### Data Structures
*   **Shared Memory (per block):**
    *   `collected_id[BLOCK3D_SIZE]`: `uint32` [S2, unofficial].
    *   `collected_xyz[BLOCK3D_SIZE]`: `float3` [S2, unofficial].
    *   `collected_conic_a` through `collected_conic_f` (`[BLOCK3D_SIZE]` each): `float` [S2, unofficial].
    *   `collected_o[BLOCK3D_SIZE]`: `float` (opacity) [S2, unofficial].
    *   `BLOCK3D_SIZE = BLOCK3D_X * BLOCK3D_Y * BLOCK3D_Z` [S1, unofficial].

### Algorithm Steps (Gaussian Variant)
1.  **Tile Identification:** The thread block identifies its tile using `block.group_index()`. Compute voxel bounds:
    $$voxel\_min = \{ block.group\_index().x \cdot BLOCK3D\_X, \dots \}$$
    $$voxel\_max = \{ \min(voxel\_min.x + BLOCK3D\_X, nVoxel\_x), \dots \}$$ [S1, unofficial].
2.  **Voxel Coordinate:** Each thread computes its specific voxel coordinate:
    $$voxel = voxel\_min + block.thread\_index()$$ [S1, unofficial].
3.  **Voxel ID:** Compute linear index:
    $$voxel\_id = nVoxel\_z \cdot nVoxel\_y \cdot voxel.x + nVoxel\_z \cdot voxel.y + voxel.z$$ [S1, unofficial].
4.  **Center Conversion:** Convert to float center for distance calculation:
    $$voxelf = \{ (float)voxel.x + 0.5f, \dots \}$$ [S1, unofficial].
5.  **Validity Check:** Determine if the voxel is inside the grid:
    $$inside = (voxel.x < nVoxel\_x) \land (voxel.y < nVoxel\_y) \land (voxel.z < nVoxel\_z)$$ [S1, unofficial].
6.  **Range Load:** Load the tile range from `ranges`:
    $$range = ranges[block.group\_index().z \cdot horizontal\_blocks2 \cdot horizontal\_blocks1 + \dots]$$ [S1, unofficial].
7.  **Batch Calculation:** Calculate the number of batches (rounds) needed to process all Gaussians in this tile:
    $$rounds = \lceil (range.y - range.x) / BLOCK3D\_SIZE \rceil$$ [S1, unofficial].
8.  **Initialization:** Initialize accumulator $C[CHANNELS] = \{0\}$, `contributor = 0`, `last_contributor = 0` [S1, unofficial].
9.  **Batch Loop:** Iterate $i$ from $0$ to $rounds-1$:
    *   **Sync Check:** Count threads marked `done`. If `num_done == BLOCK3D_SIZE`, break [S1, unofficial].
    *   **Fetch:** Calculate progress index: $progress = i \cdot BLOCK3D\_SIZE + block.thread\_rank()$. If $range.x + progress < range.y$, fetch Gaussian data from global memory (`point_list`, `points_xyz_vol`, `conic_opacity`) into shared memory buffers (`collected_xyz`, `collected_conic_*`, `collected_o`) [S1, S2, unofficial].
    *   **Sync:** Synchronize threads with `__syncthreads()` [S1, unofficial].
    *   **Process Batch:** Iterate $j$ from $0$ to $\min(BLOCK3D\_SIZE, toDo)-1$:
        *   If thread is `done`, skip [S2, unofficial].
        *   Increment `contributor` [S1, unofficial].
        *   Load Gaussian data: $xyz = collected\_xyz[j]$, distance $d = xyz - voxelf$, conic elements $a..f$, opacity $opa$ [S1, S2, unofficial].
        *   **Power Calculation:** Compute the Gaussian power at the voxel center:
            $$power = -0.5 (a d_x^2 + d d_y^2 + f d_z^2) - b d_x d_y - c d_x d_z - e d_y d_z$$ [S1, S2, unofficial].
        *   **Culling:** If $power > 0.0f$, continue (Gaussian is outside effective support) [S1, S2, unofficial].
        *   **Alpha Calculation:**
            $$alpha = opa \cdot e^{power}$$ [S1, S2, unofficial].
        *   **Noise Culling:** If $alpha < 10^{-6}$, continue [S1, S2, unofficial].
        *   **Accumulation:** For each channel $ch$:
            $$C[ch] += alpha$$ [S1, unofficial].
        *   Update `last_contributor = contributor` [S1, unofficial].
10. **Write Output:** If `inside`:
    *   Write contributor count: $n\_contrib[voxel\_id] = last\_contributor$ [S1, unofficial].
    *   Write volume: $out\_volume[ch \cdot nVoxel\_x \cdot nVoxel\_y \cdot nVoxel\_z + voxel\_id] = C[ch]$ for all channels [S1, unofficial].

### Triangle Mesh Variant
For triangle meshes, the method iterates over the surface of each triangle, calculating sample points and normals, and writing them into the voxel buffer [S6, unofficial].
1.  **Edge Sampling:** Calculate sampling count $c$ along the longest edge based on accuracy multiplier [S6, unofficial].
2.  **Interpolation:** Loop along edges to calculate points $x1, x2$ and normals $xn1, xn2$ [S6, unofficial].
3.  **Voxel Write:** Call `set_voxel(p)` for occupancy or `map_voxel(p, n)` for normal/color mapping [S6, unofficial].
4.  **Bit Packing:** In `set_voxel`, use bit manipulation to set occupancy bits in a packed array `voxel[ofs]` [S6, unofficial].

### Parameters
*   `BLOCK3D_X, BLOCK3D_Y, BLOCK3D_Z`: Tile dimensions. Typical values depend on GPU architecture, often $8 \times 8 \times 8$ or similar [S1, unofficial].
*   `accuracy`: Multiplier for sampling density in mesh variant. Default 2, increases to 3 if $vx < 1024$, 4 if $vx < 512$ [S6, unofficial].
*   `CHANNELS`: Template parameter for output channels [S1, unofficial].

### Edge Cases and Pitfalls
*   **Out-of-Bounds:** Threads outside the valid voxel range (`!inside`) are marked `done = true` but still participate in collective fetching to maintain synchronization [S1, unofficial].
*   **Precision:** Gaussians with positive power are skipped to avoid numerical noise from the exponential function [S1, unofficial].
*   **Boundary Checks:** Mesh variant requires explicit boundary checks (`px > vx-1`) to prevent out-of-bounds writes [S6, unofficial].

### Pseudocode (Gaussian Variant)

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# CUDA intrinsics simulated for Python-like pseudocode
def sync_threads():
    """Simulates __syncthreads()"""
    pass

done_threads = [False] * BLOCK3D_SIZE

def voxel_rasterization_cuda_kernel(
    ranges, point_list, points_xyz_vol, conic_opacity,
    out_volume, n_contrib,
    nVoxel_x, nVoxel_y, nVoxel_z,
    BLOCK3D_X, BLOCK3D_Y, BLOCK3D_Z, CHANNELS,
    thread_idx, block_idx
):
    BLOCK3D_SIZE = BLOCK3D_X * BLOCK3D_Y * BLOCK3D_Z
    thread_rank = thread_idx[0] + thread_idx[1] * BLOCK3D_X + thread_idx[2] * BLOCK3D_X * BLOCK3D_Y
    
    # 1. Tile Bounds
    voxel_min_x = block_idx[0] * BLOCK3D_X
    voxel_min_y = block_idx[1] * BLOCK3D_Y
    voxel_min_z = block_idx[2] * BLOCK3D_Z
    
    voxel_max_x = min(voxel_min_x + BLOCK3D_X, nVoxel_x)
    voxel_max_y = min(voxel_min_y + BLOCK3D_Y, nVoxel_y)
    voxel_max_z = min(voxel_min_z + BLOCK3D_Z, nVoxel_z)
    
    # 2. Current Voxel
    voxel_x = voxel_min_x + thread_idx[0]
    voxel_y = voxel_min_y + thread_idx[1]
    voxel_z = voxel_min_z + thread_idx[2]
    
    # 3. Voxel ID
    voxel_id = nVoxel_z * nVoxel_y * voxel_x + nVoxel_z * voxel_y + voxel_z
    
    # 4. Center
    voxelf_x = voxel_x + 0.5
    voxelf_y = voxel_y + 0.5
    voxelf_z = voxel_z + 0.5
    
    # 5. Validity
    inside = (voxel_x < nVoxel_x) and (voxel_y < nVoxel_y) and (voxel_z < nVoxel_z)
    done = not inside
    
    # 6. Range
    tile_id = block_idx[2] * (nVoxel_x // BLOCK3D_X) * (nVoxel_y // BLOCK3D_Y) + \
              block_idx[1] * (nVoxel_x // BLOCK3D_X) + block_idx[0]
    range_start = ranges[tile_id][0]
    range_end = ranges[tile_id][1]
    
    # 7. Rounds
    to_do = range_end - range_start
    rounds = (to_do + BLOCK3D_SIZE - 1) // BLOCK3D_SIZE
    
    # Shared memory allocation (simulated)
    collected_xyz = [None] * BLOCK3D_SIZE
    collected_conic_a = [None] * BLOCK3D_SIZE
    collected_conic_b = [None] * BLOCK3D_SIZE
    collected_conic_c = [None] * BLOCK3D_SIZE
    collected_conic_d = [None] * BLOCK3D_SIZE
    collected_conic_e = [None] * BLOCK3D_SIZE
    collected_conic_f = [None] * BLOCK3D_SIZE
    collected_o = [None] * BLOCK3D_SIZE
    
    accumulator = [0.0] * CHANNELS
    contributor = 0
    last_contributor = 0
    
    # 9. Batch Loop
    for i in range(rounds):
        # Sync check: count threads marked done
        num_done = sum(1 for t in range(BLOCK3D_SIZE) if done_threads[t])
        if num_done == BLOCK3D_SIZE:
            break
            
        # Fetch
        progress = i * BLOCK3D_SIZE + thread_rank
        if range_start + progress < range_end:
            coll_id = point_list[range_start + progress]
            collected_xyz[thread_rank] = points_xyz_vol[coll_id]
            base_idx = coll_id * 7
            collected_conic_a[thread_rank] = conic_opacity[base_idx]
            collected_conic_b[thread_rank] = conic_opacity[base_idx+1]
            collected_conic_c[thread_rank] = conic_opacity[base_idx+2]
            collected_conic_d[thread_rank] = conic_opacity[base_idx+3]
            collected_conic_e[thread_rank] = conic_opacity[base_idx+4]
            collected_conic_f[thread_rank] = conic_opacity[base_idx+5]
            collected_o[thread_rank] = conic_opacity[base_idx+6]
            
        # Sync: synchronize all threads in the block
        sync_threads()
        
        # Process Batch
        batch_size = min(BLOCK3D_SIZE, to_do)
        for j in range(batch_size):
            if done:
                continue
                
            contributor += 1
            
            xyz = collected_xyz[j]
            d_x = xyz[0] - voxelf_x
            d_y = xyz[1] - voxelf_y
            d_z = xyz[2] - voxelf_z
            
            a = collected_conic_a[j]
            b = collected_conic_b[j]
            c = collected_conic_c[j]
            d = collected_conic_d[j]
            e = collected_conic_e[j]
            f = collected_conic_f[j]
            opa = collected_o[j]
            
            # Power
            power = -0.5 * (a * d_x**2 + d * d_y**2 + f * d_z**2) - b * d_x * d_y - c * d_x * d_z - e * d_y * d_z
            
            if power > 0.0:
                continue
                
            alpha = opa * exp(power)
            
            if alpha < 0.000001:
                continue
                
            for ch in range(CHANNELS):
                accumulator[ch] += alpha
                
            last_contributor = contributor
            
    # 10. Write Output
    if inside:
        n_contrib[voxel_id] = last_contributor
        for ch in range(CHANNELS):
            out_volume[ch * nVoxel_x * nVoxel_y * nVoxel_z + voxel_id] = accumulator[ch]
```

## Subtopics

### [CUDA Voxelization](3491-cuda-voxelization.md)
A CUDA GPU implementation that launches a 3D grid of thread blocks to process voxels in parallel. It differs from the parent by utilizing a specific 3D block launch configuration and precomputed face bounds to optimize device-side computation.

### [Hybrid Voxelization Classification](3946-hybrid-voxelization-classification.md)
A GPU-accelerated method for voxelizing 3D CAD models using a nested two-level resolution structure. It distinguishes itself by maintaining a coarse Level1 grid and a finer Level2 grid for voxels containing surface geometry, enabling detailed normal estimation while managing memory. It builds on Voxel Rasterization by extending the output data structures to support hierarchical classification and normal accumulation.

### [CUDA Rasterizer](10772-cuda-rasterizer.md)
Provides custom forward and backward CUDA kernels for rasterization and interpolation, supporting full-image rendering and batched pixel-query modes. It enables differentiable rendering by computing gradients of the rasterization loss with respect to input vertex positions, propagating gradients from the volume space back to the mesh representation.

### [CUDA Sparse Voxel Rasterization Wrapper](10783-cuda-sparse-voxel-rasterization-wrapper.md)
A PyTorch autograd wrapper for a CUDA extension that rasterizes sparse voxels into image space, supporting differentiable rendering with depth, normal, and distortion outputs. It solves the problem of efficient, differentiable volume rendering for sparse voxel representations, which are not well-supported by modern autodiff libraries. Unlike dense voxelization methods, it operates on a sparse set of voxels, leveraging gradient sparsity to maintain performance. It builds on Voxel Rasterization by providing the high-level PyTorch interface and preprocessing logic required to feed data into the underlying CUDA kernel.

### [Direct Voxel Rasterization with Edge Fading](13471-direct-voxel-rasterization-with-edge-fading.md)
Renders 3D spheres into a voxel grid by iterating over axis-aligned bounding boxes, computing Euclidean distance to the sphere center, applying a linear edge fade, and blending colors using maximum blending. It differs from standard binary voxelization by introducing anti-aliased edges via intensity falloff, and from ray-marching volume rendering by using a direct, iterative rasterization approach that avoids complex traversal structures.

### [WebGL Voxelization via Triangle Splitting and Instancing](15405-webgl-voxelization-via-triangle-splitting-and-instancing.md)
A method to calculate the distance field of a mesh in real-time on WebGL by converting mesh triangles into small points (particles) that fit within voxels, using instancing to handle adjacent voxels and depth testing to simulate atomic minimum-distance updates. It sets itself apart from GPU-native voxelization methods by avoiding compute shaders and atomic operations, which are unavailable in WebGL, by instead leveraging the rasterization pipeline, instancing, and depth buffering. It builds on Voxel Rasterization.

### [Voxelizer Forward Pass](19519-voxelizer-forward-pass.md)
A CUDA-based voxelization and rendering pipeline that processes 3D Gaussians into a volume. It computes radii, generates tile/depth keys for sorting, identifies tile ranges, and renders the volume by blending Gaussians per tile.

### Raster Preprocessing
A preprocessing step that calculates the number of duplicates (likely for binning or occupancy) and generates a geometry buffer for rasterization [S8, unofficial]. It calls `_C.rasterize_preprocess` with image dimensions, camera parameters (tanfovx, tanfovy, cx, cy, w2c_matrix, c2w_matrix, near_plane), and voxel data (octree_paths, vox_centers, vox_lengths) [S8, unofficial]. If `return_buffer` is True, it returns both `n_duplicates` and `geomBuffer`; otherwise, it returns only `n_duplicates` [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot T)$, where $N$ is the number of Gaussians/primitives and $T$ is the number of tiles/voxels processed. Each primitive is fetched into shared memory once per tile it affects [S1, unofficial].
*   **Memory Complexity:** $O(V + N)$, where $V$ is the voxel grid size and $N$ is the number of primitives. Shared memory usage is $O(BLOCK3D\_SIZE)$ per block [S1, unofficial].
*   **Performance:** Highly optimized for dense voxel grids on NVIDIA GPUs using CUDA. Performance scales with the number of SMs and shared memory bandwidth [S1, unofficial].
*   **Strengths:** Parallel processing of voxels, efficient shared memory usage for Gaussian data, support for multiple output channels [S1, unofficial].
*   **Limitations:** Requires pre-sorting of Gaussians by tile range. Memory intensive for very large voxel grids or high-resolution scenes [S1, unofficial]. Not suitable for WebGL without significant adaptation (see WebGL variant) [S1, unofficial].

## Background
Voxel Rasterization is a technique used in modern differentiable rendering and volume reconstruction pipelines, particularly in the context of 3D Gaussian Splatting [S1, unofficial]. It was popularized by implementations such as R$^2$-Gaussian, which rectifies radiative Gaussian splatting for tomographic reconstruction [S1, unofficial].

## Sources
[S1] Ruyi-Zha/r2_gaussian, https://github.com/Ruyi-Zha/r2_gaussian, fetched 2026-10-26 (unofficial)
[S2] yuyouxixi/x2-gaussian, https://github.com/yuyouxixi/x2-gaussian, fetched 2026-10-26 (unofficial)
[S3] yulunwu0108/Perturbed-Gaussian-Ensemble, https://github.com/yulunwu0108/Perturbed-Gaussian-Ensemble, fetched 2026-10-26 (unofficial)
[S4] bw2012/UE4VoxelTerrain, https://github.com/bw2012/UE4VoxelTerrain, fetched 2026-10-26 (unofficial)
[S5] nustxujun/AfterHumanDeclined, https://github.com/nustxujun/AfterHumanDeclined, fetched 2026-10-26 (unofficial)
[S6] sp4cerat/OpenGL-Voxel-Splatting, https://github.com/sp4cerat/OpenGL-Voxel-Splatting, fetched 2026-10-27 (unofficial)
[S7] quantaji/o-voxel-gpu, https://github.com/quantaji/o-voxel-gpu, fetched 2026-10-29 (unofficial)
[S8] leonhardrobin/svraster-win10, https://github.com/leonhardrobin/svraster-win10, fetched 2026-10-27 (unofficial)
