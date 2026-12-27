# CUDA Voxelization

Also called: CUDA Voxel Generation Batch, CUDA Voxel Rasterization, CUDAVoxelizer

## Overview

CUDA Voxelization is a GPU-accelerated algorithm that converts triangle meshes into a 3D grid of voxels using CUDA kernels [S2, unofficial]. It solves the problem of efficiently rasterizing complex geometry into volumetric data for downstream rendering or export [S2, unofficial]. It differs from its siblings by launching a 3D grid of thread blocks to process voxels in parallel and by precomputing per-face voxel bounds on the host to reduce repeated min/max calculations on the device [S1, unofficial].

## How it works

**Inputs and Outputs**
*   **Inputs**:
    *   `verts`: Device pointer to `float3` array of size `mesh.num_vertices` [S1, unofficial].
    *   `faces`: Device pointer to `int3` array of size `mesh.num_faces` [S1, unofficial].
    *   `face_bounds`: Device pointer to `VoxelBounds` array of size `mesh.num_faces`, containing precomputed per-face voxel bounds [S1, unofficial].
    *   `res`: Integer resolution of the output grid [S1, unofficial].
    *   `voxelizationDimensions`: `uvec3` defining the output grid dimensions (x, y, z) [S2, unofficial].
    *   `numSamples`: Number of random samples per face, fixed at 1024 [S2, unofficial].
*   **Outputs**:
    *   `grid`: Device pointer to `unsigned int` array of size $res^3$ (or `voxelizationDimensions.x * voxelizationDimensions.y * voxelizationDimensions.z`) [S1, S2, unofficial].
    *   `translationBuffer`: Array of `vec3` representing positions of occupied voxels [S2, unofficial].
    *   `occupiedVoxels`: Counter for non-empty voxels [S2, unofficial].

**Data Structures**
*   `VoxelBounds`: Structure containing axis-aligned bounding box (AABB) bounds for a face, used to cull faces that do not intersect the voxel grid [S1, unofficial].
*   `AABBGPU`: GPU-side AABB structure containing global bounds and voxelization dimensions, copied to CUDA constant memory `c_aabb` [S2, unofficial].
*   `noise`: Array of `vec2` containing random uniform values for sampling, size `numSamples` [S2, unofficial].

**Steps**
1.  **Host Initialization**:
    *   Allocate device memory for `verts_d`, `faces_d`, `bounds_d`, and `grid_d` using `cudaMalloc` [S1, unofficial].
    *   Copy host data to device using `cudaMemcpy` with `cudaMemcpyHostToDevice` [S1, unofficial].
    *   Zero the output grid `grid_d` using `cudaMemset` [S1, unofficial].
    *   *Pitfall*: If any allocation fails, free all resources (device memory, host memory, CUDA events) and return error code 1 [S1, unofficial].

2.  **Kernel Launch (Basic Variant)**:
    *   Calculate grid dimensions: `gridDim3 = dim3((res + 7) / 8, (res + 7) / 8, (res + 7) / 8)` [S1, unofficial].
    *   Launch kernel: `voxelize_kernel<<<gridDim3, blockDim3>>>(verts_d, faces_d, bounds_d, mesh.num_faces, grid_d, opt.res)` [S1, unofficial].
    *   Default block size: `dim3 blockDim3(8, 8, 8)` (512 threads per block) [S1, unofficial].

3.  **Kernel Launch (Multi-Component Variant)**:
    *   Calculate total vertices and indices across all components [S2, unofficial].
    *   Allocate global GPU buffers for vertices and indices [S2, unofficial].
    *   Create one CUDA stream per component for asynchronous transfer and execution [S2, unofficial].
    *   For each component:
        *   Copy vertices and indices to global buffers at current offsets [S2, unofficial].
        *   Launch `voxelizeComponent` kernel with `numFaces * numSamples` blocks and `numThreadsBlock` (512) threads per block on the component's stream [S2, unofficial].
        *   Update offsets by adding component size [S2, unofficial].
    *   Copy `voxelizationDimensions` to constant memory `c_gridDimensions` [S2, unofficial].
    *   Copy `AABBGPU` to constant memory `c_aabb` [S2, unofficial].
    *   Fill `noise` buffer with random uniform values using `RandomUtilities::getUniformRandom()` [S2, unofficial].

4.  **Post-Processing**:
    *   Launch `countOccupiedVoxels` kernel to count non-zero entries in the voxel grid [S2, unofficial].
    *   Download `occupiedVoxels` count to host [S2, unofficial].
    *   Allocate `translationBuffer` based on `occupiedVoxels` [S2, unofficial].
    *   Launch `generateVoxelTranslation` kernel to compute translations for occupied voxels [S2, unofficial].
    *   Download translations to host [S2, unofficial].

5.  **Result Retrieval**:
    *   Copy `grid_d` to host `grid_h32` using `cudaMemcpy` [S1, unofficial].
    *   Convert to binary: `grid.data[i] = grid_h32[i] != 0U ? 1U : 0U` [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cuda_voxelize(mesh, res):
    # 1. Allocate device memory
    verts_d = cuda_malloc(mesh.num_vertices * 12)  # sizeof(float3)
    faces_d = cuda_malloc(mesh.num_faces * 12)     # sizeof(int3)
    bounds_d = cuda_malloc(mesh.num_faces * 16)    # sizeof(VoxelBounds)
    grid_d = cuda_malloc(res**3 * 4)               # sizeof(unsigned int)
    
    # 2. Copy data to device
    cuda_memcpy(verts_d, mesh.verts, cudaMemcpyHostToDevice)
    cuda_memcpy(faces_d, mesh.faces, cudaMemcpyHostToDevice)
    cuda_memcpy(bounds_d, mesh.face_bounds, cudaMemcpyHostToDevice)
    
    # 3. Zero grid
    cuda_memset(grid_d, 0, res**3 * 4)
    
    # 4. Configure kernel launch parameters
    block_dim = (8, 8, 8)
    grid_dim = ((res + 7) // 8, (res + 7) // 8, (res + 7) // 8)
    
    # 5. Launch kernel (simulated CUDA launch)
    launch_kernel(voxelize_kernel, grid_dim, block_dim, 
                  verts_d, faces_d, bounds_d, mesh.num_faces, grid_d, res)
    
    # 6. Synchronize and copy back
    cuda_device_synchronize()
    grid_h = cuda_malloc_host(res**3 * 4)
    cuda_memcpy(grid_h, grid_d, res**3 * 4, cudaMemcpyDeviceToHost)
    
    # 7. Convert to binary
    grid_binary = [1 if grid_h[i] != 0 else 0 for i in range(res**3)]
    
    # 8. Cleanup
    cuda_free(verts_d)
    cuda_free(faces_d)
    cuda_free(bounds_d)
    cuda_free(grid_d)
    cuda_free_host(grid_h)
    
    return grid_binary
```

**Parameters**
*   `res`: Grid resolution (e.g., 32, 64, 128) [S1, unofficial].
*   `block_size`: Number of threads per block. Default 512 (8x8x8). Tested values: 64, 128, 256 [S1, unofficial].
*   `numSamples`: Random samples per face. Fixed at 1024 [S2, unofficial].
*   `numThreadsBlock`: Threads per block. Fixed at 512 [S2, unofficial].

**Edge Cases and Pitfalls**
*   **Memory Allocation Failure**: If `cudaMalloc` or `malloc` fails, the implementation must free all allocated resources (device memory, host memory, CUDA events) and return an error code [S1, unofficial].
*   **Precision**: The method uses `float3` for vertices and `unsigned int` for the grid. Ensure consistent data types between host and device [S1, unofficial].
*   **Boundary Conditions**: The grid dimensions are calculated using ceiling division `(res + 7) / 8` to ensure full coverage of the resolution space [S1, unofficial].

## Subtopics

### [GPU Voxelization with Shared Memory Cache and Global Memory Fallback](3567-gpu-voxelization-with-shared-memory-cache-and-global-memory-.md)
A CUDA kernel that maps 3D LiDAR points to a voxel grid by aggregating attributes into a block-level shared memory cache, falling back to atomic operations on global memory for cache collisions. It builds on CUDA Voxelization by reducing global memory contention for spatially clustered points through a fixed-size per-block cache, while gracefully handling hash collisions that pure shared-memory approaches cannot.

### [Hash-Based Voxelization](24714-hash-based-voxelization.md)
Hash-Based Voxelization is a CUDA-accelerated algorithm that converts sparse 3D point clouds into a compact voxel grid by mapping 3D coordinates to 1D voxel IDs via a hash table, followed by parallel feature aggregation. It differs from direct grid indexing by avoiding full 3D array allocation, making it suitable for sparse scenes in 3D object detection pipelines.

## Operating characteristics

*   **Time Complexity**: Linear with respect to the number of faces and the volume of the voxel grid ($O(N_{faces} + V_{grid})$) [S1, unofficial].
*   **Memory Complexity**: $O(V_{grid})$ for the output grid, plus $O(N_{vertices} + N_{faces})$ for input data [S1, unofficial].
*   **Performance**: Benchmarked on NVIDIA T4 GPU using Google Colab [S1, unofficial]. Resolutions tested: 32, 64, 128 [S1, unofficial]. Block sizes tested: 64, 128, 256 [S1, unofficial].
*   **Strengths**: High parallelism for large meshes; precomputed bounds reduce per-face computation overhead [S1, unofficial].
*   **Limitations**: Requires precomputation of face bounds on the host; fixed block size in some implementations may not be optimal for all hardware [S1, S2, unofficial].
*   **When to Use**: When converting dense triangle meshes to voxel grids for rendering or export on GPU-accelerated systems [S2, unofficial].
*   **When Not to Use**: For sparse point clouds where hash-based methods are more memory-efficient [S1, unofficial].

## Background

*   **Origin**: The method is implemented in the `Parallel-Project` repository by simenzzz [S1, unofficial] and the `CUDAVoxelizer` repository by EMinsight [S2, unofficial].
*   **History**: Developed as part of parallel computing projects to accelerate voxelization tasks using CUDA [S1, S2, unofficial].
*   **Usage**: Used in benchmarking studies comparing CPU and GPU backends for voxelization [S1, unofficial].

## Sources

[S1] simenzzz/Parallel-Project, https://github.com/simenzzz/Parallel-Project, fetched 2026-10-26 (unofficial)
[S2] EMinsight/CUDAVoxelizer, https://github.com/EMinsight/CUDAVoxelizer, fetched 2026-11-06 (unofficial)
