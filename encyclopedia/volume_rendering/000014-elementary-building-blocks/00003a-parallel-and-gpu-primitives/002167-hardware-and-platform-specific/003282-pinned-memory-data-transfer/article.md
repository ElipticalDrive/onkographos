# Pinned Memory Data Transfer

Also called: cudaMallocHost, Page-locked Host Memory Transfer, Pinned Memory Optimization

## Overview
Pinned Memory Data Transfer utilizes page-locked host memory to enable direct Direct Memory Access (DMA) transfers between the CPU and GPU, improving host-to-device and device-to-host throughput [S1, unofficial]. It differs from CUDA-managed unified memory by requiring explicit allocation and manual transfer management, which avoids driver overhead for large, static datasets [S2, unofficial].

## How it works
**Inputs:** Source data buffer on the host (CPU), destination buffer on the device (GPU), and transfer size in bytes [G].
**Outputs:** Synchronized data on the device (for H2D) or host (for D2H) [G].

**Data Structures:**
1. **Pinned Host Buffer:** Allocated via `cudaHostAlloc` or `cudaMallocHost` [S2, unofficial]. Layout is a contiguous array of bytes or typed elements (e.g., `float`, `glm::vec3`) [S2, unofficial].
2. **Device Buffer:** Allocated via `cudaMalloc` [S2, unofficial]. Layout matches the host buffer for direct copy [G].

**Steps:**
1. **Allocate Pinned Memory:** Request page-locked host memory using `cudaHostAlloc` or `cudaMallocHost` [S2, unofficial].
2. **Populate Host Buffer:** Copy or generate data into the pinned host buffer [G]. For mesh data, iterate over faces, extract vertices as `float3`, and copy x, y, z components into a contiguous array at offsets `j`, `j+3`, `j+6` [S2, unofficial].
3. **Allocate Device Memory:** Allocate corresponding memory on the GPU using `cudaMalloc` [S2, unofficial].
4. **Execute Transfer:** Perform the memory copy using `cudaMemcpy` or `cudaMemcpyDefault` [S2, unofficial].
5. **Synchronize:** Ensure the transfer completes before accessing the data on the target side [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def transfer_mesh_to_gpu(mesh, num_faces):
    # Step 1: Allocate pinned host memory
    # size = num_faces * 3 vertices * 3 components * sizeof(float)
    size_bytes = num_faces * 27
    pinned_buffer = cudaMallocHost(size_bytes)  # cudaHostAlloc or cudaMallocHost [S2, unofficial]

    # Step 2: Populate host buffer
    j = 0
    for face in mesh.faces:
        v0, v1, v2 = face.vertices  # Extract as float3 [S2, unofficial]
        # Copy x, y, z components to contiguous array at offsets j, j+3, j+6
        pinned_buffer[j]     = v0.x
        pinned_buffer[j + 1] = v0.y
        pinned_buffer[j + 2] = v0.z
        pinned_buffer[j + 3] = v1.x
        pinned_buffer[j + 4] = v1.y
        pinned_buffer[j + 5] = v1.z
        pinned_buffer[j + 6] = v2.x
        pinned_buffer[j + 7] = v2.y
        pinned_buffer[j + 8] = v2.z
        j += 9  # 3 vertices * 3 components [S2, unofficial]

    # Step 3: Allocate device memory
    device_buffer = cudaMalloc(size_bytes)  # cudaMalloc [S2, unofficial]

    # Step 4: Copy from pinned host to device
    cudaMemcpy(device_buffer, pinned_buffer, size_bytes, cudaMemcpyDefault)  # cudaMemcpyDefault [S2, unofficial]

    # Step 5: Synchronize
    cudaDeviceSynchronize()  # cudaDeviceSynchronize [G]

    return device_buffer
```

**Parameters:**
*   `size_bytes`: Total transfer size in bytes [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Leaks:** Pinned memory is a limited resource; failure to call `cudaFreeHost` or `cudaFree` leads to resource exhaustion [G].
*   **Page Alignment:** Allocations should be aligned to the system page size (typically 4KB) for optimal DMA performance [G].
*   **Resource Exhaustion:** Excessive pinned memory can starve the CPU's pageable memory, leading to system instability [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$ for transfer size $N$ [G].
*   **Memory Complexity:** $O(N)$ additional host memory [G].
*   **Performance:** Provides maximum PCIe bandwidth utilization; in benchmarks, GPU-accelerated voxelization using this transfer method shows significant speedups over CPU-only methods (e.g., 0.2 ms vs 39.8 ms for 64³ grid on GTX 1050 Ti vs i7 8750H) [S2, unofficial].
*   **Strengths:** Highest throughput for H2D/D2H transfers; essential for large static datasets like meshes or voxel grids [S1, S2, unofficial].
*   **Limitations:** Consumes non-pageable RAM; limited quantity per system; requires explicit management compared to Unified Memory [S2, unofficial].
*   **When to use:** Large, static data transfers where bandwidth is critical [G].
*   **When not to use:** Small data transfers (overhead dominates), highly dynamic data (Unified Memory may be simpler), or systems with very limited RAM [G].

## Background
The method uses page-locked host memory to enable direct DMA transfers between host and device, improving H2D/D2H throughput [S1, unofficial]. It was historically used in CUDA versions prior to 7.x as a legacy approach before CUDA-managed unified memory was introduced [S2, unofficial]. The `cudaMallocHost` and `cudaHostAlloc` APIs allow developers to explicitly allocate this resource [S1, unofficial]. The technique is applied in projects like `cuda_voxelizer` for efficient mesh-to-GPU data loading [S2, unofficial].

## Sources
[S1] hpc_foundational_demos, https://github.com/wyh1309/hpc_foundational_demos, fetched 2026-10-26 (unofficial)
[S2] cuda_voxelizer, https://github.com/Forceflow/cuda_voxelizer, fetched 2026-10-27 (unofficial)
