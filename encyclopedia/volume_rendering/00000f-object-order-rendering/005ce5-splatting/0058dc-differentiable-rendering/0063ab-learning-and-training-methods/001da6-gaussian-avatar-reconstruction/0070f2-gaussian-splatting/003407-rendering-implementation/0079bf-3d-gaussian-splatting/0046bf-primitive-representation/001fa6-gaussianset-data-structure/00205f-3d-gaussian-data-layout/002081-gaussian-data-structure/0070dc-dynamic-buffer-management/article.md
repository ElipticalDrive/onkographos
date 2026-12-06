# Dynamic Buffer Management

Also called: Capacity Growth

## Overview
Dynamic Buffer Management is the runtime strategy for resizing GPU memory buffers that store active 3D Gaussian primitives during training and inference [S1, unofficial][S2, unofficial]. It handles buffer expansion when the active Gaussian count exceeds current capacity [S1, unofficial]. Not given in the sources.

## How it works
The method manages the lifecycle of GPU buffers (e.g., Vertex Buffer Objects or linear memory) holding Gaussian attributes [S1, unofficial][S2, unofficial]. It triggers resizing when the number of active Gaussians exceeds the current buffer capacity [S1, unofficial].

### Inputs and Outputs
*   **Input:** Current number of active Gaussians ($N_{\text{active}}$), current buffer capacity ($C_{\text{curr}}$), stride size of the Gaussian data structure ($S_{\text{stride}}$), and data type size ($B_{\text{type}}$) [S1, unofficial].
*   **Output:** Updated buffer pointer, updated capacity ($C_{\text{new}}$), and migrated Gaussian data [S1, unofficial].

### Data Structures
The primary data structure is a contiguous linear buffer allocated on the GPU [S1, unofficial].
*   **Layout:** The buffer stores $N$ Gaussians in a contiguous memory block [S1, unofficial].
*   **Metadata:** A counter tracks $N_{\text{active}}$ and a capacity tracker stores $C_{\text{curr}}$ [S1, unofficial]. Densification flags and scratch buffers are allocated alongside the main buffer [S1, unofficial].

### Steps
1.  **Check Capacity:** Compare $N_{\text{active}}$ with $C_{\text{curr}}$ [S1, unofficial].
2.  **Calculate New Capacity:** If $N_{\text{active}} > C_{\text{curr}}$, determine $C_{\text{new}}$ [S1, unofficial].
    *   Strategy A (Doubling): $C_{\text{new}} = \max(2 \times C_{\text{curr}}, N_{\text{active}})$ [S1, unofficial].
    *   Strategy B (Over-allocation Factor): $C_{\text{new}} = \lceil N_{\text{active}} \times 1.25 \rceil$ [S2, unofficial].
3.  **Allocate New Buffer:** Allocate a new GPU memory block of size $C_{\text{new}} \times S_{\text{stride}} \times B_{\text{type}}$, initialized to zero [S1, unofficial].
4.  **Copy Data:** Copy the existing $N_{\text{active}}$ Gaussians from the old buffer to the new buffer [S1, unofficial].
    *   Bytes to copy: $B_{\text{copy}} = N_{\text{active}} \times S_{\text{stride}} \times B_{\text{type}}$ [S1, unofficial].
5.  **Update Pointers:** Swap the old buffer pointer with the new buffer pointer [S1, unofficial].
6.  **Update Metadata:** Set $C_{\text{curr}} = C_{\text{new}}$ and reset densification flags to zeros [S1, unofficial].
7.  **Resize Auxiliary Buffers:** Resize scratch buffers based on $C_{\text{new}}$ and the feature stride [S1, unofficial].
8.  **Free Old Buffer:** Deallocate the previous buffer to release memory [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dynamic_buffer_management(active_count, current_capacity, stride_bytes, type_size, current_buffer_pointer):
    if active_count <= current_capacity:
        return current_capacity, None, False

    new_capacity = max(current_capacity * 2, active_count)
    
    old_buffer = current_buffer_pointer
    new_buffer = [0.0] * (new_capacity * stride_bytes * type_size)
    
    bytes_to_copy = active_count * stride_bytes * type_size
    new_buffer[:bytes_to_copy] = old_buffer[:bytes_to_copy]
    
    current_buffer_pointer = new_buffer
    current_capacity = new_capacity
    
    densification_flags = [0] * new_capacity
    scratch_buffers = [0.0] * (new_capacity * stride_bytes)
    
    del old_buffer
    
    return new_capacity, new_buffer, True
```

### Parameters
*   **Over-Capacity Increase Factor:** A constant multiplier of 1.25 used to over-allocate buffer capacity to reduce reallocation frequency [S2, unofficial].
*   **Stride Size:** The number of bytes per Gaussian, determined by the chosen data layout [S1, unofficial].

### Edge Cases and Pitfalls
*   **Zero Initialization:** New buffer slots must be zero-initialized to prevent garbage data from affecting rendering or gradients [S1, unofficial].
*   **Scratch Buffer Synchronization:** Scratch buffers must be resized based on the new capacity and feature stride to avoid out-of-bounds access [S1, unofficial].
*   **Z-buffer Memory Consumption:** The Z-buffer and auxiliary sorting buffers consume significant activation memory, leading to out-of-memory errors if resolution, scene size, or batch size is increased [S6].

## Subtopics

### [Dynamic Buffer Management via CUDA Virtual Memory](4119-dynamic-buffer-management-via-cuda-virtual-memory.md)
This method uses CUDA’s virtual memory management (VMM) to manage dynamically sized splat buffers, allowing physical memory to grow or shrink within a single consecutive virtual address range without data copying. It specifically addresses the memory overhead of merging buffers by enabling the expansion of an existing target buffer rather than allocating a new combined buffer.

### Global Buffer Management and Dirty Flagging
A mechanism to detect when active renderer splat counts change asynchronously (e.g., streaming) and trigger a rebuild of global buffers [S3, unofficial]. It maintains an array `m_builtSplatCounts` storing the splat counts of each renderer at the time of the last buffer build [S3, unofficial]. If `m_builtSplatCounts` is null, its length differs from `activeGsplats.Count`, or any `t.SplatCount` mismatches `m_builtSplatCounts[k]`, the buffers are marked dirty [S3, unofficial]. Active-set size changes (adding/removing renderers) are handled by `MarkGlobalBuffersDirty` on register/unregister, not by this count check [S3, unofficial].

### Global Buffer Lifecycle Management
Handles the disposal of global buffers (packed, SH bands 1-4, order, renderer offsets, renderer transforms, renderer params) and scratch buffers [S3, unofficial]. Scratch buffers are disposed to prevent memory leaks when the number of active renderers decreases, as they are rebuilt whenever global buffers are rebuilt [S3, unofficial]. The `m_builtSplatCounts` array is nullified to force the next `EnsureGlobalBuffers` call to recapture splat counts from scratch [S3, unofficial].

### Key-Value Global Prefetch Buffer
A buffering mechanism to handle high variability in Gaussian counts per scene, tile, and pixel, reducing latency and improving local memory utilization [S4]. It prefetches Gaussian data into a global key-value buffer and serves tile/pixel requests from the buffer to decouple unpredictable Gaussian counts from pipeline stages [S4].

### Per-Pixel Linked List Replay Buffers
A collection strategy storing intersected Gaussian IDs, hit distances, and alpha values in per-pixel linked lists to avoid register spilling and multiple BVH traversals [S5]. PPLLs increase FPS from 175 (Multiple Traversal) to 248 [S5]. They are faster than 3DGRT's multiple BVH traversals because they avoid traversal overhead [S5]. GRay's PPLL implementation is lighter than EPBRR's, storing only IDs, distances, and alphas, as other attributes can be recomputed [S5].

### Z-buffer Management
A data structure storing indices of intersecting Gaussians for each pixel, used in both forward and backward passes [S6]. It acts as the switch between View-dependent Gaussian Transformation and Pixel Render [S6]. The total size of all pixels' Z-buffers exceeds both the count of 3DGS and pixels because a single Gaussian can project onto multiple pixels within its footprint [S6]. The Z-buffer and auxiliary buffers for sorting consume significant activation memory, leading to out-of-memory errors if resolution, scene size, or batch size is increased [S6].

## Operating characteristics
*   **Time Complexity:** $O(N)$ for copying data during buffer resize, where $N$ is the number of active Gaussians [S1, unofficial].
*   **Memory Complexity:** $O(C_{\text{new}})$ where $C_{\text{new}}$ is the new capacity [S1, unofficial]. Temporary memory usage peaks at $2 \times N_{\text{active}} \times S_{\text{stride}}$ during the copy operation [S1, unofficial].
*   **Performance:** Buffer resizing is a major source of latency during training [S1, unofficial]. Over-allocation factors (e.g., 1.25) reduce the frequency of resizes [S2, unofficial]. VMM-based approaches reduce copy overhead but require specific hardware support [S1, unofficial]. PPLLs increase FPS from 175 to 248 compared to multiple traversal methods [S5].
*   **Strengths:** Adapts to dynamic scene complexity; prevents OOM errors during densification [S1, unofficial].
*   **Limitations:** Copy overhead can stall training; memory fragmentation if not managed carefully; Z-buffer memory usage scales with resolution and scene density [S6].
*   **When to use:** Essential for training with densification. For inference, static buffers or VMM are preferred if the scene is static [S1, unofficial].

## Background
Dynamic Buffer Management is a fundamental component of 3D Gaussian Splatting implementations, particularly those involving adaptive densification and pruning [S1, unofficial][S2, unofficial]. It evolved alongside the 3DGS algorithm to handle the non-stationary nature of the Gaussian set during optimization [S1, unofficial][S2, unofficial]. Early implementations used fixed-size buffers, which limited the number of Gaussians that could be rendered [S1, unofficial][S2, unofficial]. Subsequent works introduced dynamic resizing, and more recent hardware-oriented designs have explored VMM and prefetch buffers to optimize this process [S1, unofficial][S4][S6].

## Sources
[S1] Show HN: Msplat – 3D Gaussian Splatting training in ~90s on M4 Max, native Metal, https://github.com/rayanht/msplat, fetched 2026-10-26 (unofficial)
[S2] gabkhanfig/Cube, https://github.com/gabkhanfig/Cube, fetched 2026-10-27 (unofficial)
[S3] wuyize25/gsplat-unity, https://github.com/wuyize25/gsplat-unity, fetched 2026-10-27 (unofficial)
[S4] A 129 FPS Full HD Real-Time Accelerator for 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3683714, fetched 2026-10-27
[S5] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
[S6] On Scaling Up 3D Gaussian Splatting Training, https://doi.org/10.1007/978-3-031-91989-3_2, fetched 2026-10-26
