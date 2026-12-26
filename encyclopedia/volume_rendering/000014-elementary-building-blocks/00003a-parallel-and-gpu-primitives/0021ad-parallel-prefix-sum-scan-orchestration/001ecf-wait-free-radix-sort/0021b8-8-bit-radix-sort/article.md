# 8-bit Radix Sort

Also called: Bitwise radix sort

## Overview
8-bit Radix Sort is a parallel sorting algorithm that processes 64-bit sort keys by iterating through eight 8-bit chunks, using a hierarchical Blelloch scan to compute element positions without inter-workgroup spin-waiting [Parent]. It is implemented in Vulkan compute shaders using two separate pipelines per pass (histogram and scatter/scan) coordinated via ping-pong buffers [S1, unofficial]. Unlike [Subgroup-based Radix Sort Partition](3368-subgroup-based-radix-sort-partition.md) which uses subgroup ballots to minimize atomic contention, or [Radix Sort (GPU)](10404-radix-sort-gpu.md) which separates counting and scattering into distinct shader passes, this method coordinates histogram generation and scatter/scan dispatches within a single 8-pass loop [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: 64-bit keys and 32-bit values stored in ping-pong buffers (`sortKBufferEven/Odd`, `sortVBufferEven/Odd`) [S1, unofficial].
- Output: Permuted keys and values in the alternate ping-pong buffer after each pass [S1, unofficial].
- Parameters: `numInstances` (elements to sort), `numRadixSortBlocksPerWorkgroup` (sort blocks per compute workgroup) [S1, unofficial].

**Data Structures:**
- `RadixSortPushConstants`: 16-byte structure with four `uint32_t` fields: `g_num_elements`, `g_num_blocks_per_workgroup`, `g_shift`, `g_num_workgroups` [S1, unofficial].
- Key buffers: `sortKBufferEven`, `sortKBufferOdd`, sized `scene->getNumVertices() * sizeof(uint64_t) * sortBufferSizeMultiplier` [S1, unofficial].
- Value buffers: `sortVBufferEven`, `sortVBufferOdd`, sized `scene->getNumVertices() * sizeof(uint32_t) * sortBufferSizeMultiplier` [S1, unofficial].
- Histogram buffer: `sortHistBuffer`, sized `numWorkgroups * 256 * sizeof(uint32_t)` [S1, unofficial].

**Algorithm Steps:**
1. **Initialization**: Calculate `globalInvocationSize` as `(numInstances + numRadixSortBlocksPerWorkgroup - 1) / numRadixSortBlocksPerWorkgroup`, then align to 256 threads: `(globalInvocationSize + 255) / 256` [S1, unofficial]. Calculate `numWorkgroups` as `(globalInvocationSize + 255) / 256` [G].
2. **Loop 8 times** (once for each 8-bit chunk of the 64-bit key):
   a. **Histogram Pass**: Bind histogram pipeline and dispatch with ping-pong index `i % 2 == 0 ? 0 : 1` [S1, unofficial]. Dispatch histogram shader to count digit frequencies per workgroup [S1, unofficial]. Barrier on `sortHistBuffer` to ensure histogram data visibility [S1, unofficial].
   b. **Scan and Scatter Pass**: Bind scatter/scan pipeline and dispatch with the same push constants and ping-pong index [S1, unofficial]. This pass performs the parallel prefix sum on the histogram and scatters elements to their correct positions [S1, unofficial].
   c. **Ping-Pong Barrier**: If `i % 2 == 0`, barrier on `sortKBufferOdd` and `sortVBufferOdd`; else barrier on `sortKBufferEven` and `sortVBufferEven` [S1, unofficial]. This ensures the next iteration reads from the buffer written in the current iteration [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def radix_sort_8bit(num_instances, num_radix_sort_blocks_per_workgroup, sort_buffer_size_multiplier, scene_num_vertices):
    # Dynamic buffer resizing check [S1, unofficial]
    if num_instances > scene_num_vertices * sort_buffer_size_multiplier:
        while num_instances > scene_num_vertices * sort_buffer_size_multiplier:
            sort_buffer_size_multiplier += 1
        # Reallocate buffers [S1, unofficial]
        key_buffer_size = scene_num_vertices * 8 * sort_buffer_size_multiplier
        val_buffer_size = scene_num_vertices * 4 * sort_buffer_size_multiplier
        sort_k_buffer_even = allocate_buffer(key_buffer_size)
        sort_k_buffer_odd = allocate_buffer(key_buffer_size)
        sort_v_buffer_even = allocate_buffer(val_buffer_size)
        sort_v_buffer_odd = allocate_buffer(val_buffer_size)
        # Recalculate workgroups and histogram buffer size [S1, unofficial]
        global_invocation_size = (num_instances + num_radix_sort_blocks_per_workgroup - 1) // num_radix_sort_blocks_per_workgroup
        global_invocation_size = (global_invocation_size + 255) // 256
        num_workgroups = (global_invocation_size + 255) // 256
        sort_hist_buffer = allocate_buffer(num_workgroups * 256 * 4)
        record_preprocess_command_buffer()
        return False  # Skip current render pass

    # Main sort loop
    for i in range(8):
        shift = i * 8
        ping_pong_index = i % 2

        # Histogram Pass
        bind_histogram_pipeline()
        dispatch_push_constants(
            g_num_elements=num_instances,
            g_num_blocks_per_workgroup=num_radix_sort_blocks_per_workgroup,
            g_shift=shift,
            g_num_workgroups=num_workgroups,
            ping_pong_index=ping_pong_index
        )
        barrier(sort_hist_buffer)

        # Scan and Scatter Pass
        bind_scatter_scan_pipeline()
        dispatch_push_constants(
            g_num_elements=num_instances,
            g_num_blocks_per_workgroup=num_radix_sort_blocks_per_workgroup,
            g_shift=shift,
            g_num_workgroups=num_workgroups,
            ping_pong_index=ping_pong_index
        )

        # Ping-Pong Barrier
        if ping_pong_index == 0:
            barrier(sort_k_buffer_odd)
            barrier(sort_v_buffer_odd)
        else:
            barrier(sort_k_buffer_even)
            barrier(sort_v_buffer_even)

# Helper definitions for GPU dispatch simulation
def allocate_buffer(size_bytes):
    return [0] * (size_bytes // 4)  # Simulated storage buffer

def record_preprocess_command_buffer():
    pass  # Records command buffer state

def bind_histogram_pipeline():
    pass  # Binds the histogram compute pipeline

def bind_scatter_scan_pipeline():
    pass  # Binds the scatter/scan compute pipeline

def dispatch_push_constants(g_num_elements, g_num_blocks_per_workgroup, g_shift, g_num_workgroups, ping_pong_index):
    pass  # Dispatches compute shader with push constants

def barrier(buffer):
    pass  # Synchronizes workgroups on buffer visibility
```

**Edge Cases and Pitfalls:**
- **Buffer Overflow**: If `numInstances` exceeds the initial buffer capacity, dynamic resizing reallocates buffers and recalculates workgroup counts [S1, unofficial].
- **Thread Alignment**: The invocation size is aligned to 256 threads, requiring out-of-bounds thread guards in the shader implementation [G].
- **Precision**: Keys are 64-bit integers and values are 32-bit integers [S1, unofficial].

## Subtopics

### [Subgroup-based Radix Sort Partition](3368-subgroup-based-radix-sort-partition.md)
Performs a single pass of radix sort for a partition (typically 4096 elements) using GPU subgroup ballot operations to compute local offsets, minimizing atomic contention on shared memory. It builds on [8-bit Radix Sort](2599-8-bit-radix-sort.md) by replacing per-element atomic updates with subgroup-level exclusive scans, making it suitable for high-throughput sorting in compute shaders where subgroup size is known and fixed.

### [Radix Sort (GPU)](10404-radix-sort-gpu.md)
A GPU-based integer sorting algorithm implemented via four compute shader passes: histogram counting, prefix sum, digit prefix sum, and scatter. It sorts keys by processing digits in a specific order, using parallel prefix sum (scan) as a subroutine to determine output positions. It is distinct from subgroup-based partitioning methods by explicitly separating the counting, offset calculation, and scattering phases into dedicated shader invocations.

### [4-way Parallel Radix Sort](15052-4-way-parallel-radix-sort.md)
A hardware-optimized parallel implementation of the radix sort algorithm for GPUs that processes two bits per iteration (radix 4) to sort elements, lifting limitations on element count and precision compared to previous GPU sorters. It reduces the number of passes by half compared to binary-radix sort, eliminating restrictions on key space and supporting arbitrary data types. Unlike [8-bit Radix Sort](2599-8-bit-radix-sort.md) which processes one bit at a time, this method clusters numbers with the same radix combination bits inside a block to enable coalesced memory writing, addressing the non-coalesced scattering bottleneck of element-wise mapping.

### Dynamic Sort Buffer Resizing
A variant that dynamically scales the sort buffer capacity based on the scene size [S1, unofficial]. It checks if `numInstances > scene->getNumVertices() * sortBufferSizeMultiplier` [S1, unofficial]. If true, it increments `sortBufferSizeMultiplier` in a while loop until the condition fails, then reallocates key buffers (`sortKBufferEven/Odd`) and value buffers (`sortVBufferEven/Odd`) to `scene->getNumVertices() * sizeof(uint64_t) * sortBufferSizeMultiplier` [S1, unofficial]. It recalculates `globalInvocationSize` and `numWorkgroups` for the histogram buffer and reallocates `sortHistBuffer` to `numWorkgroups * 256 * sizeof(uint32_t)` [S1, unofficial]. Finally, it calls `recordPreprocessCommandBuffer()` and returns `false` to skip the current render pass [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(8 \cdot N)$ where $N$ is the number of elements, as it performs 8 passes with linear work per pass [S1, unofficial].
- **Memory Complexity**: $O(N)$ for key and value buffers, plus $O(W \cdot 256)$ for the histogram buffer where $W$ is the number of workgroups [S1, unofficial].
- **Measured Performance**: Not given in the sources.
- **Scaling**: Not given in the sources.
- **Strengths**: Supports arbitrary 64-bit keys and dynamic buffer resizing for varying scene sizes [S1, unofficial].
- **Limitations**: Fixed 8-bit digit size requires 8 passes; ping-pong buffers require careful synchronization [S1, unofficial].
- **When to Use**: Not given in the sources.
- **When Not to Use**: Not given in the sources.

## Background
Originated in the context of performant, cross-platform Gaussian Splatting implementations using Vulkan [S1, unofficial]. It leverages the Blelloch scan algorithm for position computation, a technique adapted from parallel prefix sum implementations for radix sorting [Parent].

## Sources
[S1] Show HN: 3DGS.cpp – performant, cross platform Gaussian Splatting with Vulkan, https://github.com/shg8/3DGS.cpp, fetched 2026-10-26 (unofficial)
