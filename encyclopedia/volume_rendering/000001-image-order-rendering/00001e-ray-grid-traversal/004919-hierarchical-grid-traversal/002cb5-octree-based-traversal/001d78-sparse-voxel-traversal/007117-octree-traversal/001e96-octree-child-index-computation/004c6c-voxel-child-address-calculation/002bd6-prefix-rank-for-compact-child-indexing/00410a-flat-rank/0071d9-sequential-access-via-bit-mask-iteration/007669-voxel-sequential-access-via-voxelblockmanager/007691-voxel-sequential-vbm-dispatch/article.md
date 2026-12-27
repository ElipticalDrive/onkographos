# Voxel-sequential VBM dispatch
Also called: VBM dispatch, Voxel-sequential dispatch

## Overview
Voxel-sequential VBM dispatch is a GPU parallelism strategy where each active voxel is mapped to a single thread, independent of leaf occupancy [S1, unofficial]. It solves the problem of efficiently processing sparse voxel data for low-occupancy stencil workloads, such as the Euclidean Signed Distance Field (ESDF) sweep [S1, unofficial]. It sets itself apart from per-leaf-slot dispatch by avoiding occupancy-dependent performance drops, making it the preferred pattern for sparse stencil operations [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Sequential active-voxel indices and the corresponding voxel data buffer [S1, unofficial].
*   **Output:** Processed voxel data buffer written back at the same sequential indices [S1, unofficial].

**Data Structures:**
The method relies on the VoxelBlockManager (VBM) to map sequential active-voxel indices to tree positions (leaf node and in-leaf offset) [S1, unofficial]. The exact internal layout of the VBM is not given in the sources [S1, unofficial].

**Algorithm Steps:**
1.  Launch a GPU kernel with one thread per active voxel [S1, unofficial].
2.  Each thread receives a sequential active-voxel index as its unique identifier [S1, unofficial].
3.  The thread uses this index to locate the corresponding voxel data in the active-voxel buffer [S1, unofficial].
4.  The thread executes the workload-specific operation, such as a stencil computation [S1, unofficial].
5.  The thread writes the computed result back to the output buffer at the same sequential index [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def kernel_voxel_sequential_vbm_dispatch(thread_id, active_voxel_count, input_buffer, output_buffer):
    if thread_id < active_voxel_count:
        # 1. Load input data from active voxel buffer using sequential index
        data = input_buffer[thread_id]
        
        # 2. Perform workload-specific operation (e.g., stencil computation)
        # [G] Compute stencil operation (e.g., 26-neighbour monotone-min Jacobi sweep for ESDF) on data
        result = data
        
        # 3. Write back result to output buffer at same sequential index
        output_buffer[thread_id] = result
```

**Parameters:**
*   **Active Voxel Count:** Determines the total thread count [S1, unofficial].
*   **Typical Values:** Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Low Occupancy:** This method is specifically designed for low occupancy [S1, unofficial]. If occupancy is high, per-leaf-slot dispatch may be more efficient [S1, unofficial].

## Subtopics

### Per-leaf-slot dispatch
A GPU parallelism strategy using an active-voxel mask, used by the depth-TSDF update kernel [S1, unofficial]. It is competitive when leaf occupancy is high [S1, unofficial]. Choose it for dense leaves where mask filtering overhead is lower than per-voxel dispatch [S1, unofficial]. See [Per-leaf-slot dispatch](per-leaf-slot-dispatch.md).

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Quantified speedup over per-leaf-slot dispatch on ESDF sweeps is noted, but specific numbers are not provided in the excerpt [S1, unofficial].
*   **Strengths:** Consistent performance regardless of leaf occupancy; ideal for low-occupancy stencil work like ESDF sweeps [S1, unofficial].
*   **Limitations:** May be less efficient than per-leaf-slot dispatch when leaf occupancy is high [S1, unofficial].
*   **When to Use:** Low-occupancy workloads, particularly stencil-based operations like ESDF computation [S1, unofficial].
*   **When Not to Use:** High-occupancy workloads where per-leaf-slot dispatch is more competitive [S1, unofficial].

## Background
Originated in the context of dynamic GPU sparse grids and voxel-sequential processing, specifically for computing Euclidean Signed Distance Fields (ESDF) from TSDF data [S1, unofficial]. It is part of a set of parallelism strategies evaluated for sparse grid algorithms, including per-leaf-slot dispatch and per-ray hierarchical-DDA [S1, unofficial]. The method is used in algorithms involving topology dilation and monotone-min Jacobi sweeps for ESDF computation [S1, unofficial].

## Sources
[S1] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
