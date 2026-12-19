# Voxel-sequential VBM dispatch
Also called: VBM dispatch, Voxel-sequential dispatch

## Overview
Voxel-sequential VBM dispatch is a GPU parallelism strategy where each active voxel is mapped to a single thread, independent of leaf occupancy [S1, unofficial]. It solves the problem of efficiently processing sparse voxel data for low-occupancy stencil workloads, such as the Euclidean Signed Distance Field (ESDF) sweep [S1, unofficial]. It sets itself apart from per-leaf-slot dispatch by avoiding occupancy-dependent performance drops, making it the preferred pattern for sparse stencil operations [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The VoxelBlockManager (VBM) structure, which encodes the inverse map from a sequential active-voxel index to the tree position (leaf node and in-leaf offset) [S1, unofficial][Voxel-Sequential Access via VoxelBlockManager](23467-voxel-sequential-access-via-voxelblockmanager.md).
*   **Input:** The active voxel data buffer indexed sequentially [Voxel-Sequential Access via VoxelBlockManager](23467-voxel-sequential-access-via-voxelblockmanager.md).
*   **Output:** Processed voxel data buffer written back at the same sequential indices [Voxel-Sequential Access via VoxelBlockManager](23467-voxel-sequential-access-via-voxelblockmanager.md).

**Data Structures:**
The VBM encodes the inverse map from sequential active-voxel index to tree position (leaf and in-leaf offset) [S1, unofficial][Voxel-Sequential Access via VoxelBlockManager](23467-voxel-sequential-access-via-voxelblockmanager.md). The exact internal layout is defined in [Voxel-Sequential Access via VoxelBlockManager](23467-voxel-sequential-access-via-voxelblockmanager.md) [G].

**Algorithm Steps:**
1.  Launch a GPU kernel with one thread per active voxel [S1, unofficial].
2.  Each thread uses its sequential active-voxel index to query the VBM for the corresponding leaf node and in-leaf offset [Voxel-Sequential Access via VoxelBlockManager](23467-voxel-sequential-access-via-voxelblockmanager.md).
3.  Load the input voxel data from the active-voxel buffer using the sequential index [Voxel-Sequential Access via VoxelBlockManager](23467-voxel-sequential-access-via-voxelblockmanager.md).
4.  Perform the required stencil operation (e.g., 26-neighbour monotone-min Jacobi sweep for ESDF) on the loaded data [S1, unofficial].
5.  Write the computed result back to the output buffer at the same sequential index [Voxel-Sequential Access via VoxelBlockManager](23467-voxel-sequential-access-via-voxelblockmanager.md).

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def kernel_voxel_sequential_vbm_dispatch(thread_id, active_voxel_count, vbm_map, input_buffer, output_buffer):
    if thread_id < active_voxel_count:
        # 1. Translate sequential index to leaf and offset using VBM
        leaf_id, leaf_offset = vbm_map(thread_id)
        
        # 2. Load input data from active voxel buffer
        data = input_buffer[thread_id]
        
        # 3. Perform stencil operation (e.g., 26-neighbour monotone-min Jacobi sweep)
        # [G] Neighbor access requires translating neighbor indices via VBM or using local leaf data
        result = data
        
        # 4. Write back result to output buffer
        output_buffer[thread_id] = result
```

**Parameters:**
*   **Active Voxel Count:** Determines the total thread count and grid size [S1, unofficial].
*   **VBM Structure:** Must support efficient lookup from sequential index to leaf/offset [Voxel-Sequential Access via VoxelBlockManager](23467-voxel-sequential-access-via-voxelblockmanager.md).
*   **Typical Values:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Low Occupancy:** This method is specifically designed for low occupancy [S1, unofficial]. If occupancy is high, per-leaf-slot dispatch may be more efficient [S1, unofficial].
*   **Neighbor Access:** Stencil operations require accessing neighboring voxels [S1, unofficial]. If neighbors are inactive, they must be handled via boundary conditions or padding [G].

## Subtopics

### Per-leaf-slot dispatch
A GPU parallelism strategy using an active-voxel mask, used by the depth-TSDF update kernel [S1, unofficial]. It maps threads to leaf slots rather than individual active voxels, making it less efficient for sparse data but competitive when leaf occupancy is high [S1, unofficial]. Choose it for dense leaves where per-voxel dispatch overhead outweighs mask filtering [S1, unofficial]. See [Per-leaf-slot dispatch](per-leaf-slot-dispatch.md).

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Quantified speedup over per-leaf-slot dispatch on ESDF sweeps is noted, but specific numbers are not provided in the excerpt [S1, unofficial].
*   **Strengths:** Consistent performance regardless of leaf occupancy; ideal for low-occupancy stencil work like ESDF sweeps [S1, unofficial].
*   **Limitations:** May be less efficient than per-leaf-slot dispatch when leaf occupancy is high [S1, unofficial].
*   **When to Use:** Low-occupancy workloads, particularly stencil-based operations like ESDF computation [S1, unofficial].
*   **When Not to Use:** High-occupancy workloads where per-leaf-slot dispatch is more competitive [S1, unofficial].

## Background
Originated in the context of dynamic GPU sparse grids and voxel-sequential processing, specifically for computing Euclidean Signed Distance Fields (ESDF) from TSDF data [S1, unofficial]. It is part of a set of parallelism strategies evaluated for sparse grid algorithms, including per-leaf-slot dispatch and per-ray hierarchical-DDA [S1, unofficial]. The method is used in algorithms involving topology dilation and monotone-min Jacobi sweeps for ESDF computation [S1, unofficial].

## Sources
[S1] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
