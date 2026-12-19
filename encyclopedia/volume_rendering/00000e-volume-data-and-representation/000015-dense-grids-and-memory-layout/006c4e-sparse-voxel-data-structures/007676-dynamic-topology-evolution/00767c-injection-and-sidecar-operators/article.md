# Injection and Sidecar Operators

Also called: Sidecar Payload Integration

## Overview
Injection and Sidecar Operators provide a suite of methods for the efficient integration and evolution of auxiliary data payloads (sidecars) alongside the primary topology in sparse voxel grids [S1, unofficial]. They solve the problem of synchronizing auxiliary data with dynamic topological changes without invalidating or reallocating memory for the entire dataset [S1, unofficial]. Unlike sibling methods that focus on topology reconstruction, this method specifically handles the data movement required when two sparse index grids intersect, ensuring that sidecar data is copied only for active voxels present in both source and destination states [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   `srcGrid`: Source Index-Grid topology [S1, unofficial].
*   `dstGrid`: Destination Index-Grid topology [S1, unofficial].
*   `srcSidecar`: Source sidecar data structure containing auxiliary values [S1, unofficial].
*   `dstSidecar`: Destination sidecar data structure [S1, unofficial].
*   **Output:** `dstSidecar` is updated such that values for voxels existing in the intersection of `srcGrid` and `dstGrid` are copied from `srcSidecar` [S1, unofficial]. Data in `dstSidecar` for voxels not in the intersection remains untouched [S1, unofficial].

**Data Structures:**
The implementation relies on the **Voxel-Sequential Access Paradigm** enabled by the VoxelBlock-Manager (VBM) [S1, unofficial].
*   **Sidecar Layout:** Data is stored compactly; only values associated with active voxels are stored, unlike legacy NanoVDB which quantized allocation to full $8 \times 8 \times 8$ blocks [S1, unofficial].
*   **Sequentiality:** Data for active voxels within a single leaf node is guaranteed to be sequential in the sidecar [S1, unofficial].

**Algorithm Steps:**
1.  **Leaf Node Pairing:** Identify pairs of source and destination leaf nodes that share the same origin (spatial location) [S1, unofficial].
2.  **Warp Assignment:** Assign each pair of source/destination leaf nodes to an individual GPU warp [S1, unofficial].
3.  **Data Copy:** Within each warp, copy data from the source sidecar location to the destination sidecar location for the active voxels defined by the intersection of the two leaf nodes [S1, unofficial].
4.  **Coalescing:** The implementation maximizes memory coalescing. If one topology is a proper subset of the other, either reads or writes are fully coalesced [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
*   **Strided Sidecars:** The operator supports variants where sidecar data is not tightly packed but has a stride [S1, unofficial].
*   **Vector-Valued Features:** Supports sidecars holding multi-dimensional features, common in machine learning workloads (e.g., fVDB) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Intersection Logic:** The operation strictly copies data for voxels present in the *intersection* of the two Index-Grids. If a voxel exists in `dstGrid` but not `srcGrid`, its sidecar data is preserved (not overwritten) [S1, unofficial].
*   **Adequacy:** The intersection-based definition has proven fully adequate for all practical applications of the operators [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def injectData(srcGrid, dstGrid, srcSidecar, dstSidecar):
    # srcGrid and dstGrid expose leaf nodes with origin coordinates, sidecar offsets, and active voxel counts
    # srcSidecar and dstSidecar are flat arrays supporting index-based access
    dst_leaves_by_origin = {leaf.origin: leaf for leaf in dstGrid.leaves}
    
    for src_leaf in srcGrid.leaves:
        dst_leaf = dst_leaves_by_origin.get(src_leaf.origin)
        if dst_leaf is None:
            continue  # Skip voxels not in the intersection
            
        # Each pair is assigned to an individual warp [S1, unofficial]
        # Data for active voxels is sequential in the sidecar [S1, unofficial]
        src_offset = src_leaf.sidecar_offset
        dst_offset = dst_leaf.sidecar_offset
        count = src_leaf.active_voxel_count
        
        # Sequential copy for the intersection
        for i in range(count):
            dstSidecar[dst_offset + i] = srcSidecar[src_offset + i]
            
    # Voxels in dstGrid not present in srcGrid are left untouched [S1, unofficial]
```

## Subtopics

### Sidecar Update via Inject
This is the primary implementation of the injection operator [S1, unofficial]. It is defined as the operation that copies data from a source sidecar to a destination sidecar for voxels present in the intersection of two Index-Grid topologies, leaving other destination data untouched [S1, unofficial]. It is used in MeshToGrid implementations to store UDF values in a sidecar alongside a sparse index grid [S1, unofficial]. It leverages warp-level parallelism for leaf nodes with the same origin [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of active voxels in the intersection of the source and destination grids, optimized by warp-level parallelism [S1, unofficial].
*   **Memory Efficiency:** High. By storing only active voxel data (compactness) and using sequential access, it minimizes memory bandwidth usage compared to legacy block-based approaches [S1, unofficial].
*   **Performance:** Demonstrated in large-scale voxelization (e.g., 2.8M-triangle mesh generating 9.88B active voxels in 3.24s) and fluid simulation [S1, unofficial].
*   **Strengths:** Maximizes memory coalescing, especially when one topology is a subset of the other. Eliminates thread divergence associated with hierarchical traversal [S1, unofficial].
*   **Limitations:** Requires the Voxel-Sequential Access Paradigm (VBM) to be active. Relies on the guarantee that active voxel data is sequential within leaf nodes [S1, unofficial].

## Background
This method was introduced as part of enhancements to NanoVDB by NVIDIA Research (Sifakis et al.) in a 2026 preprint [S1, unofficial]. It addresses the need for efficient dynamic sparse grid evolution in GPU-focused workloads, specifically supporting applications like large-scale voxelization, fluid simulation (ghost fluid method), and reality capture pipelines (TSDF/ESDF fusion) [S1, unofficial]. It builds on the Index-Grid abstraction and the VoxelBlock-Manager [S1, unofficial].

## Sources
[S1] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
