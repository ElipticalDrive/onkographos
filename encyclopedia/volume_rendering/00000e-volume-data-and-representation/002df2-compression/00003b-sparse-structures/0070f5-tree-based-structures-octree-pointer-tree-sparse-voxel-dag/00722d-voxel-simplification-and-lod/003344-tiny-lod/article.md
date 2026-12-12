# Tiny LOD

## Overview
Tiny LOD constructs a hierarchical level-of-detail (LOD) tree from an input voxel dataset to reduce rendering complexity [S1, unofficial]. It solves the problem of managing large volumetric fields by aggregating voxels into coarser representations controlled by a configurable base LOD value and a merge filter flag [S1, unofficial].

## How it works
Tiny LOD processes an inner data structure of voxel splats into a hierarchical LOD tree, followed by opacity encoding and chunk tree assembly [S1, unofficial].

**Inputs and Outputs**
*   **Input:** An inner data structure containing voxel splats [S1, unofficial].
*   **Parameters:** `lod_base` (f32) serves as the base value for LOD computation [S1, unofficial]. `merge_filter` (bool) controls whether a merge filter is applied during LOD tree computation [S1, unofficial]. `log_callback` is a function for logging progress or errors [S1, unofficial].
*   **Output:** A computed LOD structure with encoded opacity values and an associated chunk tree starting at index 0 [S1, unofficial].

**Data Structures**
The method uses an inner data structure for raw voxel splats and produces a computed LOD structure [S1, unofficial]. The final output includes a chunk tree starting at index 0 [S1, unofficial]. Exact memory layouts, bit-packing schemes, or node field definitions are not specified in the sources [S1, unofficial].

**Steps**
1.  Remove invalid splats from the inner data structure [S1, unofficial].
2.  Compute the level-of-detail tree using the `tiny_lod` library, passing the inner data, `lod_base`, `merge_filter`, and a log callback [S1, unofficial].
3.  Encode the opacity values for the computed LOD structure [S1, unofficial].
4.  Build the chunk tree starting at index 0 with a log callback [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tiny_lod_pipeline(inner_data, lod_base, merge_filter, log_callback):
    # Step 1: Remove invalid splats
    valid_splats = [voxel for voxel in inner_data if voxel.is_active]
    
    # Step 2: Compute LOD tree
    # The sources specify using the tiny_lod library for hierarchical aggregation [S1, unofficial]
    lod_structure = compute_lod_hierarchy(valid_splats, lod_base, merge_filter, log_callback)
    
    # Step 3: Encode opacity
    encoded_structure = quantize_and_store_opacity(lod_structure)
    
    # Step 4: Build chunk tree
    chunk_tree = link_nodes_into_chunks(start_index=0, lod_data=encoded_structure, log_callback=log_callback)
    
    return chunk_tree

def compute_lod_hierarchy(data, lod_base, merge_filter, log_callback):
    # External library call per sources [S1, unofficial]
    return library_tiny_lod_compute(data, lod_base, merge_filter, log_callback)

def quantize_and_store_opacity(lod_structure):
    # Standard opacity compression/encoding operation [G]
    return {node: compress(node.opacity) for node in lod_structure.nodes}

def link_nodes_into_chunks(start_index, lod_data, log_callback):
    # Standard tree assembly operation [G]
    chunk_tree = NodeArray(size=start_index + len(lod_data.nodes))
    for i, node in enumerate(lod_data.nodes):
        chunk_tree[start_index + i] = node
    return chunk_tree
```

**Edge Cases and Pitfalls**
*   Invalid splats must be filtered in Step 1 to prevent processing errors or artifacts [S1, unofficial].
*   `lod_base` is a 32-bit float; extreme values may affect tree granularity or cause precision issues relative to the voxel grid scale [S1, unofficial].
*   The exact behavior and performance impact of `merge_filter` are not detailed in the sources [S1, unofficial].

## Subtopics

### [Trilinear Evaluation on Compressed Trees](7074-trilinear-evaluation-on-compressed-trees.md)
This method evaluates a signal value at an arbitrary point $\mathbf{x}$ within a compressed tree structure, supporting trilinear filtering and adaptive traversal. It serves as the evaluation engine for the Compressed Random-Access Tree (CRAT) framework, enabling fine-grain random queries required by rendering algorithms. Unlike block-based decompression schemes (e.g., DXT1) that rely on specialized hardware, this method uses adaptive tree traversal to reconstruct data on the fly, trading raw decompression speed for spatial coherence and high-quality filtering.

### [LODTree Storage Layout](16362-lodtree-storage-layout.md)
LODTree Storage Layout is a sparse, multi-resolution data structure designed to store voxel-based simulation data with minimal storage overhead while supporting efficient level-of-detail traversal. It solves the problem of managing large volumetric datasets by organizing cells into a hierarchy where coarser levels represent aggregated regions of finer levels. It is distinct from its sibling [Trilinear Evaluation on Compressed Trees](7074-trilinear-evaluation-on-compressed-trees.md) by explicitly structuring the storage around a fixed expansion series to bound the overhead, rather than relying on general compression codecs.

### Bhatt LOD
**Steps**
1.  Remove invalid splats from the inner data structure [S1, unofficial].
2.  Compute the level-of-detail tree using the `bhatt_lod` library, passing the inner data, `lod_base`, and a log callback [S1, unofficial].
3.  Encode the opacity values for the computed LOD structure [S1, unofficial].
4.  Build the chunk tree starting at index 0 with a log callback [S1, unofficial].

**Parameters**
*   `lod_base` (f32): The base value for LOD computation [S1, unofficial].

### High LOD Approximation
**Definition**
The highest LOD level that retains local detail by using smaller subdivision blocks for dense nodes and per-voxel mapping for sparse nodes [S2, unofficial].

**Steps**
1.  For dense leaf nodes: Subdivide into 2x2x2 blocks, aggregating every 8 adjacent voxels into a single Gaussian [S2, unofficial].
2.  For dense leaf nodes: Average the scalar values of the 8 voxels to compute the Gaussian’s opacity [S2, unofficial].
3.  For dense leaf nodes: Transform the block center in index space (offset by voxelSize) into world space to serve as the Gaussian’s position [S2, unofficial].
4.  For dense leaf nodes: Set covariance to be axis-aligned and correspond to the full voxel size along each axis [S2, unofficial].
5.  For non-dense leaf nodes: Treat at per-voxel level, converting each active voxel individually into a Gaussian primitive [S2, unofficial].
6.  For non-dense leaf nodes: Use voxel center (offset by half the voxelSize) as the mean and opacity taken directly from the voxel value [S2, unofficial].
7.  For non-dense leaf nodes: Set Gaussian radii to half the voxel size [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity**
Not given in the sources [S1, unofficial].

**Measured Performance**
Not given in the sources [S1, unofficial].

**Strengths and Limitations**
*   **Strengths:** The method provides a configurable pipeline where `lod_base` and `merge_filter` control tree granularity and node aggregation [S1, unofficial].
*   **Limitations:** The internal behavior and performance characteristics of the underlying `tiny_lod` library are not disclosed [S1, unofficial].

**When to Use**
Not specified in the sources.

## Background
Tiny LOD is associated with the `sparkjsdev/spark` project, a JavaScript-based volumetric rendering library [S1, unofficial]. It was developed as part of a broader effort to enable efficient real-time rendering of large volumetric datasets in web environments [S1, unofficial]. The method is distinct from academic approaches like the 3D Gaussian Particle Approximation of VDB Datasets, which focuses on scientific visualization using Gaussian splats [S2, unofficial].

## Sources
[S1] sparkjsdev/spark, https://github.com/sparkjsdev/spark, fetched 2026-10-27 (unofficial)
[S2] 3D Gaussian Particle Approximation of VDB Datasets: A Study for Scientific Visualization, https://www.emergentmind.com/papers/2504.04857, fetched 2026-10-29 (unofficial)
