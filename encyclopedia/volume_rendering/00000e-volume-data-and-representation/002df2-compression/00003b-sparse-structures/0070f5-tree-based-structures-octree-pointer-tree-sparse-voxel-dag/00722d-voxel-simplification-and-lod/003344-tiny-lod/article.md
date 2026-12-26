# Tiny LOD
## Overview
Tiny LOD is a sparse voxel simplification method that constructs a hierarchical level-of-detail tree from input volumetric data [S1, unofficial]. It solves the problem of managing large volumetric datasets by aggregating voxels into a tree structure where coarser levels represent aggregated regions, enabling efficient traversal and rendering [S1, unofficial]. It is distinct from its sibling [Voxel Simplification for LOD](9737-voxel-simplification-for-lod.md) by explicitly using the `tiny_lod` library for tree computation and encoding opacity values for the resulting structure [S1, unofficial].

## How it works
**Inputs:**
- `inner_data`: The source volumetric data structure [S1, unofficial].
- `lod_base`: A floating-point value ($f32$) serving as the base threshold or resolution parameter for LOD computation [S1, unofficial].
- `merge_filter`: A boolean flag ($bool$) controlling whether a merge filter is applied during the LOD tree computation [S1, unofficial].
- `log_callback`: A function for logging progress or errors [S1, unofficial].

**Outputs:**
- A computed LOD tree structure [S1, unofficial].
- Encoded opacity values associated with the LOD structure [S1, unofficial].
- A chunk tree starting at index 0 [S1, unofficial].

**Data Structures:**
The method produces a hierarchical tree structure. The specific internal layout of the nodes (e.g., child pointers, metadata fields) is not detailed in the sources, but the structure supports traversal and opacity encoding [S1, unofficial]. The opacity values are explicitly encoded post-computation [S1, unofficial].

**Steps:**
1. **Remove Invalid Splats:** Process the `inner_data` to remove any invalid splats or voxels [S1, unofficial].
2. **Compute LOD Tree:** Invoke the `tiny_lod` library to compute the level-of-detail tree. Pass `inner_data`, `lod_base`, `merge_filter`, and `log_callback` as arguments [S1, unofficial].
3. **Encode Opacity:** Encode the opacity values for the computed LOD structure [S1, unofficial].
4. **Build Chunk Tree:** Construct the chunk tree, starting at index 0, using the `log_callback` [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
- `lod_base`: $f32$. The base value for LOD computation. Typical values are not specified in the sources [S1, unofficial].
- `merge_filter`: $bool$. Controls whether to apply a merge filter during LOD tree computation. Default behavior is not specified [S1, unofficial].

**Edge Cases and Pitfalls:**
- Invalid splats must be removed prior to tree construction to prevent errors in the `tiny_lod` library [S1, unofficial].
- The sources do not specify how `lod_base` scales with resolution or data density [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_tiny_lod(inner_data, lod_base, merge_filter, log_callback):
    # Step 1: Remove invalid splats from the inner data structure
    cleaned_data = inner_data  # Implementation not given in the sources.
    
    # Step 2: Compute the level-of-detail tree using the tiny_lod library
    lod_tree = None  # External library call: tiny_lod.compute(cleaned_data, lod_base, merge_filter, log_callback). Implementation not given in the sources.
    
    # Step 3: Encode the opacity values for the computed LOD structure
    encoded_opacities = None  # Implementation not given in the sources.
    
    # Step 4: Build the chunk tree starting at index 0
    chunk_tree = None  # Implementation not given in the sources.
    
    return lod_tree, encoded_opacities, chunk_tree
```

## Subtopics

### [Trilinear Evaluation on Compressed Trees](7074-trilinear-evaluation-on-compressed-trees.md)
This method evaluates a signal value at an arbitrary point $\mathbf{x}$ within a compressed tree structure, supporting trilinear filtering and adaptive traversal. It serves as the evaluation engine for the Compressed Random-Access Tree (CRAT) framework, enabling fine-grain random queries required by rendering algorithms. Unlike block-based decompression schemes (e.g., DXT1) that rely on specialized hardware, this method uses adaptive tree traversal to reconstruct data on the fly, trading raw decompression speed for spatial coherence and high-quality filtering.

### [LODTree Storage Layout](16362-lodtree-storage-layout.md)
LODTree Storage Layout is a sparse, multi-resolution data structure designed to store voxel-based simulation data with minimal storage overhead while supporting efficient level-of-detail traversal. It solves the problem of managing large volumetric datasets by organizing cells into a hierarchy where coarser levels represent aggregated regions of finer levels. It is distinct from its sibling [Trilinear Evaluation on Compressed Trees](7074-trilinear-evaluation-on-compressed-trees.md) by explicitly structuring the storage around a fixed expansion series to bound the overhead, rather than relying on general compression codecs.

### Bhatt LOD
Bhatt LOD is a minor variant that uses the `bhatt_lod` library for tree computation [S1, unofficial]. It follows the same general pipeline as Tiny LOD but differs in the specific library used for the LOD tree generation step [S1, unofficial].
**Steps:**
1. Remove invalid splats from the inner data structure [S1, unofficial].
2. Compute the level-of-detail tree using the `bhatt_lod` library, passing the inner data, `lod_base`, and a log callback [S1, unofficial].
3. Encode the opacity values for the computed LOD structure [S1, unofficial].
4. Build the chunk tree starting at index 0 with a log callback [S1, unofficial].
**Parameters:**
- `lod_base`: $f32$. The base value for LOD computation [S1, unofficial].

### High LOD Approximation
High LOD Approximation is a variant that retains local detail by using smaller subdivision blocks for dense nodes and per-voxel mapping for sparse nodes [S2, unofficial]. It operates similarly to Medium LOD but uses $2\times2\times2$ blocks for dense leaves [S2, unofficial].
**Definition:** The highest LOD level that retains local detail by using smaller subdivision blocks for dense nodes and per-voxel mapping for sparse nodes [S2, unofficial].
**Steps:**
1. For dense leaf nodes: Subdivide into $2\times2\times2$ blocks, aggregating every 8 adjacent voxels into a single Gaussian [S2, unofficial].
2. For dense leaf nodes: Average the scalar values of the 8 voxels to compute the Gaussian’s opacity [S2, unofficial].
3. For dense leaf nodes: Transform the block center in index space (offset by `voxelSize`) into world space to serve as the Gaussian’s position [S2, unofficial].
4. For dense leaf nodes: Set covariance to be axis-aligned and correspond to the full voxel size along each axis [S2, unofficial].
5. For non-dense leaf nodes: Treat at per-voxel level, converting each active voxel individually into a Gaussian primitive [S2, unofficial].
6. For non-dense leaf nodes: Use voxel center (offset by half the `voxelSize`) as the mean and opacity taken directly from the voxel value [S2, unofficial].
7. For non-dense leaf nodes: Set Gaussian radii to half the voxel size [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources. The method relies on external libraries (`tiny_lod`, `bhatt_lod`) whose internal complexities are not detailed [S1, unofficial].

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
- Strengths: Enables efficient rendering of sparse volumetric data by reducing primitive count through regular grouping in dense regions while preserving detail in sparse regions (in High LOD variant) [S2, unofficial].
- Limitations: The specific internal layout of the nodes, performance characteristics, and default parameter behaviors are not detailed in the sources [S1, unofficial].

**When to use it and when not:**
Not given in the sources.

## Background
Tiny LOD originates from the `sparkjsdev/spark` project, an unofficial implementation of volumetric rendering techniques [S1, unofficial]. The method is part of a broader effort to optimize volumetric data for real-time rendering using sparse structures and LOD techniques [S1, unofficial]. The High LOD Approximation variant is described in the context of 3D Gaussian Particle Approximation of VDB Datasets for scientific visualization [S2, unofficial].

## Sources
[S1] sparkjsdev/spark, https://github.com/sparkjsdev/spark, fetched 2026-10-27 (unofficial)
[S2] 3D Gaussian Particle Approximation of VDB Datasets: A Study for Scientific Visualization, https://www.emergentmind.com/papers/2504.04857, fetched 2026-10-29 (unofficial)
