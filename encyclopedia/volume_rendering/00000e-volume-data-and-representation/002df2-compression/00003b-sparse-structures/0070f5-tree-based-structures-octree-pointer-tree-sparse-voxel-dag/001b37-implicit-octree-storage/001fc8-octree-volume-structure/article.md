# Octree Volume Structure

Also called: Cap node octree, Octree Volume Format

## Overview

The Octree Volume Structure is a sparse voxel storage format that eliminates explicit leaf nodes by storing parents of logical octree nodes, using "cap" nodes at the maximum depth and embedding scalar values directly within interior nodes [S2][S3]. It solves the memory overhead of traditional octrees by removing leaf node structures and optimizing pointer storage, while simultaneously maintaining a min/max tree for ray traversal pruning [S2][S7, unofficial]. Unlike siblings such as [Compact Octree Memory Layout](2828-compact-octree-memory-layout.md) which focus on generic storage efficiency, this method integrates the compression format with the acceleration structure for ray tracing, specifically optimizing for point location and neighbor finding via precomputed hashing arrays [S1][S4, unofficial].

## How it works

### Inputs and Outputs
- **Input**: A 3D rectilinear grid of scalar values (volume data).
- **Output**: An `OctreeData` structure containing arrays of `OctNode` pointers, a pointer to `OctCap` nodes, and precomputed hashing arrays [S2].

### Data Structures

The structure consists of three main components defined in the source [S1][S2][S3][S4, unofficial][S5, unofficial]:

1. **`OctreeData`**: The root container.
   - `int max_depth`: The maximum depth of the octree, $d_{max}$.
   - `OctNode* nodes[max_depth]`: An array of pointers to interior nodes. Indices $0$ to $d_{max}-2$ correspond to depths [S1]. Index $d_{max}-1$ is not used for interior nodes (caps are separate) [S1].
   - `OctCap* caps`: A pointer to the array of cap nodes at depth $d_{max}-1$.
   - `int child_bit_depth[max_depth]`: A precomputed array for hashing.
2. **`OctNode`**: Represents an interior node at depth $d < d_{max}-1$ [S2].
   - `T child_scalars[8]`: Stores scalar values for children that are scalar leaves. If a child is not a leaf, this value is unused/undefined [S3].
   - `T child_mins[8]`: Minimum scalar values of the 8 children (used for min/max tree pruning).
   - `T child_maxs[8]`: Maximum scalar values of the 8 children.
   - `unsigned int child_start`: A base index (or pointer offset) to the array of children (either other `OctNode`s or `OctCap`s) [S2].
   - `char child_offset[8]`: An array of 8 signed bytes. `child_offset[i]` is the offset from `child_start` to the $i$-th child. If `child_offset[i] == -1`, the $i$-th child is a scalar leaf (value stored in `child_scalars[i]`) [S2].
3. **`OctCap`**: Represents the parent of the finest-level voxels at depth $d_{max}-1$ [S2].
   - `T scalars[8]`: The 8 scalar values of the finest-level voxels. Caps always contain 8 scalars and never have children [S2][S3][S4, unofficial].

*Note: The type `T` represents the scalar data type (e.g., `float`, `int16_t`) of the input volume.*

### Construction Algorithm

The structure is built bottom-up from the input 3D grid [S1][S2][S3][S7, unofficial].

1. **Determine Dimensions**:
   - Let $N$ be the smallest power of 2 that encompasses the largest dimension of the input volume [S7, unofficial].
   - Set maximum depth $d_{max} = \log_2(N)$ [S7, unofficial].
2. **Precompute Hashing Array**:
   - Compute `child_bit_depth` for all depths $d$ from $0$ to $d_{max}-1$:
     $$ \text{child\_bit\_depth}[d] = 1 \ll (d_{max} - d - 1) $$
   - This array allows constant-time bit masking for point location without arbitrary shifts [S1][S2][S4, unofficial].
3. **Initialize Caps**:
   - Assign groups of 8 voxels from the input 3D array to `OctCap` nodes at depth $d_{max}-1$ [S7, unofficial].
   - Each cap stores the 8 scalar values of its constituent voxels in `scalars[8]` [S1][S2][S3][S7, unofficial].
4. **Bottom-Up Consolidation**:
   - Iterate from depth $d = d_{max}-2$ down to $0$ [S2].
   - For each group of 8 children (which are either `OctCap`s or `OctNode`s from the previous level):
     - **Check for Scalar Leaf**: If all 8 children are identical scalar values (i.e., they are all scalar leaves or caps with identical scalars), consolidate them into a single scalar leaf in the parent [S2].
       - Set `child_offset[i] = -1` for the corresponding child index [S2].
       - Store the scalar value in `child_scalars[i]` [S3].
     - **Otherwise (Interior Child)**:
       - Set `child_offset[i]` to the relative offset of the child node from the parent's `child_start` [S2].
       - Compute `child_mins[i]` and `child_maxs[i]` as the minimum and maximum of the 8 children's values [S2]. *Note: Sources indicate the min/max tree considers the 8 child voxels and their forward-neighbors, effectively computing the min/max of 27 voxel values for pruning purposes* [S2][S7, unofficial].
       - Store the child's `child_start` and `child_offset` in the parent's arrays [S4, unofficial].
     - **Remove Consolidated Children**: When children consolidate into a parent, the corresponding child nodes are removed from memory to save space [S2][S7, unofficial].
5. **Finalize Root**:
   - The process continues recursively until the root node (depth 0) is complete [S1][S2][S7, unofficial].

### Point Location (Lookup)

To retrieve a scalar value at a specific 3D coordinate $(x, y, z)$ at a given depth, the algorithm uses the precomputed `child_bit_depth` array to avoid costly bit shifts [S4, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def point_locate(octdata, dest_x, dest_y, dest_z, depth, index):
    """
    Retrieve scalar value at (dest_x, dest_y, dest_z) starting from node at (depth, index).
    """
    while True:
        node = octdata.nodes[depth][index]
        child_bit = octdata.child_bit_depth[depth]
        
        # Determine child index (0-7) based on bits of dest coordinates
        # Using precomputed mask to avoid arbitrary shifts
        child_idx = 0
        if dest_x & child_bit:
            child_idx |= 4
        if dest_y & child_bit:
            child_idx |= 2
        if dest_z & child_bit:
            child_idx |= 1
            
        # Check if child is a scalar leaf
        if node.child_offset[child_idx] == -1:
            return node.child_scalars[child_idx]
        
        # If at depth dmax-2, the child is a Cap
        if depth == octdata.max_depth - 2:
            cap_index = node.child_start + node.child_offset[child_idx]
            cap = octdata.caps[cap_index]
            # The finest level bits are just the LSBs
            finest_child = ((dest_x & 1) << 2) | ((dest_y & 1) << 1) | (dest_z & 1)
            return cap.scalars[finest_child]
        
        # Move to next level
        index = node.child_start + node.child_offset[child_idx]
        depth += 1
```

### Pitfalls and Edge Cases

- **Performance of Bit Masks**: Early implementations used binary arithmetic masks and bit-counting to identify leaves, which required left-shifting by non-constant values, hampering performance. The final implementation uses explicit `child_offset` arrays to resolve this [S1][S3][S4, unofficial][S7, unofficial].
- **Min/Max Tree Calculation**: The min/max values stored in interior nodes are not just the min/max of the 8 immediate children, but must account for forward-neighbors to ensure correct ray traversal pruning (considering 27 voxel values) [S2][S7, unofficial].
- **Scalar Leaf Identification**: A child is identified as a scalar leaf if `child_offset` is `-1` [S2]. The value is retrieved from `child_scalars`, not from a separate node structure [S3][S4, unofficial].

## Subtopics

### [Octree Volume Ray Tracing](1990-octree-volume-ray-tracing.md)
Octree Volume Ray Tracing is a technique for interactive isosurface rendering of large compressed structured volumes by using a single octree structure that serves simultaneously as a lossless compression format for scalar data and an acceleration structure for ray traversal. It solves the problem of rendering multi-gigabyte volumes on commodity hardware by avoiding the memory overhead of separate acceleration structures (which can exceed 3x the data size) and the topological inaccuracies of mesh extraction methods. Unlike siblings such as [Compact Octree Memory Layout](2828-compact-octree-memory-layout.md) which focus on storage efficiency, this method integrates traversal and compression into a unified rendering pipeline.

### [Compact Octree Memory Layout](2828-compact-octree-memory-layout.md)
Compact Octree Memory Layout is a memory-efficient storage format for sparse voxel octrees that packs node validity and leaf status into a compact 16-bit header while using relative pointers to minimize address space overhead. It solves the problem of storing large, sparse 3D volumes without the memory bloat of full pointer arrays or the fragmentation of flat grids. It differs from standard pointer-based trees by using relative offsets and from flat grids by dynamically allocating space only for non-empty branches.

## Operating characteristics

- **Memory Efficiency**: By storing parents instead of leaves and using relative offsets (1 byte per child) instead of full pointers, the structure reduces memory overhead compared to standard octrees. Scalar leaves are embedded in parents, eliminating leaf node structures entirely [S3][S2][S4, unofficial].
- **Time Complexity**: Point location is $O(d_{max})$ with a small constant factor due to precomputed hashing arrays, avoiding arbitrary bit shifts [S4, unofficial]. Construction complexity is not given in the sources.
- **Pruning**: The embedded min/max tree allows for efficient ray traversal pruning, rejecting children without traversal if the ray's interval does not intersect the child's min/max range [S2][S7, unofficial].
- **Limitations**: The structure requires the volume dimensions to be powers of 2 (padded if necessary). It is optimized for scalar volumes; attribute encoding requires additional structures (see [Sparse Voxel Octree Attribute Encoding (Neighbor)](2641-sparse-voxel-octree-attribute-encoding-neighbor.md)) [S3].
- **Performance**: Coherent octree traversal performance was noted as a future work item in the original sources, suggesting potential for optimization in ray tracing scenarios [S2].

## Background

The Octree Volume Structure was introduced for the interactive isosurface ray tracing of large octree volumes [S1][S2][S3][S4, unofficial][S5, unofficial]. It builds upon earlier work on octree-based isosurface generation by Wilhelms and Van Gelder [S2][S3][S7, unofficial]. The format combines compression and acceleration into a single data structure to optimize point location and neighbor finding via precomputed hashing arrays [S1][S4, unofficial].

## Sources

[S1] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~wald/Publications/2006/OctIso/octiso.pdf, fetched 2026-10-27
[S2] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~knolla/octiso-rt06.pdf, fetched 2026-10-28
[S3] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://collections.lib.utah.edu/dl_files/1d/58/1d589a03a725c9d894a3866ad32f1386f0613f9d.pdf, fetched 2026-10-28
[S4] Interactive isosurface ray tracing of large octree volumes, https://www.researchgate.net/publication/310054812_Interactive_isosurface_ray_tracing_of_large_octree_volumes, fetched 2026-10-29 (unofficial)
[S5] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.researchgate.net/publication/261082346_Interactive_Isosurface_Ray_Tracing_of_Large_Octree_Volumes, fetched 2026-10-29 (unofficial)
[S6] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://pdfs.semanticscholar.org/aef9/6e0dd17920d0c70cbf0dd43f494cab1c0bcc.pdf, fetched 2026-10-28
[S7] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S8] PDF A Survey of Octree Volume Rendering Methods, https://www.sci.utah.edu/~knolla/octsurvey.pdf, fetched 2026-10-29 (unofficial)
