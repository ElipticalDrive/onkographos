# Implicit Octree Storage

Also called: Implicit Order Storage

## Overview
Implicit Octree Storage is a memory-efficient serialization technique for sparse voxel octrees that eliminates explicit node pointers by storing the tree structure in a linear array sorted in an implicit order, such as breadth-first order [S1]. It solves the problem of high memory overhead associated with pointer-based tree structures, making it suitable for streaming or persistent storage of large volumetric datasets [S1]. Unlike [Compact pointer tree](844-compact-pointer-tree.md) which uses compacted pointers for efficient traversal, or [Sparse Voxel DAGs](2791-sparse-voxel-dags.md) which merge identical subtrees, this method prioritizes storage density over traversal speed, as the implicit ordering does not support efficient random access or traversal without reconstruction [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A fully constructed sparse voxel octree where each node contains metadata (e.g., occupancy, type) and potentially voxel data or child references [S1].
*   **Output:** A linear array (or byte stream) of node records, ordered according to a predefined implicit traversal sequence (typically breadth-first) [S1].

**Data Structures:**
The output is a contiguous array of node records [S1]. Each record contains:
1.  **Node Type/Flags:** A small integer or bitfield indicating if the node is a leaf, an internal node, or empty [G].
2.  **Data Payload:** For leaf nodes, the voxel value(s) (e.g., density, color) [G]. For internal nodes, this field may be unused or store aggregate statistics (e.g., min/max values) [G].
3.  **Implicit Index:** The position in the array serves as the unique identifier for the node [G].
4.  **Discard Pointers:** Do not store any child indices or parent pointers within the node record [S1].

**Numbered Steps:**
1.  **Traverse the Octree:** Perform a deterministic implicit ordering traversal (e.g., breadth-first search) starting from the root node [S1].
2.  **Append to Array:** For each node visited, append its metadata and data payload to the output array at the current index [S1].
3.  **Finalize:** The resulting array represents the complete tree structure [S1].

**Formulas:**
Not given in the sources for the general implicit order method. Specific implementations may use arithmetic to infer relationships, but the base method relies solely on array position [S1].

**Parameters:**
*   **Ordering Scheme:** Breadth-first is the primary example given [S1]. Other space-filling curves may be used to improve spatial locality, though not explicitly detailed in the primary source [S1][S4, unofficial].
*   **Node Size:** Determined by the precision of the voxel data and the number of flags required [G].

**Edge Cases and Pitfalls:**
*   **Traversal Efficiency:** The primary pitfall is that the implicit order is not suitable for efficient traversal [S1]. Random access or ray casting requires recalculating indices or rebuilding a pointer-based structure, which incurs significant computational cost [S1].
*   **Spatial Locality:** In some implicit linearizations, nodes that are adjacent in the array may be spatially distant in the 3D volume, leading to poor cache performance during traversal [S4, unofficial].
*   **Root Indexing:** Special care must be taken with the root node's index, as some arithmetic schemes use negative indices or offset bases [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def serialize_octree_implicit(root_node):
    """
    Serializes an octree into a linear array using breadth-first order.
    Assumes a Node class with fields: is_leaf, data, children (list of 8 nodes or None).
    """
    serialized_nodes = []
    queue = [root_node]
    
    while queue:
        current_node = queue.pop(0)
        
        # Append node record to linear array
        node_record = {
            'is_leaf': current_node.is_leaf,
            'data': current_node.data
        }
        serialized_nodes.append(node_record)
        
        # Enqueue children if internal node
        if not current_node.is_leaf:
            for child in current_node.children:
                if child is not None:
                    queue.append(child)
                    
    return serialized_nodes
```

## Subtopics

### [Bottom-up Octree Construction](1590-bottom-up-octree-construction.md)
Bottom-up octree construction is a spatial domain compression technique that organizes quantized volume data into an adaptive-resolution octree by recursively fusing neighboring voxels with identical values or low variance into macro voxels. It solves the problem of storing and processing large 3D scalar grids by reducing memory footprint and serving as an acceleration structure for ray tracing and isosurface extraction. Unlike top-down approaches, this method visits each data value only once, avoiding recalculations and offering approximately two times faster construction. It differs from [Min/Max Tree Construction](1623-min-max-tree-construction.md) by focusing on data consolidation and tree topology rather than static bounding volume acceleration, and from [Velasco and Torres](1623-min-max-tree-construction.md) by encapsulating actual individual voxels rather than eight-voxel cells.

### [Packed Tensor Representation](1611-packed-tensor-representation.md)
Packed Tensor Representation is a data layout technique used in volume rendering to store ray samples where the number of valid samples varies per ray, avoiding the memory inefficiency of fixed-size tensors with masks when large portions of space are empty. It packs per-sample data into a contiguous flattened tensor and stores metadata (start index and count) for each ray, enabling efficient batched processing. Unlike fixed-size storage or mask-based approaches, it eliminates padding for empty space, significantly reducing memory footprint.

### [Octree Volume Structure](1978-octree-volume-structure.md)
The Octree Volume Structure is a sparse voxel storage format that eliminates explicit leaf nodes by storing parents of logical octree nodes, using "cap" nodes at the maximum depth and embedding scalar values directly within interior nodes. It solves the memory overhead of traditional octrees by removing leaf node structures and optimizing pointer storage, while simultaneously maintaining a min/max tree for ray traversal pruning. Unlike siblings such as [Compact Octree Memory Layout](2828-compact-octree-memory-layout.md) which focus on generic storage efficiency, this method integrates the compression format with the acceleration structure for ray tracing, specifically optimizing for point location and neighbor finding via precomputed hashing arrays.

### [Octree Volume Compression](1979-octree-volume-compression.md)
Octree Volume Compression is a lossless (and optionally lossy) technique for compressing volumetric data by converting a structured grid into an octree structure. It reduces memory consumption by consolidating voxels with zero variance into single nodes, yielding a typical compression factor of 3 to 5. It distinguishes itself from sibling methods by explicitly integrating iso-range clamping to further reduce isovalue spread before tree construction.

### [Sparse Voxel Octree Attribute Encoding (Neighbor)](2641-sparse-voxel-octree-attribute-encoding-neighbor.md)
This method compresses volumetric attributes stored in a Sparse Voxel Octree (SVO) by encoding attribute values as deltas relative to the attributes of spatially adjacent neighbors. It solves the problem of high storage and bandwidth costs for dense attribute data by leveraging spatial coherence. It sets itself apart from [SVO Attribute Compression via Parent Delta Encoding](13266-svo-attribute-compression-via-parent-delta-encoding.md) by using direct 3D spatial neighbors rather than hierarchical parent nodes.

### [SVO Node Encoding](2705-svo-node-encoding.md)
SVO Node Encoding is a compact binary serialization format for Sparse Voxel Octrees (SVO) that stores node type, child pointers, and voxel attributes in a single 32-bit integer. It eliminates explicit null pointers and reduces memory overhead by packing hierarchical data into a contiguous little-endian array with a fixed header.

### [Sparse Voxel Octree Structure Encoding/Decoding](3012-sparse-voxel-octree-structure-encoding-decoding.md)
This method provides the CPU-side algorithms to encode and decode the structural topology of a Sparse Voxel Octree (SVO). It serializes the octree hierarchy into a byte stream or file, supporting optional padding to a maximum Morton code depth and incremental compression.

### [Hierarchical Data Structure Storage](3333-hierarchical-data-structure-storage.md)
Hierarchical Data Structure Storage is a method for organizing illumination samples in participating media into a spatial hierarchy to accelerate rendering when lighting conditions change. It solves the problem of efficiently storing and traversing complex scattering data by grouping samples into a tree structure, allowing for fast updates and localized recomputation. It is distinguished from sibling methods like [Packed Tensor Representation](1611-packed-tensor-representation.md) by its explicit separation of single and multiple scattering into two parallel tree structures, which increases data locality at the cost of structural redundancy.

### [Sparse Volume Data Structures](6804-sparse-volume-data-structures.md)
Sparse Volume Data Structures is a family of hybrid volume data structures that decompose a 3D volume into cubic bricks of side length $m$ (a power of two), assigning each brick one of four elemental node types (empty, voxel list, pointer octree, or dense) based on local sparsity to minimize memory consumption.

### [Multi-Resolution Volumetric Mapping with Haar Wavelets](18656-multi-resolution-volumetric-mapping-with-haar-wavelets.md)
Multi-Resolution Volumetric Mapping with Haar Wavelets maintains a 3D occupancy map by performing sensor updates directly in a compressed wavelet domain, thereby avoiding the computational overhead of decompression and recompression cycles. It solves the problem of efficient, consistent multi-resolution storage by leveraging the orthogonality of the Haar basis to ensure all resolution levels remain synchronized without manual maintenance passes. Unlike tree-based frameworks like Octomap or Supereight that require upward or downward propagation to synchronize hierarchy levels, this method implicitly synchronizes all levels at once through the linear properties of the wavelet transform.

### Out-of-Core Octree Storage
Out-of-Core Octree Storage is a method for managing large octree datasets that do not fit into main memory by storing the volume octree in an out-of-core structure, such as Berkeley DB, and applying lossless compression using libraries like LZO [S2]. It enables the visualization of massive volumetric datasets (e.g., human musculoskeletal systems) by paging data in and out of memory as needed [S2].

### Integral Octree
Integral Octree is a data structure that attempts to preserve properties from both "Octree Max/Min" and "Integral Volumes" [S3]. It stores the sum of leaf values in internal nodes to allow constant-time volume sum queries [S3]. However, it consumes more memory for saving leaves into a 1D-array and is more affected by low-level noise than Octree Max/Min because it checks the sum of leaves rather than just the max value [S3]. It must loop through all voxels at the edges of an empty branch to avoid generating holes [S3]. It is beneficial in multiresolution direct volumetric rendering and blurring the volume for noise removal [S3].

### Linear Octree with Parent/Child Index Arithmetic
Linear Octree with Parent/Child Index Arithmetic is a method to store an octree hierarchy in a linear array without pointers, inferring parent-child relationships via integer arithmetic on node indices [S4, unofficial]. The parent of node $n$ is calculated as $P(n) = \lfloor n / 8 \rfloor - 1$, and child $c$ of node $n$ is $C(n, c) = (n + 1) \times 8 + c$ [S4, unofficial]. A pitfall is that nodes near each other in the linear list have wildly different spatial locations, making spatial locality poor and preventing direct calculation of index from coordinate [S4, unofficial].

### Octree Point Storage
Octree Point Storage decomposes the volume into a spatial octree and maintains a list of voxels in each node to provide depth sorting on the node-level [S5, book]. This allows for efficient culling of points based on their density value during rendering [S5, book].

## Operating characteristics
*   **Time Complexity:** Construction is $O(N)$ where $N$ is the number of nodes, as it involves a single traversal [S1]. Traversal is inefficient, potentially $O(N)$ or worse depending on the need to reconstruct pointers or search the array, making it unsuitable for real-time rendering without preprocessing [S1].
*   **Memory Complexity:** Memory usage is minimized to the size of the node data itself, eliminating the overhead of pointers (typically 4-8 bytes per node) [S1]. This results in significant storage savings, especially for deep trees [S1].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Minimal memory footprint; suitable for streaming and persistent storage; simple serialization [S1].
*   **Limitations:** Poor traversal performance; not suitable for dynamic updates or real-time ray casting without reconstruction; potential cache misses due to poor spatial locality in some linearizations [S1][S4, unofficial].
*   **When to use:** Archiving, streaming, or storage of static volumetric data where traversal speed is not critical [S1].
*   **When not to use:** Real-time rendering, dynamic scene updates, or applications requiring frequent random access to tree nodes [S1].

## Background
Implicit Octree Storage was proposed by Schnabel and Klein [2006] to decrease the memory consumption of point clouds discretized into an octree with $4096^3$ resolution [S1]. It is related to the work by Webber and Dillencourt [1989] on merging common subtrees in quadtrees [S1]. The method is part of the broader family of sparse voxel structures used in volume rendering and geometric processing [G].

## Sources
[S1] High resolution sparse voxel DAGs, https://www.researchgate.net/publication/262367808_High_resolution_sparse_voxel_DAGs, fetched 2026-10-27
[S2] Towards Advanced Volumetric Display of the Human Musculoskeletal System, https://doi.org/10.2312/localchapterevents/italchap/italianchapconf2008/021-025, fetched 2026-10-26
[S3] A Comparative Study about Data Structures Used for Efficient Management of Voxelised Full-Waveform Airborne LiDAR Data during 3D Polygonal Model Creation, https://doi.org/10.3390/rs13040559, fetched 2026-10-26
[S4] Weekend Project – Voxel Octree – Bit-Hacks Pixel Dungeon, https://bit-hack.net/2014/05/04/weekend-project-voxel-octree-2/, fetched 2026-10-24 (unofficial)
[S5] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
