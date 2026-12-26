# Implicit Octree Storage

Also called: Implicit Order Storage

## Overview
Implicit Octree Storage is a serialization technique that eliminates explicit node pointers by storing a sparse voxel octree hierarchy in a linear array using a deterministic traversal order [S1]. It solves the memory overhead of pointer-based trees for streaming and out-of-core storage scenarios [S1]. Unlike sibling methods that use relative offsets or compacted pointer arrays, it trades traversal speed for a minimal storage footprint by relying on a fixed visitation sequence [S1].

## How it works
### Inputs and outputs
- **Input:** A fully constructed sparse voxel octree [G].
- **Output:** A contiguous linear array of node records ordered by a deterministic traversal sequence, with all explicit child/parent pointers removed [S1].

### Data structures
The output is a flat array where each element represents an octree node [S1]. Each record stores structural metadata (e.g., node type, child count) and volumetric data (e.g., scalar values or color) [G]. Exact field sizes, bit-packing schemes, and record layouts are not given in the sources.

### Steps
1. **Traverse:** Perform a deterministic tree traversal, typically breadth-first, visiting every internal and leaf node exactly once [S1].
2. **Serialize:** Append each node's metadata and data payload to the linear array in strict visitation order [S1].
3. **Omit Pointers:** Exclude any child indices, parent pointers, or spatial coordinates from the serialized records; hierarchical relationships are recovered solely from the array index and traversal logic [S1].

### Formulas
The array index $i$ directly encodes the node's position in the traversal sequence. For complete (padded) octrees stored in breadth-first order, parent-child arithmetic can be applied: $P(n) = \lfloor n / 8 \rfloor - 1$ and $C(n, c) = (n + 1) \times 8 + c$, where $n$ is the parent node index, $c \in [0, 7]$ is the child index, and the root resides at index $-1$ [S4, unofficial]. However, for general sparse octrees with variable child counts, these arithmetic formulas do not apply; traversal requires parsing the serialized metadata to determine how many children follow each node [G].

### Parameters
- **Traversal Order:** Breadth-first is the standard implicit order [S1].
- **Compression:** Often combined with lossless compression (e.g., LZO) for out-of-core variants [S2].
- **Typical Values:** Not given in the sources.

### Edge cases and pitfalls
- **Traversal Inefficiency:** The structure is explicitly not suitable for efficient ray traversal or real-time rendering without reconstructing pointers or using specialized stack-based parsers [S1].
- **Coordinate Mapping:** Direct index calculation from 3D coordinates $(x, y, z)$ is impossible without a precomputed spatial hash or full traversal, as the linear array lacks spatial locality [S4, unofficial].
- **Dynamic Updates:** Insertion or deletion of nodes requires shifting subsequent array elements, making dynamic updates expensive [G].

## Subtopics

### [Bottom-up Octree Construction](1590-bottom-up-octree-construction.md)
Organizes quantized volume data into an adaptive octree by recursively fusing neighboring voxels with identical values or low variance into macro voxels. It sets itself apart by visiting each data value only once for approximately two times faster construction compared to top-down approaches, and by encapsulating actual individual voxels rather than eight-voxel cells. Choose it when rapid tree construction and memory reduction for scalar grids are prioritized over static bounding volume acceleration.

### [Packed Tensor Representation](1611-packed-tensor-representation.md)
Stores ray samples in a contiguous flattened tensor with per-ray metadata (start index and count) to handle variable valid sample counts. It sets itself apart by eliminating padding for empty space, unlike fixed-size tensors or mask-based approaches. Choose it for efficient batched processing of sparse ray data.

### [Octree Volume Structure](1978-octree-volume-structure.md)
Eliminates explicit leaf nodes by storing parents of logical octree nodes, using "cap" nodes at maximum depth and embedding scalar values in interior nodes. It sets itself apart by integrating compression with ray-tracing acceleration and optimizing point location via precomputed hashing arrays. Choose it when minimizing memory overhead while maintaining fast traversal and neighbor finding.

### [Octree Volume Compression](1979-octree-volume-compression.md)
Compresses volumetric data by converting structured grids into octrees and consolidating zero-variance voxels. It sets itself apart by explicitly integrating iso-range clamping before tree construction to reduce isovalue spread. Choose it for lossless or lossy compression yielding 3 to 5× size reduction.

### [Sparse Voxel Octree Attribute Encoding (Neighbor)](2641-sparse-voxel-octree-attribute-encoding-neighbor.md)
Compresses volumetric attributes by encoding values as deltas relative to spatially adjacent neighbors. It sets itself apart from parent-delta methods by using direct 3D spatial neighbors rather than hierarchical nodes. Choose it when leveraging spatial coherence to reduce attribute bandwidth.

### [SVO Node Encoding](2705-svo-node-encoding.md)
Serializes node type, child pointers, and voxel attributes into a single 32-bit integer packed into a contiguous little-endian array. It sets itself apart by eliminating explicit null pointers and reducing memory overhead. Choose it for compact binary serialization of SVOs.

### [Sparse Voxel Octree Structure Encoding/Decoding](3012-sparse-voxel-octree-structure-encoding-decoding.md)
Provides CPU-side algorithms to serialize octree topology into byte streams or files, supporting optional padding and incremental compression. It sets itself apart by focusing on structural topology rather than data compression. Choose it for file I/O and hierarchical reconstruction.

### [Hierarchical Data Structure Storage](3333-hierarchical-data-structure-storage.md)
Organizes illumination samples in participating media into a spatial hierarchy to accelerate rendering under changing lighting. It sets itself apart by explicitly separating single and multiple scattering into two parallel tree structures. Choose it when fast localized recomputation of scattering data is required.

### [Sparse Volume Data Structures](6804-sparse-volume-data-structures.md)
Decomposes 3D volumes into cubic bricks of side length $m$ (power of two), assigning each brick one of four node types (empty, voxel list, pointer octree, or dense) based on local sparsity. It sets itself apart by using a hybrid brick-based approach rather than pure voxel trees. Choose it for minimizing memory consumption in highly heterogeneous volumes.

### [Multi-Resolution Volumetric Mapping with Haar Wavelets](18656-multi-resolution-volumetric-mapping-with-haar-wavelets.md)
Maintains 3D occupancy maps by performing sensor updates directly in a compressed wavelet domain. It sets itself apart by implicitly synchronizing all resolution levels through linear wavelet properties, unlike tree frameworks requiring manual propagation. Choose it for efficient, consistent multi-resolution storage without recompression cycles.

#### Out-of-Core Octree Storage
Stores the volume octree in an out-of-core structure using Berkeley DB for large dataset management, with data losslessly compressed via LZO [S2]. Choose it when datasets exceed main memory capacity but random access via a database interface is required [S2].

#### Integral Octree
A data structure attempting to preserve properties from both “Octree Max/Min” and “Integral Volumes” by storing the sum of leaf values in internal nodes [S3]. It is beneficial for multiresolution direct volumetric rendering and noise removal, but consumes more memory for 1D-array leaf storage and is more affected by low-level noise than Octree Max/Min when the isolevel is below the noise threshold [S3]. It must loop through edge voxels of empty branches to avoid holes [S3].

#### Linear Octree with Parent/Child Index Arithmetic
Stores an octree hierarchy in a linear array without pointers, inferring relationships via integer arithmetic: $P(n) = \lfloor n / 8 \rfloor - 1$ and $C(n, c) = (n + 1) \times 8 + c$ [S4, unofficial]. Nodes contain a buffer pointer and voxel data [S4, unofficial]. Choose it for dense or padded trees, but note poor spatial locality prevents direct coordinate-to-index calculation [S4, unofficial].

#### Octree Point Storage
Decomposes the volume into a spatial octree and maintains a list of voxels in each node to provide depth sorting at the node level [S5, book]. Choose it for point-based rendering or splatting where node-level depth ordering is required [S5, book].

## Operating characteristics
- **Time Complexity:** Construction is $O(N)$ where $N$ is the number of nodes, assuming a single traversal [G]. Traversal is explicitly not suitable for efficient rendering or real-time ray casting due to the lack of direct pointer access [S1].
- **Memory Complexity:** $O(N)$ for the linear array, with a significantly smaller constant factor than pointer-based trees because pointer fields are eliminated [S1].
- **Performance:** Highly efficient for data streaming and file storage [S1]. Unsuitable for dynamic updates or real-time traversal without reconstruction [S1].
- **Strengths:** Minimal memory footprint, simple serialization, ideal for out-of-core storage [S1][S2].
- **Limitations:** Poor traversal performance, difficult to update dynamically, and lacks spatial locality for direct coordinate mapping [S1][S4, unofficial].

## Background
Implicit octree storage was proposed by Schnabel and Klein to decrease the memory consumption of point clouds discretized into octrees [S1]. It addresses the limitations of pointer-based structures in contexts where memory bandwidth and storage size are critical, such as streaming large datasets or out-of-core processing [S1].

## Sources
[S1] High resolution sparse voxel DAGs, https://www.researchgate.net/publication/262367808_High_resolution_sparse_voxel_DAGs, fetched 2026-10-27
[S2] Towards Advanced Volumetric Display of the Human Musculoskeletal System, https://doi.org/10.2312/localchapterevents/italchap/italianchapconf2008/021-025, fetched 2026-10-26
[S3] A Comparative Study about Data Structures Used for Efficient Management of Voxelised Full-Waveform Airborne LiDAR Data during 3D Polygonal Model Creation, https://doi.org/10.3390/rs13040559, fetched 2026-10-26
[S4] Weekend Project – Voxel Octree – Bit-Hacks Pixel Dungeon, https://bit-hack.net/2014/05/04/weekend-project-voxel-octree-2/, fetched 2026-10-24 (unofficial)
[S5] Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
