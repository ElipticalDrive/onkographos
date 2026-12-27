# Sparse Voxel Storage and Chunking
## Overview
Sparse Voxel Storage and Chunking is a family of data structures for volumetric data that allocate memory only for non-empty regions, typically organizing voxels into fixed-size blocks to improve cache locality and query performance [G]. It solves the memory inefficiency of dense grids where most voxels are empty [G]. Unlike sibling methods that map individual voxels directly to hash tables or use pure pointer-based octrees, this family groups voxels into structured blocks for bulk operations and hierarchical traversal [G]. See [Sparse Voxel Grid](8021-sparse-voxel-grid.md), [Sparse Voxel Chunk Indexing](8606-sparse-voxel-chunk-indexing.md), [OpenVDB Volume Grid Storage](14574-openvdb-volume-grid-storage.md), and [Sparse Chunk Storage (HashMap + 3D Array)](20101-sparse-chunk-storage-hashmap-3d-array.md) for specific implementations [G].

## Shared principles
All methods in this family share the following mechanisms [G]:
1. **Spatial Partitioning:** The 3D integer coordinate space is divided into fixed-size blocks [G]. A global coordinate $(x, y, z)$ is decomposed into a block coordinate $(cx, cy, cz)$ and local coordinates $(lx, ly, lz)$:
   $$ cx = \lfloor x / S_x \rfloor, \quad cy = \lfloor y / S_y \rfloor, \quad cz = \lfloor z / S_z \rfloor $$
   $$ lx = x \bmod S_x, \quad ly = y \bmod S_y, \quad lz = z \bmod S_z $$
   where $S_x, S_y, S_z$ are the dimensions of the block [G].
2. **Sparse Activation:** Blocks (chunks/tiles) are only allocated or indexed if they contain active (non-background) data [G]. Empty blocks are implicitly represented by the absence of a pointer or a null entry in the global index structure [G].
3. **Local Indexing:** Within an active block, voxels are stored in a contiguous linear buffer [G]. The offset of a local voxel is computed using row-major linearization:
   $$ \text{offset} = (lz \cdot S_y + ly) \cdot S_x + lx $$
   [G].
4. **Global Mapping:** A global index structure maps block coordinates to the memory location of the block's data [G]. This structure varies by child method (e.g., hash map, array, or tree) [G].

## Subtopics

### [Sparse Voxel Grid](8021-sparse-voxel-grid.md)
A sparse voxel grid stores active voxels as a flat list of coordinate-value pairs. It solves the problem of excessive memory consumption by discarding empty space but relies on external accelerated data structures (like hash tables or trees) for efficient querying, as linear search is $O(N)$. It is chosen when the dataset is extremely sparse and irregular, or when simplicity of implementation is prioritized over traversal speed.

### [Sparse Voxel Chunk Indexing](8606-sparse-voxel-chunk-indexing.md)
This method partitions the grid into fixed-size $8 \times 8 \times 8$ blocks. Each block contains a 512-bit bitmask for occupancy tracking and cumulative counts for fast local indexing into a linear voxel buffer. It solves the memory overhead of dense grids while providing $O(1)$ lookup time for active voxels without external hash tables. It is chosen when deterministic memory layout and fast random access are required, particularly for GPU ray tracing.

### [OpenVDB Volume Grid Storage](14574-openvdb-volume-grid-storage.md)
OpenVDB uses a multi-level tile hierarchy where uniform regions are represented by a single value (tile) rather than individual voxels. It solves the memory inefficiency of storing individual values for every voxel in large grids by employing tiling and active status flags. It is chosen for fluid simulation and VFX pipelines where large uniform regions are common and interoperability with industry-standard tools is required.

### [Sparse Chunk Storage (HashMap + 3D Array)](20101-sparse-chunk-storage-hashmap-3d-array.md)
This method stores voxel data in a two-level hierarchy: a global hash map maps 3D chunk coordinates to local 3D arrays (chunks). It enables sparse, unbounded storage with fast local access. It is chosen for dynamic environments like game engines where chunks are loaded/unloaded on demand, and the hash map allows for efficient sparse allocation without pre-allocating a large array.

### Voxel Cluster Data Model
A data model for storing voxels in clusters of $8^3$, using two representations: a single-bit occupancy grid for visibility buffer generation and an 8-bit index grid for shading [S1, unofficial]. Voxels are stored in clusters of size $8^3$ [S1, unofficial]. For visibility buffer generation, a single-bit representation per voxel is used (1 for solid, 0 for air) [S1, unofficial]. For shading, a second cluster representation stores an 8-bit index per voxel pointing into a material LUT [S1, unofficial]. Each voxel in a cluster is indexed using 9 bits, and each cluster is indexed using 31 bits [S1, unofficial]. The Material LUT size is up to 256 entries, containing properties like albedo and roughness [S1, unofficial]. Object extents are always a multiple of 8 voxels in each dimension [S1, unofficial]. Cluster indexing uses relative x, y, and z offset indices within an object [S1, unofficial]. Object metadata includes transform, index of first cluster, and number of clusters in each axis-direction [S1, unofficial]. Material LUT reuse is handled via an index into an array of LUTs to avoid duplication [S1, unofficial]. Visibility cluster data occupies $8^3$ bits, while shading cluster data occupies $8^3 \times 8$ bits [S1, unofficial].

### Topological Post-Processing
A final stage of the pipeline that performs global bookkeeping for sparse grids [S2, unofficial]. It computes a final prefix sum across newly populated leaf bit-masks to assign a unique voxel offset to every leaf node [S2, unofficial]. This count provides the total active voxel population and defines the size of the linearized data sidecar [S2, unofficial]. A parallel reduction updates the index-space bounding boxes and computes the grid checksum, leaving the grid fully compliant with the NanoVDB specification [S2, unofficial].

## Background
The concept of sparse voxel storage originated from the need to render high-resolution volumetric data without the prohibitive memory costs of dense grids [G]. Early implementations used flat lists with hash tables or trees for acceleration [G]. The tg engine utilizes a Voxel Cluster Data Model with Vulkan for rendering [S1, unofficial]. The NanoVDB specification pipeline includes topological post-processing with prefix sums across leaf bit-masks and morphological dilation for boundary voxels [S2, unofficial].

## Sources
[S1] torben-gross/tg, https://github.com/torben-gross/tg, fetched 2026-10-26 (unofficial)
[S2] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
