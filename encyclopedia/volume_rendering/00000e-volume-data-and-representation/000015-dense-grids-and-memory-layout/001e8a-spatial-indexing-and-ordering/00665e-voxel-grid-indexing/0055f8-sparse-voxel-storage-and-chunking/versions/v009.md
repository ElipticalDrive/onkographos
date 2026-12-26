# Sparse Voxel Storage and Chunking
## Overview
Sparse Voxel Storage and Chunking is a family of volume data representations that organize active voxels into fixed-size clusters or tiles to avoid the memory overhead of dense grids [S1, unofficial]. Unlike flat sparse lists, these methods group voxels into structured blocks (e.g., $8^3$ clusters or $8 \times 8 \times 8$ tiles) to enable compact storage, bit-parallel operations, and efficient coordinate-to-buffer mapping [S1, unofficial].

## Shared principles
All methods in this family share the following core mechanisms:
1. **Cluster/Tile Partitioning:** The 3D integer space is partitioned into fixed-size blocks [S1, unofficial]. Common sizes include $8^3$ clusters for visibility/shading models and $8 \times 8 \times 8$ tiles for hierarchical grids [S1, unofficial]. Some implementations use larger blocks like $32^3$ for general storage [S1, unofficial].
2. **Compact Linear Buffering:** Within each block, active voxels are stored in a contiguous linear array or bit-packed structure, mapping global coordinates to local offsets [S1, unofficial].
3. **Active Status & Indexing:** Blocks track active voxels using occupancy grids (e.g., single-bit masks) or index grids (e.g., 8-bit material indices), allowing queries to skip empty regions [S1, unofficial].
4. **Coordinate Mapping:** Global integer coordinates $(x, y, z)$ are mapped to block coordinates via integer division and to local offsets via modulo arithmetic and stride multiplication [S1, unofficial]. The standard mapping formulas are:
   $$ cx = \lfloor x / S_x \rfloor, \quad cy = \lfloor y / S_y \rfloor, \quad cz = \lfloor z / S_z \rfloor $$
   $$ offset = ((z \bmod S_z) \cdot S_y + (y \bmod S_y)) \cdot S_x + (x \bmod S_x) $$
   where $S_x, S_y, S_z$ are the chunk dimensions [S1, unofficial].

## Subtopics

### [Sparse Voxel Grid](8021-sparse-voxel-grid.md)
A flat list of active voxel coordinates and data, accelerated by a hash table or tree. It differs from chunk-based methods by lacking spatial locality optimization, relying entirely on the acceleration structure for query performance. Choose this for simple, unbounded sparse datasets where chunk overhead is unjustified.

### [Sparse Voxel Chunk Indexing](8606-sparse-voxel-chunk-indexing.md)
Organizes active voxels into fixed $8 \times 8 \times 8$ chunks using bitmasks and cumulative counts to map global coordinates to a linear buffer. It preserves spatial coherence better than hash-based grids and avoids fixed per-block overhead by allocating only observed active voxels. Choose this for high-performance ray marching where bit-parallel operations are beneficial.

### [OpenVDB Volume Grid Storage](14574-openvdb-volume-grid-storage.md)
A hierarchical structure using $8 \times 8 \times 8$ tiles with active status flags and a global grid transform. It distinguishes itself by supporting homogeneous regions (storing a single value for a tile) and integration with affine transforms. Choose this for fluid simulation and VFX pipelines requiring topology merging and standard OpenVDB compatibility.

### [Sparse Chunk Storage (HashMap + 3D Array)](20101-sparse-chunk-storage-hashmap-3d-array.md)
Uses a global hash map to map chunk coordinates to contiguous 3D arrays (typically $32^3$). It solves the problem of efficient storage for unbounded voxel worlds while maintaining fast local access. Choose this for general-purpose voxel engines where chunk size flexibility and simple hashing are preferred over bit-parallel indexing.

### Voxel Cluster Data Model
A data model for storing voxels in $8^3$ clusters, using two representations: a single-bit occupancy grid for visibility buffer generation and an 8-bit index grid for shading [S1, unofficial].
*   **Storage**: Visibility clusters store 1 bit per voxel; shading clusters store 8 bits per voxel (index into a Material LUT) [S1, unofficial].
*   **Indexing**: Each voxel in a cluster is indexed using 9 bits; each cluster is indexed using 31 bits [S1, unofficial].
*   **Parameters**: Object extents are multiples of 8 voxels. The Material LUT contains up to 256 entries (albedo, roughness) [S1, unofficial].
*   **Metadata**: Objects store transform, first cluster index, and cluster counts per axis [S1, unofficial].

### Topological Post-Processing
A final pipeline stage that computes a prefix sum across leaf bit-masks to assign unique voxel offsets to every leaf node [S2, unofficial]. This determines the total active voxel population and defines the size of the linearized data sidecar [S2, unofficial]. It also updates index-space bounding boxes via parallel reduction and computes a grid checksum [S2, unofficial].

## Background
The approach originated from the need to render high-resolution volumetric data without the memory costs of dense grids [S1, unofficial]. It is widely used in terrain editing, fluid simulation, and real-time ray tracing pipelines [S1, unofficial]. Modern implementations leverage bit-parallel operations and cache-friendly block layouts to optimize GPU rendering and dynamic grid updates [S1, unofficial][S2, unofficial].

## Sources
[S1] torben-gross/tg, https://github.com/torben-gross/tg, fetched 2026-10-26 (unofficial)
[S2] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
