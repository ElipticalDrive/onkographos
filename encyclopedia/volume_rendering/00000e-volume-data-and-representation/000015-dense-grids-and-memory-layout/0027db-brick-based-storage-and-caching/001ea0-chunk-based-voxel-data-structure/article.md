# Chunk-based Voxel Data Structure

Also called: Block chunking, Chunk-Based Block Storage, Block Storage, Chunked Voxel World, Chunked Voxel World Storage, Voxel Chunk Data Structure, Voxel Chunking

## Overview
The Chunk-based Voxel Data Structure manages memory and update locality in large or infinite voxel worlds by dividing the 3D space into fixed-size 3D blocks called chunks [S1, S6, S7, unofficial]. It solves the problem of unbounded memory usage and inefficient global mesh regeneration by enabling localized editing, efficient frustum culling, and incremental mesh updates [S5, S7, unofficial]. Unlike monolithic dense grids, it allows the world to be processed in independent units, and unlike hierarchical structures like [Sparse Voxel Octree Representation](2340-sparse-voxel-octree-representation.md), it relies on flat, fixed-size arrays for predictable access patterns [S4, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Global voxel coordinates $(x, y, z)$, voxel data (material ID, density, or block type), and chunk configuration parameters (size, maximum world extent) [S2, S3, unofficial].
- Output: A managed collection of chunks, each containing a local voxel array and associated metadata (mesh references, active block tracking) [S1, S7, unofficial].

**Data Structures:**
The core structure is the `Chunk`, which encapsulates a fixed-size 3D grid [S3, S6, unofficial]. Common layouts include:
1. **Flat Array:** A 1D array of size $S_x \times S_y \times S_z$ (e.g., `Uint8Array` or `uint8_t` array) storing voxel IDs [S1, S3, S6, S8, unofficial].
2. **Active Block Tracking:** A bitlist or bitmask array to track which voxels are non-empty, allowing for sparse iteration within the chunk [S1, S7, unofficial].
3. **Chunk Map:** A global container (array, hash map, or vector of pointers) mapping chunk coordinates to `Chunk` instances [S1, S2, S8, unofficial].

**Layout Details:**
- **Voxel Indexing:** Global coordinates $(x, y, z)$ are mapped to chunk indices $(f, g, h)$ and local coordinates $(lx, ly, lz)$ [S2, unofficial].
  - Chunk indices: $f = \lfloor x / S_x \rfloor$ (or $x \gg \text{ChunkShift}$ for power-of-two sizes) [S2, unofficial].
  - Local indices: $lx = x \pmod{S_x}$ (or $x \& (S_x - 1)$ for power-of-two sizes) [S2, unofficial].
  - Flat array index: $idx = lx + ly \cdot S_x + lz \cdot S_x \cdot S_y$ [S3, S6, unofficial].
- **Chunk Coordinates:** Chunks are often identified by their world-space coordinates $(cx, cz)$ or $(cx, cy, cz)$ [S6, S7, unofficial]. In some implementations, the chunk's position is defined such that $x$ and $z$ represent the center of the chunk, and $y$ represents the bottom [S7, unofficial].
- **Block Packing:** In some variants, block data (position and color) is packed into a single 32-bit integer: bits 24-31 for X, 16-23 for Y, 8-15 for Z, and 0-7 for color index [S1, unofficial].

**Numbered Steps:**

1. **Initialize World:**
   - Allocate a global container for chunks [S2, unofficial].
   - Define chunk dimensions $(S_x, S_y, S_z)$ [S2, unofficial].
2. **Add/Modify Voxel:**
   - Given global coordinates $(x, y, z)$ and data $D$:
   - Compute chunk indices $(f, g, h)$ using bit shifts or division [S2, unofficial].
   - Compute local indices $(lx, ly, lz)$ using bitwise AND or modulo [S2, unofficial].
   - Retrieve or create the `Chunk` at $(f, g, h)$ [S1, S2, unofficial].
   - Update the chunk's local data: `chunk.data[local_index] = D` [S3, S6, unofficial].
   - Update the active block tracking: Set the corresponding bit in the chunk's active bitmask for the Z-coordinate at the $(lx, ly)$ column [S1, unofficial].
   - Mark the chunk for remeshing upon modification [S7, unofficial].
3. **Retrieve Voxel:**
   - Given $(x, y, z)$:
   - Compute chunk indices $(f, g, h)$ and local indices $(lx, ly, lz)$ [S2, unofficial].
   - Check if the chunk exists in the global map. If not, return "Air" or default value [S3, unofficial].
   - Return `chunk.data[local_index]` [S3, S6, unofficial].
4. **Mesh Generation (Per Chunk):**
   - Iterate over the chunk's active voxels (using the active bitmask to skip empty columns) [S1, S7, unofficial].
   - For each active voxel, check its 6 neighbors (local and cross-chunk) to determine face visibility [S6, unofficial].
   - Generate geometry (e.g., triangles or quads) for visible faces [S3, S6, unofficial].
   - Store the resulting mesh in the chunk's mesh reference [S6, unofficial].

**Parameters:**
- **Chunk Size:** Typically $16^3$ or $32^3$ voxels [S7, unofficial]. Larger chunks reduce overhead but increase remeshing time; smaller chunks increase triangle counts and management overhead [S7, unofficial].
- **Chunk Shift:** The bit shift amount to convert global coordinates to chunk indices (e.g., 5 for $32^3$ chunks) [S2, unofficial].
- **Max Chunk Amount:** The maximum number of chunks along each axis, used for stride calculations in flat array chunk maps [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Duplicate Detection:** If storing block objects, rely on coordinate equality rather than object reference equality to avoid duplicates [S1, unofficial].
- **Memory Management:** Avoid copying chunk instances by value during iteration; use pointers or references to prevent memory disasters due to large block ID arrays and associated OpenGL data [S8, unofficial].
- **Boundary Handling:** Ensure neighbor lookups at chunk boundaries correctly access adjacent chunks [S1, S6, unofficial].
- **Precision:** Use integer arithmetic for coordinate mapping to avoid floating-point errors [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Chunk:
    def __init__(self, size_x, size_y, size_z):
        self.size_x = size_x
        self.size_y = size_y
        self.size_z = size_z
        self.data = [0] * (size_x * size_y * size_z)
        self.active_bits = {}  # Maps (lx, ly) to bitmask of Z

    def local_index(self, lx, ly, lz):
        return lx + ly * self.size_x + lz * self.size_x * self.size_y

    def set_voxel(self, lx, ly, lz, value):
        if 0 <= lx < self.size_x and 0 <= ly < self.size_y and 0 <= lz < self.size_z:
            idx = self.local_index(lx, ly, lz)
            self.data[idx] = value
            key = (lx, ly)
            if key not in self.active_bits:
                self.active_bits[key] = 0
            self.active_bits[key] |= (1 << lz)

    def get_voxel(self, lx, ly, lz):
        if 0 <= lx < self.size_x and 0 <= ly < self.size_y and 0 <= lz < self.size_z:
            return self.data[self.local_index(lx, ly, lz)]
        return 0  # Air

class VoxelWorld:
    def __init__(self, chunk_size_x=16, chunk_size_y=256, chunk_size_z=16):
        self.chunk_size_x = chunk_size_x
        self.chunk_size_y = chunk_size_y
        self.chunk_size_z = chunk_size_z
        self.chunks = {}  # Map from (cx, cy, cz) to Chunk

    def global_to_chunk_local(self, gx, gy, gz):
        cx = gx // self.chunk_size_x
        cy = gy // self.chunk_size_y
        cz = gz // self.chunk_size_z
        lx = gx % self.chunk_size_x
        ly = gy % self.chunk_size_y
        lz = gz % self.chunk_size_z
        return (cx, cy, cz), (lx, ly, lz)

    def set_voxel(self, gx, gy, gz, value):
        (cx, cy, cz), (lx, ly, lz) = self.global_to_chunk_local(gx, gy, gz)
        key = (cx, cy, cz)
        if key not in self.chunks:
            self.chunks[key] = Chunk(self.chunk_size_x, self.chunk_size_y, self.chunk_size_z)
        self.chunks[key].set_voxel(lx, ly, lz, value)

    def get_voxel(self, gx, gy, gz):
        (cx, cy, cz), (lx, ly, lz) = self.global_to_chunk_local(gx, gy, gz)
        key = (cx, cy, cz)
        if key not in self.chunks:
            return 0  # Air
        return self.chunks[key].get_voxel(lx, ly, lz)
```

## Subtopics

### [Sparse Voxel Octree Representation](2340-sparse-voxel-octree-representation.md)
A hierarchical, multi-resolution data structure that represents volumetric data or geometry as a sparse octree, enabling efficient ray traversal and empty-space skipping. Unlike dense grids or the parent [Chunk-based Voxel Data Structure](1818-chunk-based-voxel-data-structure.md) which relies on fixed-size blocks, SVOs recursively decompose space only where geometry exists, storing only nodes containing active voxels. It differs from [Pointerless Sparse Voxel Octrees (PSVO)](8749-sparse-voxel-octree-svo.md) by using explicit pointers for faster traversal at the cost of larger node sizes.

### [Terrain Chunk Data Structure](2420-terrain-chunk-data-structure.md)
The Terrain Chunk Data Structure represents terrain as a 4-8 hierarchy of triangular patches, where each patch contains hundreds of triangles. This grouping enables efficient batched rendering, reduces mesh adaptation cost, supports view frustum culling, serves as a paging unit, and imposes spatial locality for compression. Unlike the parent [Chunk-based Voxel Data Structure](1818-chunk-based-voxel-data-structure.md) which manages discrete voxel IDs, this method manages continuous geometric surfaces grouped into chunks. It is distinct from [Sparse Voxel Octree Representation](2340-sparse-voxel-octree-representation.md) by focusing on surface meshes rather than volumetric occupancy, and from [Compact Voxel Section Storage](4219-compact-voxel-section-storage.md) by using a bintree hierarchy of patches instead of fixed 3D grids.

### [Chunk-Based Voxel Storage](2858-chunk-based-voxel-storage.md)
Chunk-Based Voxel Storage maps world voxel coordinates to chunk indices and local voxel indices for efficient storage and retrieval. It solves the problem of managing memory and access locality in large or infinite voxel worlds by dividing the space into fixed-size 3D blocks. Unlike monolithic grids, it enables localized editing, efficient frustum culling, and reduced memory usage during mesh generation. It differs from [Sparse Voxel Octree Representation](2340-sparse-voxel-octree-representation.md) by using dense fixed-size blocks rather than hierarchical trees, and from [Compact Voxel Section Storage](4219-compact-voxel-section-storage.md) by typically relying on explicit coordinate mapping rather than compacted bit-packing for the primary storage layout.

### [Chunk Border Neighbor Access](2860-chunk-border-neighbor-access.md)
Chunk Border Neighbor Access is a strategy for handling neighbor lookups at chunk boundaries in chunk-based voxel data structures by providing a read-only neighborhood view trait. It solves the problem of distinguishing between internal voxels and boundary voxels during operations like meshing or rendering, treating chunk borders as semantically identical to internal voxels. This approach separates the logic of neighbor retrieval from the logic of neighbor occlusion or processing, allowing the meshing or rendering code to query local and cross-chunk neighbors through a uniform interface.

### [Compact Voxel Section Storage](4219-compact-voxel-section-storage.md)
Compact Voxel Section Storage minimizes memory usage for dense 3D voxel grids by representing a fixed-size 16×16×16 section using three mutually exclusive modes: Empty (zero memory), Uniform (single material ID), and Palette (bit-packed indices into a material table). It sets itself apart from sibling methods like [Chunk-based Voxel Storage](2858-chunk-based-voxel-storage.md) by dynamically selecting the most compact representation per section and using variable-width bit-packing for sparse materials, rather than relying on static dense arrays or fixed-size sparse structures.

### [Chunk Data Modification & Queue Management](4427-chunk-data-modification-queue-management.md)
Processes chunk modifications, expands sparse voxel arrays when necessary, updates block types, tracks adjacent chunks for mesh regeneration, and queues affected chunks for mesh loading. It differs from [Sparse Voxel Octree Representation](2340-sparse-voxel-octree-representation.md) by using fixed-size 3D blocks with lazy sparse expansion, and from [Chunk Border Neighbor Access](2860-chunk-border-neighbor-access.md) by actively managing a queue of affected chunks for downstream mesh loading.

### [Voxel Chunk Data Management and Residency](6751-voxel-chunk-data-management-and-residency.md)
This method manages the memory residency of voxel chunks in an infinite voxel world by tracking state transitions between raw, uniform, and compressed forms to reduce memory footprint for distant chunks. It solves the problem of unbounded memory usage in dense voxel grids by converting raw voxel arrays into compact representations (Uniform or Compressed) and dropping the resident raw array, while maintaining data consistency through versioning and mutation flags. Unlike sibling structures that focus on spatial partitioning or octree traversal, this method operates on the data lifecycle within a fixed-size chunk, using distance-keyed asynchronous compression to prioritize memory savings for far chunks.

### [Clustered Grid Cell (CGC) Data Structure](9217-clustered-grid-cell-cgc-data-structure.md)
The Clustered Grid Cell (CGC) data structure is a memory-efficient representation for isosurface rendering that stores active grid cells directly as rendering primitives, eliminating the need for the original volume scalar data during the rendering phase. It sets itself apart from previous cell rasterization approaches, such as Liu et al.'s method, by storing eight corner scalar values with each cell, allowing full rendering without GPU-resident volume textures, while achieving approximately 37% of the memory usage of typical efficient mesh-based representations.

### [Fixed-Size Array with Shifting](23943-fixed-size-array-with-shifting.md)
This method manages chunk-based voxel data by storing chunks in a contiguous, fixed-size array and physically moving the entire array contents when the player transitions between chunks. It solves the problem of mapping infinite world coordinates to a bounded memory buffer without using hash maps or complex tree structures.

### Voxel Layer System
A data structure system allowing non-destructive changes to voxel worlds by storing voxels in separate VoxelLayer structures rather than directly in the chunk array, enabling toggling visibility of different content sets (e.g., terrain vs. castle) [S9, unofficial]. It solves the problem of needing to modify underlying data to show/hide content by layering voxel data [S9, unofficial]. Unlike the parent [Chunk-based Voxel Data Structure](1818-chunk-based-voxel-data-structure.md) which stores voxels in a single flat array per chunk, this method distributes voxels across multiple layers [S9, unofficial]. It is distinct from [Sparse Voxel Octree Representation](2340-sparse-voxel-octree-representation.md) by maintaining dense chunk-based storage within each layer rather than using hierarchical trees [S9, unofficial].

## Operating characteristics
- **Time Complexity:**
  - Access: $O(1)$ for voxel read/write given global coordinates, due to direct array indexing [S2, S3, unofficial].
  - Meshing: $O(N)$ where $N$ is the number of voxels in the chunk, but optimized by active bitmasks to skip empty space [S1, S7, unofficial].
  - Chunk Management: $O(1)$ average for chunk lookup if using a hash map, or $O(1)$ if using a pre-allocated flat array with stride calculation [S1, S2, unofficial].
- **Memory Complexity:**
  - $O(C \cdot S^3)$ where $C$ is the number of active chunks and $S$ is the chunk size [S6, S7, unofficial].
  - Memory usage is proportional to the number of active chunks, not the total world size, making it suitable for infinite worlds [S6, S7, unofficial].
- **Measured Performance:**
  - On an RTX 3050, rendering ~5,000 chunks can achieve over 200 FPS [S8, unofficial].
  - Greedy meshing can reduce triangle count by 10× compared to individual block rendering [S6, unofficial].
- **Scaling:**
  - Scales well with world size as only visible chunks are processed [S7, unofficial].
  - Chunk size affects performance: larger chunks reduce overhead but increase remeshing time; smaller chunks increase triangle counts [S7, unofficial].
- **Strengths:**
  - Efficient memory usage for sparse worlds [S6, unofficial].
  - Fast localized updates and mesh regeneration [S7, unofficial].
  - Simple implementation and predictable access patterns [S2, S4, unofficial].
- **Limitations:**
  - Fixed chunk size may lead to inefficient memory usage if chunks are mostly empty (mitigated by active bitmasks or sparse variants) [S1, S8, unofficial].
  - Cross-chunk meshing requires neighbor access logic [S1, S6, unofficial].
- **When to Use:**
  - Ideal for voxel engines requiring dynamic world editing, infinite worlds, and efficient meshing [S6, S7, unofficial].
- **When Not to Use:**
  - Not suitable for highly hierarchical or multi-resolution data where sparse octrees are more efficient [S2, S3, unofficial].

## Background
The Chunk-based Voxel Data Structure originated as a fundamental technique in voxel engine development to manage memory and processing locality in large or infinite worlds [S6, S7, unofficial]. It was popularized by games like Minecraft, which used $16 \times 256 \times 16$ chunks to balance memory usage and remeshing speed [S6, unofficial]. Early implementations in JavaScript and WebGL demonstrated its effectiveness for real-time rendering and world generation [S1, S6, unofficial]. The method has since been adopted in various forms across different platforms and languages, including C++ with OpenGL [S8, unofficial], Unity with C# [S4, unofficial], and TypeScript [S3, unofficial]. It serves as a foundational building block for more advanced techniques like [Sparse Voxel Octree Representation](2340-sparse-voxel-octree-representation.md) and [Compact Voxel Section Storage](4219-compact-voxel-section-storage.md) [S2, S3, S4, unofficial].

## Sources
[S1] Show HN: Basic voxel engine in WebGL/JavaScript with full source, https://github.com/Lallassu/vox2, fetched 2026-10-26 (unofficial)
[S2] vercidium-patreon/meshing, https://github.com/vercidium-patreon/meshing, fetched 2026-10-26 (unofficial)
[S3] m2-md/voxel-greedy-meshing-typescript, https://github.com/m2-md/voxel-greedy-meshing-typescript, fetched 2026-10-26 (unofficial)
[S4] Add foundational voxel engine: generic, terrain, and smooth voxel support, https://github.com/Five-Squared-Interactive/StraightFour/pull/40, fetched 2026-10-26 (unofficial)
[S5] edgorman/Voxel-Engine, https://github.com/edgorman/Voxel-Engine, fetched 2026-10-27 (unofficial)
[S6] Build a 3D Voxel Engine in WebGL | Tutorials, https://www.mysimulator.uk/content/tutorials/voxel-engine.html, fetched 2026-10-27 (unofficial)
[S7] kotychok/mutiny, https://github.com/kotychok/mutiny, fetched 2026-10-27 (unofficial)
[S8] Creating a Voxel Engine with OpenGL | Walker McGilvary, https://theslabby.github.io/2023/12/24/start-voxelengine.html, fetched 2026-10-28 (unofficial)
[S9] Procedural Generation of Voxel Worlds with Castles, https://researchcommons.waikato.ac.nz/entities/publication/70d98783-1629-43df-9d01-b973ddbb5d75, fetched 2026-10-28 (unofficial)
