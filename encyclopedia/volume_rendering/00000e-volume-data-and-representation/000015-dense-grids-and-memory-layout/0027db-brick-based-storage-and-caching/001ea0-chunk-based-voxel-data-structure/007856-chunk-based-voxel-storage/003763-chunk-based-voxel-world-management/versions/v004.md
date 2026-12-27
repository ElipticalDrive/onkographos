# Chunk-based Voxel World Management

Also called: Chunk-based Voxel World Storage and Rendering, VoxBox Chunk System, Voxel Chunk Storage and Management

## Overview
Chunk-based Voxel World Management divides a voxel world into fixed-size 3D grids (chunks) to enable dynamic loading/unloading, localized updates, and frustum culling [S3, unofficial]. It sets itself apart from monolithic storage by managing the lifecycle of these chunks independently, handling coordinate translation between world space and local chunk space, and incrementally rebuilding meshes only for chunks that have changed [S2, S3, unofficial]. This method builds on [Chunk-Based Voxel Storage](2858-chunk-based-voxel-storage.md) by adding the management logic for visibility, rebuilding budgets, and adjacency updates.

## How it works
**Inputs and Outputs:**
- **Input:** World coordinates $(x, y, z)$, camera frustum, block modification events.
- **Output:** A set of visible chunks ready for rendering, updated mesh data for changed chunks.

**Data Structures:**
1.  **Chunk:**
    -   Dimensions: Fixed width/depth of 16 blocks, fixed height (typically 16, though some implementations use fixed height like 256 [S3, unofficial]). The standard implementation uses $16^3$ blocks [S1, S3, unofficial].
    -   Storage: A compact `Uint16Array` (flat 1D array) storing block IDs [S1, S3, unofficial]. Each voxel stores an ID (0-17) and properties (Solid, Transparent, BlockLight, IsSmooth, Geometry, Face Textures) [S3, unofficial].
    -   Mesh: Contains vertex and index buffers for rendering. Limited by 16-bit index buffers (max 65,536 vertices per mesh) [S3, unofficial].
2.  **ChunkManager:**
    -   Stores chunks in a `std::vector<Chunk*>` or a `Dictionary` (hashmap) mapping chunk-space position to Chunk objects [S2, S3, unofficial].
    -   Grid Indexing: Chunks are accessed linearly by index calculated as $(x \cdot \text{size}) + (y \cdot \text{size} \cdot \text{size}) + z$, where `size` is the dimension of the cubic chunk grid [S2, unofficial].
    -   Sets: `_chunkRenderSet` (visible chunks), `_chunkRebuildSet` (chunks needing update) [S2, unofficial].
3.  **BlockRegistry:** Manages available block types and their properties [S1, unofficial].

**Coordinate Translation:**
1.  **World to Chunk:**
    -   Calculate chunk indices:
        $$ \text{chunk}_x = \lfloor x / \text{ChunkSize} \rfloor $$
        $$ \text{chunk}_y = \lfloor y / \text{ChunkSize} \rfloor $$
        $$ \text{chunk}_z = \lfloor z / \text{ChunkSize} \rfloor $$
    -   Where `ChunkSize` is typically 16 [S3, unofficial].
    -   Clamp negative indices to 0 if the implementation does not support negative world coordinates [S2, unofficial].
2.  **Chunk to Local Block:**
    -   Calculate local offset:
        $$ \text{local}_x = x \pmod{\text{ChunkSize}} $$
        $$ \text{local}_y = y \pmod{\text{ChunkSize}} $$
        $$ \text{local}_z = z \pmod{\text{ChunkSize}} $$
    -   Map local 3D coordinates to flat array index:
        $$ \text{index} = \text{local}_x + \text{local}_y \cdot \text{ChunkSize} + \text{local}_z \cdot \text{ChunkSize}^2 $$
    -   Retrieve block ID from the chunk's `Uint16Array` at `index` [S3, unofficial].

**Algorithm Steps:**

1.  **Visibility Culling (`updateVisibilityList`):**
    -   Iterate through all chunks using three nested loops for $i, j, k$ from 0 to `_size` [S2, unofficial].
    -   For each chunk, get its bounding sphere: `bounds = chunk.getBounds()` [S2, unofficial].
    -   Check against the camera frustum: `side = frustum.checkSphere(bounds)` [S2, unofficial].
    -   If `side` is `INSIDE` or `INTERSECT`:
        -   If the chunk is already set up (`isSetup()` is true), insert into `_chunkRenderSet` [S2, unofficial].
        -   Otherwise, insert into `_chunkRebuildSet` [S2, unofficial].

2.  **Incremental Rebuilding (`rebuildChunks`):**
    -   Initialize `rebuiltCount = 0` [S2, unofficial].
    -   Iterate through `_chunkRebuildSet` with a limit defined by `_rebuildsPerFrame` (typical value: 5) [S2, unofficial].
    -   For each chunk in the set:
        -   Call `chunk->build()` to generate the mesh [S2, unofficial].
        -   Add the chunk to a temporary `rebuiltList`.
        -   Insert the chunk into `_chunkRenderSet` [S2, unofficial].
        -   Increment `rebuiltCount`.
        -   If `rebuiltCount >= _rebuildsPerFrame`, break the loop [S2, unofficial].
    -   After the loop, erase all chunks in `rebuiltList` from `_chunkRebuildSet` [S2, unofficial].

3.  **Block Access (`getBlock`):**
    -   Calculate chunk indices: `chunkX = floor(x / ChunkSize)`, etc. [S3, unofficial].
    -   Retrieve chunk from the map/vector using `(chunkX, chunkY, chunkZ)` [S3, unofficial].
    -   Calculate local offset: `localX = x % ChunkSize`, etc. [S3, unofficial].
    -   Map to flat index and return block ID [S3, unofficial].

**Parameters:**
-   **ChunkSize:** 16 blocks per dimension [S3, unofficial].
-   **_rebuildsPerFrame:** Maximum chunks rebuilt per frame. Typical value: 5 [S2, unofficial].
-   **_size:** Dimension of the cubic chunk grid, determined by `max(xSize, ySize, zSize)` where `xSize = floor(_blockX / chunkSize)` [S2, unofficial].

**Edge Cases and Pitfalls:**
-   **Vertex Buffer Limit:** Unity3D Mesh primitives use 16-bit index buffers, limiting a single mesh to 65,536 vertices [S3, unofficial]. A $16^3$ chunk with a 3D checkerboard pattern of cubes (2,048 cubes) generates 49,152 vertices, which is under the limit [S3, unofficial]. Complex shapes or transparent blocks may exceed this, requiring mesh splitting [S3, unofficial].
-   **Grid Allocation:** `_size` is determined by the maximum of x, y, z dimensions, potentially resulting in a cubic grid even if the world is not cubic [S2, unofficial].
-   **Performance:** Smaller chunks (e.g., $8^3$) increase draw calls (8x more) and CPU overhead [S3, unofficial]. Larger chunks risk exceeding the vertex buffer limit [S3, unofficial].

## Subtopics

### [Dynamic Voxel World with Chunked Meshing](18809-dynamic-voxel-world-with-chunked-meshing.md)
Manages a dynamic voxel world by dividing it into fixed-size 3D grids (chunks) that are meshed independently, handling adjacency updates with neighboring chunks when block changes occur at boundaries. It sets itself apart from static chunking by employing thread-safe dirty tracking (including diagonal neighbors), parallel meshing from padded snapshots to ensure correct border culling and ambient occlusion, and a per-update budget to maintain frame rates during high-frequency world modifications. Choose this when high-frequency world modifications require consistent frame rates and correct boundary rendering.

## Operating characteristics
-   **Time Complexity:** Visibility culling is $O(N)$ where $N$ is the number of chunks in the grid [S2, unofficial]. Rebuilding is limited to `_rebuildsPerFrame` chunks per frame, ensuring $O(1)$ worst-case frame time for updates [S2, unofficial].
-   **Memory Complexity:** A typical VoxBox world has ~5,000 chunks (20,480,000 voxels) [S3, unofficial]. Storing explicit position data (3 int32s per voxel) would add ~234MB, but implicit positioning saves this memory [S3, unofficial]. Flat arrays are used for performance, avoiding the overhead of multidimensional array bounds checks [S3, unofficial].
-   **Measured Performance:** A chunk size of $16^3$ is chosen as a middle ground between being too large (vertex buffer overflow) and too small (excessive draw calls) [S3, unofficial].
-   **Strengths:** Dynamic loading/unloading, efficient frustum culling, localized updates [S3, unofficial].
-   **Limitations:** 16-bit vertex buffer limit for single meshes, potential for excessive draw calls if chunks are too small [S3, unofficial].
-   **When to use:** When managing large voxel worlds with dynamic changes and limited GPU resources [S3, unofficial].
-   **When not to use:** When the scene requires complex shapes that exceed the vertex buffer limit per chunk without splitting, or when the overhead of chunk management outweighs the benefits for very small worlds [S3, unofficial].

## Background
The concept of dividing voxel worlds into chunks was popularized by Minecraft, which uses $16 \times 256 \times 16$ chunks further divided into $16^3$ render chunks [S3, unofficial]. The specific implementation described here (VoxBox) was developed to provide flexibility in world height and to manage memory and rendering efficiency [S3, unofficial]. The approach is common in voxel world engines to handle worlds larger than can be drawn at once [S3, unofficial].

## Sources
[S1] Phase 2: voxel engine com chunks, meshing e edição, https://github.com/EduardoLavall/blockbound/issues/4, fetched 2026-10-26 (unofficial)
[S2] nnarain/VoxelEngine, https://github.com/nnarain/VoxelEngine, fetched 2026-10-27 (unofficial)
[S3] Procedural Generation of Voxel Worlds with Castles, https://researchcommons.waikato.ac.nz/entities/publication/70d98783-1629-43df-9d01-b973ddbb5d75, fetched 2026-10-28 (unofficial)
