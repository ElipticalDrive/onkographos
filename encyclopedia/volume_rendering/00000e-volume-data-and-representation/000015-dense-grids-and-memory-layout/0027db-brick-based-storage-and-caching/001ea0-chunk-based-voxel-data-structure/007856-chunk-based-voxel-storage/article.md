# Chunk-Based Voxel Storage

Also called: Voxel Chunking, Chunk Voxel Storage, Chunked Voxel Storage, Chunk-Based World Storage, Chunk-based Block Storage

## Overview
Chunk-Based Voxel Storage maps world voxel coordinates to chunk indices and local voxel indices for efficient storage and retrieval [S1, S10, unofficial]. It solves the problem of managing memory and access locality in large or infinite voxel worlds by dividing the space into fixed-size 3D blocks [S3, S6, unofficial]. Unlike monolithic grids, it enables localized editing, efficient frustum culling, and reduced memory usage during mesh generation [S5, unofficial]. It differs from [Sparse Voxel Octree Representation](2340-sparse-voxel-octree-representation.md) by using dense fixed-size blocks rather than hierarchical trees, and from [Compact Voxel Section Storage](4219-compact-voxel-section-storage.md) by typically relying on explicit coordinate mapping rather than compacted bit-packing for the primary storage layout [S4, S10, unofficial].

## How it works
**Inputs:** World voxel coordinates $(world\_x, world\_y, world\_z)$; Chunk dimensions $chunk\_size$ (CHUNK_SIZE); World dimensions in chunks $world\_w$, $world\_h$, $world\_d$ (WORLD_W, WORLD_H, WORLD_D) [S1, S10, unofficial].
**Outputs:** Chunk index $I_{chunk}$; Local voxel index $I_{voxel}$; Reference to chunk data [S1, S10, unofficial].

**Data Structures:**
1. **Chunk:** A container for a fixed-size 3D grid of voxels [S2, unofficial].
    * **Voxel Storage:** A flat vector/array of size $chunk\_size^3$ [S2, S10, unofficial].
    * **Layout:** Voxels are stored in row-major order. The index is calculated as:
      $$I_{voxel} = l_x + chunk\_size \cdot l_z + chunk\_size^2 \cdot l_y$$
      where $l_x, l_y, l_z$ are local coordinates within the chunk [S1, S2, S10, unofficial].
    * **Origin:** Stores the world-space origin $(o_x, o_y, o_z)$ of the chunk [S3, unofficial].
2. **World/Manager:** Manages chunk storage and coordinate translation [S1, S10, unofficial].
    * **Layout:** Can be a dense 3D array or flat array of chunk references [S1, S10, unofficial].
    * **Chunk Indexing:** In a dense world layout, the chunk index is:
      $$I_{chunk} = c_x + world\_w \cdot c_z + world\_w \cdot world\_d \cdot c_y$$
      where $c_x, c_y, c_z$ are chunk coordinates [S1, S10, unofficial].

**Steps:**

1. **Calculate Chunk Coordinates:**
   Given world voxel position $(world\_x, world\_y, world\_z)$ and chunk size $chunk\_size$:
   $$c_x = \lfloor world\_x / chunk\_size \rfloor, \quad c_y = \lfloor world\_y / chunk\_size \rfloor, \quad c_z = \lfloor world\_z / chunk\_size \rfloor$$
   For negative coordinates, integer division must floor towards negative infinity [S6, S10, unofficial]. In languages where `/` truncates toward zero, use:
   ```python
   if world_x < 0: c_x = (world_x - chunk_size + 1) // chunk_size
   else: c_x = world_x // chunk_size
   ```
   [S6, unofficial]

2. **Calculate Local Voxel Coordinates:**
   $$l_x = world\_x - c_x \cdot chunk\_size$$
   $$l_y = world\_y - c_y \cdot chunk\_size$$
   $$l_z = world\_z - c_z \cdot chunk\_size$$
   [S1, S6, unofficial] If using modulo for local coordinates, handle negatives:
   ```python
   l_x = world_x % chunk_size
   if l_x < 0: l_x += chunk_size
   ```
   [S6, unofficial]

3. **Retrieve or Create Chunk:**
   * Calculate $I_{chunk}$ using the formula $I_{chunk} = c_x + world\_w \cdot c_z + world\_w \cdot world\_d \cdot c_y$ [S1, S10, unofficial].
   * Check if chunk coordinates are within world bounds ($0 \le c_x < world\_w$, etc.) [S1, S10, unofficial].
   * Access the chunk at $I_{chunk}$ in the world's storage array. If the slot is empty or the chunk is unloaded, return null or load it [S1, S3, unofficial].
   * *Pitfall:* If no chunk is found at the calculated origin, operations like `solidAt` return false and `modifyBlock` does nothing [S3, unofficial].

4. **Access Voxel:**
   * Calculate $I_{voxel}$ using local coordinates and chunk size $chunk\_size$ [S1, S2, S10, unofficial].
   * Access `chunk.voxels[I_voxel]`.

5. **Modify Voxel:**
   * Set `chunk.voxels[I_voxel] = value`.
   * *Boundary Check:* If the modified voxel is on a chunk boundary ($l_x=0, l_x=chunk\_size-1, l_y=0, l_y=chunk\_size-1, l_z=0, l_z=chunk\_size-1$), trigger a mesh update or dirty flag on adjacent neighbor chunks to expose/hide shared faces [S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_chunk_and_voxel_index(world_x, world_y, world_z, chunk_size, world_w, world_h, world_d):
    # 1. Calculate chunk coordinates (floor division for negatives per [S6, unofficial])
    if world_x < 0:
        chunk_x = (world_x - chunk_size + 1) // chunk_size
    else:
        chunk_x = world_x // chunk_size
    if world_y < 0:
        chunk_y = (world_y - chunk_size + 1) // chunk_size
    else:
        chunk_y = world_y // chunk_size
    if world_z < 0:
        chunk_z = (world_z - chunk_size + 1) // chunk_size
    else:
        chunk_z = world_z // chunk_size

    # 2. Check bounds [S1, S10, unofficial]
    if not (0 <= chunk_x < world_w and 0 <= chunk_y < world_h and 0 <= chunk_z < world_d):
        return None, None

    # 3. Calculate chunk index [S1, S10, unofficial]
    world_area = world_w * world_d
    chunk_index = chunk_x + world_w * chunk_z + world_area * chunk_y

    # 4. Calculate local voxel coordinates [S1, S6, unofficial]
    local_x = world_x - chunk_x * chunk_size
    local_y = world_y - chunk_y * chunk_size
    local_z = world_z - chunk_z * chunk_size

    # 5. Calculate voxel index within chunk [S1, S2, S10, unofficial]
    chunk_area = chunk_size * chunk_size
    voxel_index = local_x + chunk_size * local_z + chunk_area * local_y

    return chunk_index, voxel_index
```

**Parameters:**
* `CHUNK_SIZE` ($chunk\_size$): Dimension of each chunk in voxels. Common value: $16$ [S5, S9, unofficial].
* `WORLD_W`, `WORLD_H`, `WORLD_D` ($world\_w$, $world\_h$, $world\_d$): World dimensions in chunks [S1, S10, unofficial].
* `SECTION_EDGE`: Constant for section length (e.g., 16) [S9, unofficial].

**Edge Cases and Pitfalls:**
* **Negative Coordinates:** Integer division and modulo behave differently in different languages. Must ensure floor division for chunk indices and positive modulo for local indices [S6, S9, unofficial].
* **Overflow:** When using signed 64-bit integers for world coordinates, conversion between local and world coordinates and neighbor offset calculations must detect integer overflow to prevent incorrect section addressing [S9, unofficial].
* **Entity Volume:** Storing entities at chunk boundaries based on position may cause incorrect spatial queries if entity volume is not accounted for [S7, unofficial].
* **Chunk Existence:** Operations must handle missing chunks gracefully (e.g., returning false for solid checks) [S3, unofficial].

## Subtopics

### [Voxel World Storage](3984-voxel-world-storage.md)
Voxel World Storage is a dense grid data structure that maintains block types for each chunk in world coordinates, enabling direct ray querying of the voxel space. It solves the problem of selecting or interacting with specific voxels in a scene that lacks traditional mesh colliders by providing a coordinate-mapped lookup of block types.

### [Chunk Loading and Unloading via Hashmap and Area of Interest](4766-chunk-loading-and-unloading-via-hashmap-and-area-of-interest.md)
This method manages the lifecycle of voxel chunks in an infinite world by maintaining a hash map of active chunks and culling those outside a defined Area of Interest (AoI) centered on the camera. It distinguishes itself from fixed-array approaches by supporting sparse chunk distribution, where chunks may exist at non-adjacent coordinates, whereas dense arrays assume contiguous filling.

### [Chunking](5773-chunking.md)
Chunking manages large voxel worlds by dividing them into fixed-size chunks, trading faster meshing for more draw calls. It builds on [Chunk-Based World Storage](2858-chunk-based-world-storage.md) by applying fixed-size partitioning to optimize rendering and memory management.

### [Chunk Coordinate Mapping and World Bounds](7013-chunk-coordinate-mapping-and-world-bounds.md)
Chunk Coordinate Mapping and World Bounds decomposes a global voxel position into map-space chunk coordinates and chunk-local voxel coordinates. It converts between chunk grid indices and world coordinates, and calculates the total world width covered by the chunk system.

### [Chunk-based Voxel World Management](7997-chunk-based-voxel-world-management.md)
Chunk-based Voxel World Management divides a voxel world into fixed-size 3D grids (chunks) to enable dynamic loading/unloading, localized updates, and frustum culling. It sets itself apart from monolithic storage by managing the lifecycle of these chunks independently, handling coordinate translation between world space and local chunk space, and incrementally rebuilding meshes only for chunks that have changed. This method builds on [Chunk-Based Voxel Storage](2858-chunk-based-voxel-storage.md) by adding the management logic for visibility, rebuilding budgets, and adjacency updates.

### [Region Data Layout & Serialization](20658-region-data-layout-serialization.md)
Region Data Layout & Serialization is a storage mechanism for terrain chunks that combines a lookup table and chunk data into a single byte array (`regionData`), allowing efficient retrieval and saving of chunk data without external databases. It maps chunk coordinates $(x, z)$ to byte offsets in the array, enabling direct access to chunk data based on its position within a region.

### Lossless Sparse Undo/Redo via Chunk Snapshots
An undo/redo mechanism for sparse voxel volumes that snapshots entire chunks rather than individual cell deltas to ensure lossless restoration [S8, unofficial]. When an edit occurs, the entire state of affected chunks is snapped [S8, unofficial]. During undo, if an edit created a new chunk, the chunk is removed entirely rather than leaving an empty allocation [S8, unofficial]. Only chunks whose cells actually changed are kept, keeping memory usage proportional to the edit [S8, unofficial].

### Signed 64-bit World Coordinate System
A coordinate system using signed 64-bit integers for world positions, allowing correct handling of negative section borders and overflow detection during neighbor offset calculations [S9, unofficial]. It defines `LocalPos` (0-15), `SectionPos` (world space), and `WorldPos` (absolute i64) [S9, unofficial]. Conversion and neighbor offsets must detect integer overflow to prevent incorrect section addressing [S9, unofficial].

### Chunked Voxel Grid Indexing
Maps 3D world coordinates to a flat chunk array, then to a flat voxel array within that chunk, enabling efficient sparse world storage [S10, unofficial]. It computes chunk coordinates via integer division, checks bounds, and calculates local coordinates [S10, unofficial]. Flat indices are computed as $I_{chunk} = c_x + W_{world} \cdot c_z + A_{world} \cdot c_y$ and $I_{voxel} = l_x + S_{chunk} \cdot l_z + A_{chunk} \cdot l_y$ [S10, unofficial].

### World Class
Represents the overall environment, containing lists of AABBs, Blocks, Entities, Objects, and Connections as class attributes [S11]. It manages spatial translation and JSON export [S11].

## Operating characteristics
* **Time Complexity:** Coordinate mapping is $O(1)$ [S1, S10, unofficial]. Accessing a voxel is $O(1)$ given the chunk [S10, unofficial].
* **Memory Complexity:** Not given in the sources for dense storage complexity [G].
* **Performance:** Enables efficient frustum culling and localized mesh updates [S5, unofficial]. Reduces memory usage during mesh generation by processing blocks in isolation [S5, unofficial].
* **Strengths:** Simple indexing, good locality for dense regions, easy to implement [S1, S3, unofficial].
* **Limitations:** Memory overhead for empty space in sparse worlds if not managed via hashing/loading [S1, S3, unofficial]. Boundary handling requires neighbor coordination [S6, unofficial].
* **When to use:** When the world is dense or has predictable distribution, or when simple coordinate mapping is preferred over complex tree structures [S3, S5, unofficial].
* **When not to use:** For highly sparse, infinite worlds without dynamic loading/unloading logic, as dense arrays waste memory [S1, S3, unofficial].

## Background
The method divides the voxel world into fixed-size chunks to optimize storage and access [S3, unofficial], and enables localized editing, efficient frustum culling, and reduced memory usage during mesh generation [S5, unofficial]. The method evolved to support dynamic loading, undo/redo via chunk snapshots, and signed 64-bit coordinate systems for large worlds [S8, S9, unofficial].

## Sources
[S1] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
[S2] JamesRandall/SimpleVoxelEngine, https://github.com/JamesRandall/SimpleVoxelEngine, fetched 2026-10-26 (unofficial)
[S3] whudsontosh/CPU-Rasterizer, https://github.com/whudsontosh/CPU-Rasterizer, fetched 2026-10-27 (unofficial)
[S4] Phase 9: Voxel Surface Exploration, https://github.com/LundstedtAdam/SolarSystem/pull/4, fetched 2026-10-28 (unofficial)
[S5] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
[S6] GitHub - ernerdgn/voxel-engine: A voxel engine written from scratch in ..., https://github.com/ernerdgn/voxel-engine, fetched 2026-10-29 (unofficial)
[S7] DigBuild: Sandbox Voxel Game and Engine Using Vulkan, https://gredos.usal.es/handle/10366/149914, fetched 2026-10-31 (unofficial)
[S8] feat(terrain): DDA voxel raycast + editing brushes with undo/redo, https://github.com/drsnuggles8/OloEngineBase/pull/973, fetched 2026-10-25 (unofficial)
[S9] PRoGG1111/voxel-forge, https://github.com/PRoGG1111/voxel-forge, fetched 2026-10-26 (unofficial)
[S10] GitHub - Shubhayu15/PYVOXEL-Procedural-World: A Python-based procedural ..., https://github.com/Shubhayu15/PYVOXEL-Procedural-World, fetched 2026-10-29 (unofficial)
[S11] Modular Procedural Generation for Voxel Maps, https://doi.org/10.1007/978-3-031-21671-8_6, fetched 2026-10-26
