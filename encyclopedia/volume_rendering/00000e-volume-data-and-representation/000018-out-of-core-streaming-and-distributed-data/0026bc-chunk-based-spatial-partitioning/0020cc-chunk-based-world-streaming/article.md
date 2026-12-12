# Chunk-based World Streaming

Also called: Chunk Streaming, Chunk System, Chunk-based World Management and Streaming, Voxel Chunk Manager, World Streaming, dynamic chunk loading

## Overview
Chunk-based World Streaming divides a 3D voxel domain into fixed-size spatial units (chunks) to manage memory, procedural generation, and rendering efficiently by loading and unloading data based on camera proximity [S1, unofficial][S2, unofficial]. It sets itself apart from [Chunk-based Training](3168-chunk-based-training.md) by focusing on runtime I/O and rendering pipelines rather than data preparation, and from [Chunk Trees](4050-chunk-trees.md) by using a flat or hash-based spatial map rather than a hierarchical tree for access [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Global camera/player position $\mathbf{p}_{cam}$, chunk dimensions $W_x, W_y, W_z$ (in world units or voxels), load radius $R_{load}$, unload radius $R_{unload}$, and maximum chunks to load per frame $L_{max}$ [S2, unofficial].
*   **Output:** A set of active chunk objects in memory, each containing voxel data and/or generated geometry, ready for rendering [S1, unofficial].

**Data Structures:**
1.  **Chunk Map:** A hash map or array mapping chunk coordinates to `Chunk` objects. Implementations vary: some use 3D coordinates $(k_x, k_y, k_z)$ [S1, unofficial], while others use 2D $(k_x, k_z)$ for terrain-like worlds [S2, unofficial].
2.  **Chunk Object:** Fields include `coordinate` $(k_x, k_y, k_z)$ [S2, unofficial], `state` (enum flags for lifecycle stages like `UNLOADED`, `IN_GENERATION_QUEUE`, `GENERATED`, `IN_MESHING_QUEUE`, `MESHED`, `OUTOFVISION`, `IN_DELETING_QUEUE`) [S1, unofficial], `data` (voxel density/material values) [S3, unofficial], `mesh` (generated geometry) [S3, unofficial], and `unload_timer` (timestamp for deletion delay) [S1, unofficial].
3.  **Queues:** `chunks_to_generate_queue` for chunks ready for procedural generation, and `chunks_todelete` for chunks marked for removal [S1, unofficial].

**Algorithm Steps:**
1.  **Calculate Center Chunk:** Determine the chunk index containing the camera/player.
    $$
    k_x = \lfloor x_{cam} / W_x \rfloor, \quad k_y = \lfloor y_{cam} / W_y \rfloor, \quad k_z = \lfloor z_{cam} / W_z \rfloor
    $$
    [S2, unofficial].
2.  **Define Bounds:** Calculate the bounding box of chunks to consider for loading/unloading.
    $$
    origin_x = k_x - R_{load}, \quad end_x = k_x + R_{load}
    $$
    $$
    origin_z = k_z - R_{load}, \quad end_z = k_z + R_{load}
    $$
    [S2, unofficial]. Note: Some implementations use separate Load/Unload radii [S3, unofficial].
3.  **Unload Distant Chunks:** Iterate through existing chunks in the map. If a chunk's coordinate is outside the unload radius (or defined bounds), mark it for deletion [S2, unofficial]. Specifically, if a chunk is outside $R_{unload}$, set state to `OUTOFVISION` and start timer [S1, unofficial]. If `current_time - unload_timer >= UNLOAD_TIMEOUT`, add to `chunks_todelete` [S1, unofficial]. Delete chunks in `chunks_todelete`: remove from map and free memory [S1, unofficial].
4.  **Load New Chunks:** Iterate through the grid from $(origin_x, origin_z)$ to $(end_x, end_z)$ [S2, unofficial]. For each coordinate, check if chunk exists in map [S2, unofficial]. If not, create `Chunk`, initialize state to `UNLOADED` or `IN_GENERATION_QUEUE`, and insert into map [S1, unofficial][S2, unofficial]. Limit loading to $L_{max}$ chunks per frame to prevent frame spikes [S2, unofficial].
5.  **Trigger Generation:** For chunks in `IN_GENERATION_QUEUE` within render distance $R_{render}$: generate voxel data (density/materials) [S3, unofficial], update state to `GENERATED` [S1, unofficial], and push to generation worker queue if using multithreading [S1, unofficial].
6.  **Trigger Meshing:** For chunks in `GENERATED` state: check if all 6 neighbors are generated (or out of bounds) to ensure boundary consistency [S1, unofficial]. If ready, push to meshing worker queue [S1, unofficial]. Update state to `MESHED` upon completion [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_world_streaming(camera_pos, chunk_size, load_radius, unload_radius, max_load_per_frame, chunk_map, generation_queue):
    # Constants
    OUTOFVISION = 1
    IN_GENERATION_QUEUE = 2
    UNLOAD_TIMEOUT = 5.0
    current_time = lambda: 0.0  # Placeholder for actual time source
    
    # 1. Calculate center chunk
    cx = int(camera_pos.x // chunk_size)
    cz = int(camera_pos.z // chunk_size)
    
    # 2. Define bounds
    min_x = cx - load_radius
    max_x = cx + load_radius
    min_z = cz - load_radius
    max_z = cz + load_radius
    
    # 3. Unload chunks
    chunks_to_delete = []
    for coord, chunk in list(chunk_map.items()):
        # Check if outside unload radius
        if abs(coord[0] - cx) > unload_radius or abs(coord[1] - cz) > unload_radius:
            if chunk.state == OUTOFVISION:
                if current_time() - chunk.unload_timer >= UNLOAD_TIMEOUT:
                    chunks_to_delete.append(chunk)
            else:
                chunk.state = OUTOFVISION
                chunk.unload_timer = current_time()
                
    for chunk in chunks_to_delete:
        del chunk_map[chunk.coord]
        # Implementation-specific memory deallocation occurs here
        
    # 4. Load new chunks
    loaded_count = 0
    for x in range(min_x, max_x + 1):
        for z in range(min_z, max_z + 1):
            if loaded_count >= max_load_per_frame:
                break
            key = (x, z)
            if key not in chunk_map:
                new_chunk = type('Chunk', (), {'coord': key, 'state': IN_GENERATION_QUEUE, 'unload_timer': current_time()})()
                chunk_map[key] = new_chunk
                generation_queue.append(new_chunk)
                loaded_count += 1
        if loaded_count >= max_load_per_frame:
            break
            
    # 5. Process Generation/Meshing (handled by worker threads)
    # Workers pull from queues, update states, and notify main thread
```

## Subtopics

### [Synchronous Chunk Loading](3904-synchronous-chunk-loading.md)
Synchronously generates a 3x3 grid of chunks around the player, blocking the calling thread until geometry is ready. Choose when latency tolerance is low and simplicity is preferred over throughput.

### [Chunk Lifecycle Management](3987-chunk-lifecycle-management.md)
Manages chunk states (Empty to Ready) via a task queue and thread pool, explicitly handling neighbor mesh regeneration. Choose when granular state control and serialization are required.

### [Chunk-Based World Management & Asynchronous Loading](6440-chunk-based-world-management-asynchronous-loading.md)
Focuses on spatial culling and throttling generation to prevent frame spikes. Choose for real-time applications requiring smooth frame rates over strict synchronization.

### [Dynamic Channel & Timepoint Switching](8814-dynamic-channel-timepoint-switching.md)
Selectively reloads bricks for OME-Zarr datasets when channels or timepoints change, rebuilding the GPU atlas. Choose for scientific volume visualization with multi-dimensional data.

### [Extent-based Spatial Streaming](16936-extent-based-spatial-streaming.md)
Processes specific spatial subsets (extents) via an extent translator rather than piece indices. Choose for pipeline-based processing where spatial bounds are explicitly defined.

### [Streaming Volume Chunking](18233-streaming-volume-chunking.md)
Splits volumes along the Z-axis to fit GPU texture limits, processing sequentially. Choose for rendering large static volumes on hardware with limited texture size.

### Paged Volume
Uses a fixed-size array (`TArray<APagedChunk*>`, size 65536) as a hash table for chunk storage, with a target memory limit (e.g., 256 MiB) and chunk side length (e.g., 64^3 voxels) [S4, unofficial]. It loads chunks near the player up to a max height and number, prefetches regions, and flushes all memory on demand [S4, unofficial]. Pitfalls include hash-table load factor exceeding 50% (causing conflicts) and strict index bounds checking [S4, unofficial].

### Ray-Guided Streaming Initialization
Sets up a streaming manager to load bricks on-demand, optionally using ray-guided visibility tracking to prioritize bricks along active rays [S5, unofficial]. It registers callbacks to update renderer data ranges and apply channel windows when LOD derives ranges [S5, unofficial].

### On-demand streaming with BSP tree
Divides the volume into sub-blocks of varying sizes that fit in GPU memory, organized in a Binary Space Partitioning (BSP) tree [S6]. It traverses the tree according to the viewpoint to load only visible blocks, avoiding memory failures from large datasets [S6]. Pitfall: Greedy packing overhead can still cause memory issues if not managed [S6].

### Quality-Scaled Chunk Streaming
Streams chunks using a ring-nearest strategy, applying a quality-scaled view radius (2–5 chunks) and throttling worldgen/meshing by budget [S7, unofficial]. It unloads far chunks while preserving edited data [S7, unofficial].

### Hierarchical Streaming with Pre-filtering
Uses voxel order and hierarchical filtering before loading complete attributes to reduce I/O [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** Loading/unloading is $O(N)$ where $N$ is the number of chunks in the view radius, but amortized to $O(1)$ per frame due to throttling ($L_{max}$) [S2, unofficial]. Generation and meshing are offloaded, making the main thread cost low [S1, unofficial].
*   **Memory Complexity:** $O(V_{loaded})$ where $V_{loaded}$ is the volume of active chunks. Bounded by $R_{load}^3 \times W^3$ [G].
*   **Performance:** Prevents frame spikes by limiting chunks loaded per frame (e.g., 4 chunks/frame) [S2, unofficial]. Throttling generation prevents CPU/GPU overload [S2, unofficial].
*   **Strengths:** Efficient memory usage for large worlds; decouples generation from rendering [S1, unofficial].
*   **Limitations:** Potential for pop-in if generation is slow; boundary artifacts if overlap is not handled [G] (see Parent).
*   **When to use:** Large open-world voxel games or massive scientific datasets [S1, unofficial][S6].

## Background
Chunk-based streaming originated in voxel game development (e.g., Minecraft) to manage infinite worlds [S1, unofficial]. It has been adapted for scientific volume rendering to handle datasets exceeding GPU memory limits, often using BSP trees or paged memory systems [S6][S4, unofficial]. Modern implementations use asynchronous task queues, quality-scaling, and ray-guided visibility tracking for real-time performance [S7, unofficial][S5, unofficial].

## Sources
[S1] EmaMaker/voxel-engine, https://github.com/EmaMaker/voxel-engine, fetched 2026-10-26 (unofficial)
[S2] Kaefaell/VoxelDemo, https://github.com/Kaefaell/VoxelDemo, fetched 2026-10-27 (unofficial)
[S3] TsokasGit/primitive-voxels-godot, https://github.com/TsokasGit/primitive-voxels-godot, fetched 2026-10-27 (unofficial)
[S4] Jay2645/VoxelGenerator, https://github.com/Jay2645/VoxelGenerator, fetched 2026-10-27 (unofficial)
[S5] Show HN: Kiln – WebGPU-native out-of-core volume rendering for multi-GB datasets, https://github.com/MPanknin/kiln-render, fetched 2026-10-26 (unofficial)
[S6] A Hybrid CPU-GPU Approach for Memory-Efficient Volume Rendering of Medical Image Data, https://doi.org/10.24132/csrn.2026-d53, fetched 2026-10-26
[S7] Phase 9: Voxel Surface Exploration, https://github.com/LundstedtAdam/SolarSystem/pull/4, fetched 2026-10-28 (unofficial)
[S8] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)
