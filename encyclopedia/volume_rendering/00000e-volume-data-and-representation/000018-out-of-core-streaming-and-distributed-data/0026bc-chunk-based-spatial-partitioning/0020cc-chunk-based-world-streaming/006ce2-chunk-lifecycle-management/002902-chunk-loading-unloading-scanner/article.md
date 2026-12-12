# Chunk Loading/Unloading Scanner

Also called: Chunk Load/Unload Distance Culling, Chunk Load/Unload Logic, Render Distance Chunk Management, ScannerPlugin, Spatial Chunk Culling

## Overview
The Chunk Loading/Unloading Scanner identifies which chunks need to be loaded or unloaded based on the camera's current and previous chunk position, using offset grids to determine load and unload areas [S1, unofficial]. It loads chunks within a render distance radius and unloads chunks beyond a threshold, sorting them by distance to optimize the loading order [S2, unofficial]. It differs from [Chunk Visibility Culling](5031-chunk-visibility-culling.md) by operating on spatial proximity and lifecycle queues rather than geometric frustum intersection, and from [Dynamic Chunk Generation with Radius](4002-dynamic-chunk-generation-with-radius.md) by focusing on data residency management rather than procedural generation triggers [S1, S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   Camera world position ($P_{cam}$) [S1, S2, unofficial].
*   Previous frame's chunk position ($C_{prev}$) [S1, unofficial].
*   Render distance in chunks ($R$) [S2, unofficial].
*   Chunk size in world units ($S$) [S1, unofficial].
*   Set of currently loaded chunk indices [S1, S2, unofficial].

**Outputs:**
*   List of chunk indices to load [S1, unofficial].
*   List of chunk indices to unload [S1, S2, unofficial].
*   Updated previous chunk position ($C_{prev}$) [S1, unofficial].

### Data Structures
The scanner maintains state to track progress and pending operations using a `Scanner` struct [S1, unofficial]:
*   `prev_chunk_pos`: `IVec3`. Stores the chunk coordinates from the previous frame [S1, unofficial].
*   `checks_per_frame`: `usize`. Limit on the number of chunks visited per frame. Default: $32 \times 32 \times 32$ [S1, unofficial].
*   `data_offset`: `usize`. Radius for data loading offsets. Calculated as $R + 1$ [S1, unofficial].
*   `mesh_offset`: `usize`. Radius for mesh loading offsets. Calculated as $R$ [S1, unofficial].
*   `unresolved_data_load`: `Vec<IVec3>`. Queue of chunk positions requiring data loading [S1, unofficial].
*   `unresolved_mesh_load`: `Vec<IVec3>`. Queue of chunk positions requiring mesh generation/loading [S1, unofficial].
*   `unresolved_data_unload`: `VecDeque<IVec3>`. Queue of chunk positions requiring data unloading [S1, unofficial].
*   `unresolved_mesh_unload`: `VecDeque<IVec3>`. Queue of chunk positions requiring mesh unloading [S1, unofficial].
*   `data_sampling_offsets`: `Vec<IVec3>`. Precomputed offsets for the data loading area [S1, unofficial].
*   `mesh_sampling_offsets`: `Vec<IVec3>`. Precomputed offsets for the mesh loading area [S1, unofficial].

### Steps
1.  **Calculate Current Chunk Position**: Convert the camera's world position to chunk coordinates using a centering offset and fixed chunk size scaling [S1, unofficial]. The formula is $C_{curr} = \lfloor (P_{cam} - O) / S \rfloor$, where $O$ is an origin offset (e.g., $16.0$) and $S$ is the chunk size (e.g., $32.0$) [S1, unofficial]. Alternatively, if the world origin aligns with chunk boundaries: $C_{curr} = \lfloor P_{cam} / S \rfloor$ [S2, unofficial].
2.  **Check for Position Change**: Compare $C_{curr}$ with $C_{prev}$. If $C_{curr} == C_{prev}$, skip processing for this frame [S1, unofficial].
3.  **Generate Sampling Offsets**: Create lists of relative chunk offsets. The data area uses radius $R+1$ and the mesh area uses radius $R$ [S1, unofficial]. For loading optimization, iterate $x, y, z$ from $-R$ to $R$, collect offsets where at least one coordinate is at the boundary, then sort them by squared Euclidean distance $x^2 + y^2 + z^2$ [S2, unofficial].
4.  **Define Load and Unload Areas**: Construct spatial regions by adding sampling offsets to the current and previous chunk positions: $A_{load} = C_{curr} + \text{DataSamplingOffsets}$ and $A_{unload\_prev} = C_{prev} + \text{DataSamplingOffsets}$ [S1, unofficial].
5.  **Compute Differences**: Determine specific chunks to add or remove by finding the set difference: $\text{ChunksToLoad} = A_{load} \setminus A_{unload\_prev}$ and $\text{ChunksToUnload} = A_{unload\_prev} \setminus A_{load}$ [S1, unofficial]. Separate results into data and mesh queues [S1, unofficial].
6.  **Apply Safety Buffer for Unloading**: Mark chunks for deletion only if their axis-aligned distance from $C_{curr}$ exceeds $R + B_{safe}$ in any dimension [S3, unofficial]. Some implementations use a fixed multiplier, unloading chunks if the axis-aligned distance exceeds $R \times 8$ [S2, unofficial].
7.  **Update Queues**: Add chunks in $\text{ChunksToLoad}$ to unresolved load queues [S1, unofficial]. Remove chunks already in load queues from unload queues (and vice versa) to avoid conflicts [S1, unofficial]. Sort unresolved load queues by squared distance to $C_{curr}$ to prioritize nearby chunks [S1, unofficial].
8.  **Execute Unloads (Deferred)**: Queue indices for later processing instead of freeing resources immediately to avoid high overhead [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Minimal type definitions to ensure self-contained, valid Python
class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __truediv__(self, scalar): return Vec3(self.x / scalar, self.y / scalar, self.z / scalar)
    def floor(self): return IVec3(int(self.x) if self.x >= 0 else int(self.x) - (1 if self.x != int(self.x) else 0),
                                  int(self.y) if self.y >= 0 else int(self.y) - (1 if self.y != int(self.y) else 0),
                                  int(self.z) if self.z >= 0 else int(self.z) - (1 if self.z != int(self.z) else 0))

class IVec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, other): return IVec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __eq__(self, other): return self.x == other.x and self.y == other.y and self.z == other.z
    def __hash__(self): return hash((self.x, self.y, self.z))
    def __iter__(self): return iter((self.x, self.y, self.z))

def process_chunk_scanner(camera_pos, prev_chunk_pos, chunk_size, render_dist, buffer_safe, loaded_chunks):
    """
    Determines chunks to load and unload based on camera movement.
    Args:
        camera_pos: Vec3, world position of the camera.
        prev_chunk_pos: IVec3, chunk coordinates from the previous frame.
        chunk_size: float, size of one chunk in world units.
        render_dist: int, number of chunks to load around the player.
        buffer_safe: int, additional buffer rows before deletion.
        loaded_chunks: set[IVec3], set of currently loaded chunk coordinates.
    Returns:
        load_queue: list[IVec3], chunks to load.
        unload_queue: list[IVec3], chunks to unload.
        new_prev_chunk_pos: IVec3, updated previous chunk position.
    """
    # Step 1: Calculate current chunk position
    origin = Vec3(16.0, 16.0, 16.0)
    current_chunk_pos = ((camera_pos - origin) / chunk_size).floor()
    
    # Step 2: Check for position change
    if current_chunk_pos == prev_chunk_pos:
        return [], [], prev_chunk_pos
    
    # Step 3: Generate sampling offsets
    data_offset = render_dist + 1
    data_offsets = []
    for x in range(-data_offset, data_offset + 1):
        for y in range(-data_offset, data_offset + 1):
            for z in range(-data_offset, data_offset + 1):
                if abs(x) == data_offset or abs(y) == data_offset or abs(z) == data_offset:
                    data_offsets.append(IVec3(x, y, z))
    data_offsets.sort(key=lambda o: o.x**2 + o.y**2 + o.z**2)
    
    # Step 4: Define load and unload areas
    load_area = {current_chunk_pos + offset for offset in data_offsets}
    unload_prev_area = {prev_chunk_pos + offset for offset in data_offsets}
    
    # Step 5: Compute differences
    chunks_to_load = load_area - unload_prev_area
    chunks_to_unload = unload_prev_area - load_area
    
    # Step 6: Apply safety buffer for unloading
    final_unload_queue = []
    for chunk in chunks_to_unload:
        dx = abs(current_chunk_pos.x - chunk.x)
        dy = abs(current_chunk_pos.y - chunk.y)
        dz = abs(current_chunk_pos.z - chunk.z)
        # Check deletion threshold: exceeds render distance + buffer in any axis [S3, unofficial]
        if dx > render_dist + buffer_safe or dy > render_dist + buffer_safe or dz > render_dist + buffer_safe:
            final_unload_queue.append(chunk)
            
    # Step 7: Update queues and sort
    chunks_to_load_list = list(chunks_to_load)
    chunks_to_load_list.sort(key=lambda c: (c.x - current_chunk_pos.x)**2 + 
                                     (c.y - current_chunk_pos.y)**2 + 
                                     (c.z - current_chunk_pos.z)**2)
                                     
    return chunks_to_load_list, final_unload_queue, current_chunk_pos
```

### Parameters
*   `checks_per_frame`: Number of chunks visited per frame. Default: $32 \times 32 \times 32$ [S1, unofficial].
*   `render_dist` ($R$): Number of chunks to load around the player. Used as base for loading radius and unload threshold multiplier [S2, unofficial].
*   `buffer_safe` ($B_{safe}$): Additional buffer rows around render distance before deletion. Typical value: Not specified in the sources [S3, unofficial].
*   `unload_threshold_multiplier` ($M_{unload}$): Chunks are unloaded when their axis-aligned distance exceeds $R \times M_{unload}$. Value: 8 [S2, unofficial].

### Edge Cases and Pitfalls
*   **Resource Unloading Overhead**: Directly freeing GPU resources (e.g., ID3D12) during the unload loop causes significant performance overhead. The solution is to queue indices for later processing rather than freeing immediately [S2, unofficial].
*   **Precision**: Chunk position calculation must handle negative coordinates correctly. Using integer division or floor functions ensures consistent grid alignment [S1, S2, unofficial].

## Subtopics

### [Chunk Visibility Culling](5031-chunk-visibility-culling.md)
Determines visibility via frustum testing. Use when draw call reduction is the primary bottleneck, rather than memory bandwidth. Operates on loaded chunks.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Binary Greedy Voxel Meshing Algorithm, https://github.com/TanTanDev/binary_greedy_mesher_demo, fetched 2026-10-26 (unofficial)
[S2] rtarun9/voxel-engine, https://github.com/rtarun9/voxel-engine, fetched 2026-10-27 (unofficial)
[S3] zer0nim/ft_vox, https://github.com/zer0nim/ft_vox, fetched 2026-10-27 (unofficial)
