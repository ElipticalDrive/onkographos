# Asynchronous Chunk Generation Scheduling

Also called: LoadChunkFromList, chunk loading queue, pending chunk processor

## Overview
Asynchronous Chunk Generation Scheduling controls the rate at which pending voxel chunks are processed from a queue to prevent frame-rate drops during world generation [S2, unofficial]. It solves the problem of synchronous mesh generation blocking the main thread by limiting the number of chunks generated per frame [S2, unofficial].

## How it works
The method processes a list of pending chunk positions, validating regions and generating voxel data or retrieving saved data [S1, unofficial][S2, unofficial]. It supports both synchronous (all-at-once) and asynchronous (throttled) modes [S2, unofficial].

**Inputs and Outputs:**
- Input: `pendingChunks` (list of chunk coordinate strings), `asyncChunkGeneration` (boolean flag) [S1, unofficial][S2, unofficial].
- Output: Updated `pendingChunks` list (processed items removed), generated chunk meshes/voxels added to the scene graph or data store [S1, unofficial][S2, unofficial].

**Data Structures:**
- `pendingChunks`: An array of strings representing chunk coordinates in the format `'x|y|z'` [S2, unofficial].
- `chunkDict`: A dictionary/map storing generated chunks, keyed by chunk position [S1, unofficial].
- `REGION_SIZE`: Integer constant defining the size of a region in chunks [S1, unofficial].
- `CHUNK_SIDE`: Integer constant defining the side length of a chunk in world units [S1, unofficial].

**Parameters:**
- `asyncChunkGeneration`: Boolean. If `false`, processes all pending chunks synchronously. If `true`, processes a fraction of the queue per frame [S2, unofficial]. S1 states loading one chunk per frame, while S2 specifies processing 10% of the queue per tick when throttled [S1, unofficial][S2, unofficial].

**Steps:**
1. If `chunkLoadList` (referred to as `pendingChunks` in the queue logic) is empty, return immediately [S1, unofficial].
2. Determine the number of chunks to process (`count`):
   - If `asyncChunkGeneration` is `false`: `count = pendingChunks.length` [S2, unofficial].
   - If `asyncChunkGeneration` is `true`: `count = pendingChunks.length * 0.1`, clamped such that `1 <= count <= pendingChunks.length` [S2, unofficial].
3. Iterate `i` from `0` to `count - 1`:
   a. Parse `pendingChunks[i]` by splitting on `'|'` to obtain coordinate strings `x_str`, `y_str`, `z_str` [S2, unofficial].
   b. Convert coordinates to integers using bitwise OR `|0` (or equivalent truncation): `cx = int(x_str)`, `cy = int(y_str)`, `cz = int(z_str)` [S2, unofficial].
   c. Calculate the region position:
      $$ regionX = \lfloor cx / REGION\_SIZE \rfloor $$
      $$ regionY = \lfloor cy / REGION\_SIZE \rfloor $$
      [S1, unofficial]
   d. Determine if the chunk is the first in its region:
      $$ chunkIndexInRegion = cx \pmod{REGION\_SIZE} $$
      [S1, unofficial]
   e. Generate or load chunk data:
      - If `chunkIndexInRegion != 0`: Load chunk data from the region's stored data [S1, unofficial].
      - If `chunkIndexInRegion == 0`: Generate new voxel data using `noiseManager.GenerateChunkData(key)` [S1, unofficial].
   f. Create the chunk object (e.g., a GameObject with MeshFilter and MeshRenderer) [S1, unofficial].
   g. Set the chunk's world position:
      $$ position.x = cx \times CHUNK\_SIDE $$
      $$ position.y = 0 $$
      $$ position.z = cy \times CHUNK\_SIDE $$
      [S1, unofficial]
   h. Add the chunk to `chunkDict` and mark it for removal from the queue [S1, unofficial].
   i. If the system is a client (`isClient`), call `showChunk(chunk)` to render it [S2, unofficial].
4. After the loop, if `count > 0`, remove the processed chunks from the front of `pendingChunks` via `splice(0, count)` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_chunk_queue(pending_chunks, async_chunk_generation, region_size, chunk_side, noise_manager, is_client, chunk_dict):
    if not pending_chunks:
        return

    if not async_chunk_generation:
        count = len(pending_chunks)
    else:
        count = int(len(pending_chunks) * 0.1)
        count = max(1, min(count, len(pending_chunks)))

    for i in range(count):
        chunk_str = pending_chunks[i]
        parts = chunk_str.split('|')
        cx = int(parts[0])
        cy = int(parts[1])
        cz = int(parts[2])

        region_x = cx // region_size
        region_y = cy // region_size
        chunk_index_in_region = cx % region_size

        if chunk_index_in_region != 0:
            # Sources do not specify region data retrieval logic [G]
            chunk_data = load_from_region_data(region_x, region_y, cx, cy, cz)
        else:
            chunk_data = noise_manager.generate_chunk_data(cx, cy, cz)

        chunk = create_chunk_object(chunk_data)
        chunk.position.x = cx * chunk_side
        chunk.position.y = 0
        chunk.position.z = cy * chunk_side

        chunk_dict[(cx, cy, cz)] = chunk

        if is_client:
            show_chunk(chunk)

    if count > 0:
        del pending_chunks[:count]

def create_chunk_object(data):
    # Standard object creation [G]
    class Chunk:
        def __init__(self, d):
            self.data = d
            self.position = type('Pos', (), {'x': 0, 'y': 0, 'z': 0})()
    return Chunk(data)

def load_from_region_data(rx, ry, cx, cy, cz):
    # Sources do not specify region data retrieval logic [G]
    return {'type': 'loaded', 'coords': (cx, cy, cz)}

def show_chunk(chunk):
    # Standard render call [G]
    pass
```

**Edge Cases and Pitfalls:**
- If `count` is 0 (e.g., empty list or logic error), no chunks are processed, preventing UI freezes [S2, unofficial].
- Chunk positions are stored as strings; parsing must handle the `'|'` delimiter correctly [S2, unofficial].
- Integer conversion must be robust; using bitwise OR `|0` in JavaScript ensures integer truncation [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(k)$ per frame, where $k$ is the number of chunks processed per frame [S2, unofficial].
- **Memory Complexity:** $O(1)$ additional memory for the scheduling logic, excluding the memory required for the generated chunk meshes themselves [G].
- **Performance:** Prevents frame drops by limiting generation work per frame [S2, unofficial].
- **Limitations:** Still runs on the main thread, so heavy generation can cause stutter if the per-frame cost of a single chunk is high [G]. Does not handle dependencies between chunks [G].
- **When to use:** When main-thread generation is acceptable but needs rate-limiting to maintain responsiveness [G].
- **When not to use:** When generation is too heavy for the main thread or when chunks depend on neighbors being generated first [G].

## Background
This method is derived from implementations in voxel engine frameworks, specifically noted in the Unity-based Marching Cubes implementation [S1, unofficial] and the JavaScript voxel-engine-stackgl project [S2, unofficial]. It represents a pragmatic approach to managing world generation load in real-time applications where full asynchronous offloading is not required or feasible [G].

## Sources
[S1] Javier-Garzo/Marching-cubes-on-Unity-3D, https://github.com/Javier-Garzo/Marching-cubes-on-Unity-3D, fetched 2026-10-26 (unofficial)
[S2] voxel/voxel-engine-stackgl, https://github.com/voxel/voxel-engine-stackgl, fetched 2026-10-27 (unofficial)
