# Chunk Data Modification & Queue Management
## Overview
Processes chunk modifications, expands sparse voxel arrays when necessary, updates block types, tracks adjacent chunks for mesh regeneration, and queues affected chunks for mesh loading [S1, unofficial]. It differs from [Sparse Voxel Octree Representation](2340-sparse-voxel-octree-representation.md) by using fixed-size 3D blocks with lazy sparse expansion, and from [Chunk Border Neighbor Access](2860-chunk-border-neighbor-access.md) by actively managing a queue of affected chunks for downstream mesh loading [S1, unofficial].
## How it works
**Inputs:** Mutable chunk data reference, local position within the chunk, block type/value to set [G].
**Outputs:** Updated chunk data, modified `adj_chunk_set`, queued chunks for mesh loading [S1, unofficial].

**Data Structures:**
- `chunk_data`: Mutable reference to the chunk's voxel storage [G].
- `voxel_array`: Flat array of block data. If length is 1, it represents a sparse chunk filled with a single block type [S1, unofficial].
- `adj_chunk_set`: Set of adjacent chunk indices that require mesh regeneration [G].
- `CHUNK_SIZE_I32`: Integer constant for chunk dimension (typically 32) [S1, unofficial].

**Steps:**
1. Retrieve mutable chunk data. If `None`, skip processing [S1, unofficial].
2. If `voxel_array` length is 1, expand to full chunk size (`CHUNK_SIZE_I32^3`) by duplicating the single block data into all positions [S1, unofficial].
3. Calculate the flat index in the voxel array:
   $$i = \text{local\_pos}.x + \text{local\_pos}.y \times \text{CHUNK\_SIZE\_I32} + \text{local\_pos}.z \times \text{CHUNK\_SIZE\_I32}^2$$
   where `local_pos` is the position relative to the chunk origin [G].
4. Update the voxel block type at index `i` with the new value [G].
5. If the modification occurs at a chunk edge (i.e., any coordinate of `local_pos` is 0 or `CHUNK_SIZE_I32 - 1`), add the adjacent chunk index to `adj_chunk_set` [G].
6. Queue the current chunk and all chunks in `adj_chunk_set` for mesh loading [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vec3_to_index(pos, stride):
    return pos.x + pos.y * stride + pos.z * stride * stride

def get_adjacent_chunk_indices(local_pos, chunk_size):
    neighbors = set()
    if local_pos.x == 0:
        neighbors.add((-1, 0, 0))
    elif local_pos.x == chunk_size - 1:
        neighbors.add((1, 0, 0))
    if local_pos.y == 0:
        neighbors.add((0, -1, 0))
    elif local_pos.y == chunk_size - 1:
        neighbors.add((0, 1, 0))
    if local_pos.z == 0:
        neighbors.add((0, 0, -1))
    elif local_pos.z == chunk_size - 1:
        neighbors.add((0, 0, 1))
    return neighbors

def process_chunk_modification(chunk_data, local_pos, new_block_type, chunk_index, chunk_size=32):
    if chunk_data is None:
        return

    if len(chunk_data.voxel_array) == 1:
        single_block = chunk_data.voxel_array[0]
        chunk_data.voxel_array = [single_block] * (chunk_size ** 3)

    i = vec3_to_index(local_pos, chunk_size)
    chunk_data.voxel_array[i] = new_block_type

    adj_chunk_set = set()
    for offset in get_adjacent_chunk_indices(local_pos, chunk_size):
        adj_chunk_set.add((chunk_index.x + offset[0], chunk_index.y + offset[1], chunk_index.z + offset[2]))

    mesh_queue = []
    mesh_queue.append(chunk_index)
    for adj_idx in adj_chunk_set:
        mesh_queue.append(adj_idx)
    return mesh_queue
```
## Subtopics

### [Chunk State Machine](19180-chunk-state-machine.md)
Chunks use bitwise flags to track processing state. It operates alongside the parent [Chunk Data Modification & Queue Management](4427-chunk-data-modification-queue-management.md) to track chunk modifications and queue affected chunks for processing [G].

### Chunk-based Terrain Modification via List & Filtering
Stores user terrain edits as uncompressed lists of larger chunks, rendering them with bilinear filtering to smooth the subtraction [S2, unofficial]. Changes are stored as they occur in an uncompressed list, grouped into larger chunks (e.g., 16^3 voxels per chunk) instead of individual voxels [S2, unofficial]. Rendering uses bilinear filtering to smooth the subtraction, which produces a curved surface between voxels but a curved stair-step effect across them [S2, unofficial].

### Chunk Data Layout & Modification
Not given in the provided source passages.

## Operating characteristics
## Background
## Sources
[S1] Binary Greedy Voxel Meshing Algorithm, https://github.com/TanTanDev/binary_greedy_mesher_demo, fetched 2026-10-26 (unofficial)
[S2] How Does It Work?, https://www.voxelquest.com/news/how-does-it-work, fetched 2026-10-29 (unofficial)
[S3] Javier-Garzo/Marching-cubes-on-Unity-3D, https://github.com/Javier-Garzo/Marching-cubes-on-Unity-3D, fetched 2026-10-26 (unofficial)
