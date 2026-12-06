# World Function / Neighbor Query

Also called: Querying neighboring chunks, World block access

## Overview
The World Function / Neighbor Query is a method for accessing voxel data across chunk boundaries by abstracting local chunk bounds into a global coordinate system [S1, unofficial]. It solves the problem of boundary checks during mesh generation and block updates by allowing any voxel coordinate to be queried regardless of which chunk owns it, eliminating the need to duplicate or pad voxel data at chunk edges [S1, unofficial]. It differs from direct chunk access by centralizing boundary logic into a single query function that handles out-of-bounds and unloaded regions, whereas sibling methods like [Chunk Neighbor Retrieval](6783-chunk-neighbor-retrieval.md) explicitly fetch neighbor chunk coordinates for face-adjacent access [G].

## How it works
The method defines a global function that accepts world block coordinates, determines the owning chunk, and returns the block ID or a sentinel value [S1, unofficial].

**Inputs and Outputs:**
- Input: World block coordinates $(x, y, z)$ [S1, unofficial].
- Output: Block ID (integer), $0$ for air, or $-2$ for out-of-bounds/unloaded [S1, unofficial].

**Data Structures:**
- Chunk storage: A map or array mapping chunk coordinates $(cx, cy, cz)$ to chunk data structures [G].
- Chunk data: Contains a 3D array of block IDs of size $S \times S \times S$, where $S$ is the chunk size [G].
- Sentinel values: $0$ for air, $-2$ for out-of-bounds/unloaded [S1, unofficial].

**Steps:**
1. Define a world function `get_block(x, y, z)` that accepts world block coordinates [S1, unofficial].
2. Compute the chunk coordinates $(cx, cy, cz)$ from the world block coordinates using integer division: $cx = \lfloor x / S \rfloor$, $cy = \lfloor y / S \rfloor$, $cz = \lfloor z / S \rfloor$, where $S$ is the chunk size [G].
3. Check if the chunk at $(cx, cy, cz)$ exists and is loaded [S1, unofficial].
4. Compute the local block coordinates $(lx, ly, lz)$ within the chunk: $lx = x \pmod S$, $ly = y \pmod S$, $lz = z \pmod S$ [G]. Handle negative modulo results if the language does not support mathematical modulo (e.g., ensure $lx \ge 0$) [G].
5. Retrieve the block ID from the chunk's data array at $(lx, ly, lz)$ [S1, unofficial].
6. Return the block ID, $0$ for air, or $-2$ for out-of-bounds/unloaded [S1, unofficial].
7. During mesh generation, call the world function instead of checking local chunk bounds [S1, unofficial].

**Parameters:**
- $S$: Chunk size. Typical values are $16$ or $32$ blocks per dimension [G].
- Return value for air: $0$ [S1, unofficial].
- Return value for out-of-bounds/unloaded: $-2$ [S1, unofficial].

**Pitfalls:**
- Requires adding conditional checks to the meshing logic to handle the $-2$ sentinel, which prevents meshing sides of unloaded chunks [S1, unofficial].
- Avoids duplicating voxel data across chunk boundaries, but requires careful handling of negative coordinates in modulo operations [S1, G, unofficial].
- Precision issues may arise if chunk coordinates are computed incorrectly for negative world coordinates [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def get_block(world_x, world_y, world_z, chunk_size, chunk_map):
    # Step 2: Compute chunk coordinates
    chunk_x = math.floor(world_x / chunk_size)
    chunk_y = math.floor(world_y / chunk_size)
    chunk_z = math.floor(world_z / chunk_size)

    # Step 3: Check if chunk exists and is loaded
    chunk_key = (chunk_x, chunk_y, chunk_z)
    if chunk_key not in chunk_map:
        return -2  # Out-of-bounds or unloaded

    chunk_data = chunk_map[chunk_key]

    # Step 4: Compute local block coordinates
    local_x = world_x % chunk_size
    local_y = world_y % chunk_size
    local_z = world_z % chunk_size

    # Handle negative modulo results for languages where % can return negative
    if local_x < 0:
        local_x += chunk_size
    if local_y < 0:
        local_y += chunk_size
    if local_z < 0:
        local_z += chunk_size

    # Step 5: Retrieve block ID
    block_id = chunk_data[local_x][local_y][local_z]

    # Step 6: Return block ID (0 for air is implicit if stored as 0)
    return block_id
```

## Subtopics

### Cross-Chunk Boundary Block Retrieval
Retrieves the block type at a voxel coordinate that lies outside the current chunk's bounds by checking adjacent loaded chunks [S2, unofficial]. If the coordinate along axis $d$ is negative ($<0$), it checks `nearbyChunks[0]` [S2, unofficial]. If null, it returns `UNKNOW_BLOCK` [S2, unofficial]. If not null, it adjusts the coordinate by adding the chunk size $S$ and returns the block data [S2, unofficial]. If the coordinate is within bounds, it returns the block from the current chunk's data array [S2, unofficial]. This variant is useful when the world function is not available or when optimizing for specific boundary cases in a voxel engine [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ for chunk lookup and block access, assuming hash map or array access for chunk storage [G].
- **Memory Complexity:** $O(1)$ additional memory per query, as no extra data structures are created [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales well with world size as long as chunk loading/unloading is efficient [G].
- **Strengths:** Simplifies boundary checks, avoids data duplication, and centralizes boundary logic [S1, unofficial].
- **Limitations:** Requires handling of sentinel values and potential negative modulo issues [S1, G, unofficial].
- **When to use:** When simplifying chunk updates and boundary checks without padding overhead is desired [S1, unofficial].
- **When not to use:** When direct chunk access is sufficient and boundary checks are rare [G].

## Background
The method originates from community discussions on voxel game development, specifically addressing inner face culling and chunk boundary management [S1, unofficial]. It was proposed as a simpler alternative to padding chunks with duplicate data, leveraging a global world function to abstract chunk boundaries [S1, unofficial]. The approach is used in voxel engines to streamline mesh generation and block updates [S1, unofficial].

## Sources
[S1] Tips for culling inner faces?, https://www.reddit.com/r/VoxelGameDev/comments/210u58/tips_for_culling_inner_faces/, fetched 2026-10-27 (unofficial)
[S2] zer0nim/ft_vox, https://github.com/zer0nim/ft_vox, fetched 2026-10-27 (unofficial)
