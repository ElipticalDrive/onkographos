# World Function / Neighbor Query

Also called: Querying neighboring chunks, World block access

## Overview
The World Function / Neighbor Query is a global coordinate access abstraction that maps arbitrary voxel coordinates to block data, regardless of chunk boundaries [S1, unofficial]. It solves the problem of accessing data in adjacent or unloaded chunks during operations like mesh generation, eliminating the need for explicit boundary logic in local chunk structures [S1, unofficial].

## How it works
**Inputs:** A voxel coordinate $(x, y, z)$ in the global world space [S1, unofficial].
**Outputs:** An integer block ID [S1, unofficial].
**Return Values:**
- Positive integer: The ID of the block at the specified coordinate [S1, unofficial].
- $0$: The block is air [S1, unofficial].
- $-2$: The coordinate is out-of-bounds or the target chunk is not loaded/unavailable [S1, unofficial].

**Data Structures:**
The method uses a global lookup structure to store loaded chunks [G]. Each chunk is identified by integer coordinates $(cx, cy, cz)$ corresponding to its position in the world grid [G]. The mapping from global voxel coordinates to chunk coordinates is defined by integer division [G].

**Steps:**
1. Define a world function that accepts block coordinates [S1, unofficial].
2. Compute chunk coordinates from block coordinates [S1, unofficial].
3. Check the target chunk for the requested block [S1, unofficial].
4. Return block ID, $0$ for air, or $-2$ for out-of-bounds/unloaded [S1, unofficial].
5. During mesh generation, call the world function instead of checking local chunk bounds [S1, unofficial].

**Formulas:**
Let $S$ be the chunk size in voxels. The chunk coordinates $(cx, cy, cz)$ for a voxel $(x, y, z)$ are:
$$cx = \lfloor x / S \rfloor, \quad cy = \lfloor y / S \rfloor, \quad cz = \lfloor z / S \rfloor$$
The local coordinates $(lx, ly, lz)$ within the chunk are:
$$lx = x \pmod S, \quad ly = y \pmod S, \quad lz = z \pmod S$$
Floor division is required for chunk coordinate calculation to handle negative coordinates correctly [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_block(x, y, z, chunk_size, chunks):
    # Step 2: Compute chunk coordinates using floor division
    cx = x // chunk_size
    cy = y // chunk_size
    cz = z // chunk_size

    # Step 3: Check target chunk in global registry
    if (cx, cy, cz) not in chunks:
        return -2  # Out-of-bounds or unloaded [S1, unofficial]

    chunk = chunks[(cx, cy, cz)]

    # Calculate local offset within the chunk
    lx = x % chunk_size
    ly = y % chunk_size
    lz = z % chunk_size

    # Step 4: Retrieve block ID from chunk data
    # chunk data layout not specified in sources [G]
    block_id = chunk[lx][ly][lz]

    # Step 5: Return result (0 is air, positive is block, -2 is error)
    return block_id
```

**Parameters:**
- `chunk_size`: Not given in the sources [S1, unofficial].
- `air_id`: Constant $0$ [S1, unofficial].
- `unloaded_id`: Constant $-2$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Negative Coordinates:** Ensure floor division is used for chunk coordinate calculation. Standard integer division in some languages truncates toward zero, which causes errors for negative coordinates (e.g., voxel $-1$ should belong to chunk $-1$, not $0$) [G].
- **Boundary Checks:** The meshing logic must call this world function instead of checking local chunk bounds. This avoids duplicating voxel data across chunk boundaries but requires adding conditional checks to the meshing logic [S1, unofficial].
- **Unloaded Chunks:** The function must gracefully handle cases where the target chunk has not been loaded into memory, returning the designated error code to prevent crashes [S1, unofficial]. The $-2$ return value ensures that chunk sides bordering unloaded regions are not meshed [S1, unofficial].

## Subtopics

### [Cross-Chunk Boundary Block Retrieval](21279-cross-chunk-boundary-block-retrieval.md)
Retrieves the block type at a voxel coordinate that lies outside the current chunk's bounds by checking adjacent loaded chunks. It handles out-of-bounds or unloaded regions during mesh generation. It sets itself apart by providing a localized, axis-aligned boundary check specifically for chunk edges, rather than a full global world function.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Simplifies mesh generation and neighbor queries by removing explicit boundary checks from local chunk logic [S1, unofficial]. Avoids the overhead of padding chunks with extra data [S1, unofficial].
- **Limitations:** Requires a global registry of loaded chunks [G].
- **When to Use:** When generating meshes or performing neighbor checks that span chunk boundaries, especially in dynamic voxel worlds where chunks are loaded/unloaded frequently [S1, unofficial].
- **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
The concept originates from voxel game development practices, specifically in the context of efficient mesh generation and chunk management [S1, unofficial]. It was discussed in community forums as a method to simplify chunk updates and boundary checks without the overhead of padding [S1, unofficial]. The approach allows for cleaner separation between chunk data storage and global world access logic [S1, unofficial].

## Sources
[S1] Tips for culling inner faces? : r/VoxelGameDev, https://www.reddit.com/r/VoxelGameDev/comments/210u58/tips_for_culling_inner_faces/, fetched 2026-10-27 (unofficial)
