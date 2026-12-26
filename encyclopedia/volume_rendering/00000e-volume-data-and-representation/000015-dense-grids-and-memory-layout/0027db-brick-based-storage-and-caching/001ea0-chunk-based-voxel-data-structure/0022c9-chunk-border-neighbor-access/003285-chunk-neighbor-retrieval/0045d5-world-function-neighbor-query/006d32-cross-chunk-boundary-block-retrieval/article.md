# Cross-Chunk Boundary Block Retrieval
Also called: getBlockOutside
## Overview
Retrieves the block type at a voxel coordinate that lies outside the current chunk's bounds by checking adjacent loaded chunks [S1, unofficial]. It handles out-of-bounds or unloaded regions during mesh generation [S1, unofficial].
## How it works
**Inputs and outputs:**
- Input: `coord` (3D voxel coordinate), `sz` (chunk size), `nearbyChunks` (array of pointers to adjacent chunks), `current_chunk` (the active chunk) [S1, unofficial].
- Output: Block type (e.g., `uint8_t` or enum), or `UNKNOW_BLOCK` if the neighbor is not loaded [S1, unofficial].

**Data structures:**
- `nearbyChunks`: An array of chunk pointers with a fixed size and order implied by the source indexing [S1, unofficial].
- `UNKNOW_BLOCK`: A sentinel value indicating an unloaded or non-existent chunk [S1, unofficial].

**Steps:**
1. Check if the coordinate is within the current chunk's bounds [S1, unofficial].
2. If the coordinate along axis $d$ is negative ($< 0$):
   - Check `nearbyChunks[0]` [S1, unofficial].
   - If `nearbyChunks[0]` is null, return `UNKNOW_BLOCK` [S1, unofficial].
   - If not null, adjust the coordinate by adding `sz` to map it into the neighbor's local coordinate space [S1, unofficial].
   - Return the block data from the neighbor chunk at the adjusted coordinate [S1, unofficial].
3. If the coordinate is within the current chunk's bounds, return the block from the current chunk's data array [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
UNKNOW_BLOCK = 0

def get_block_outside(coord, sz, nearby_chunks, current_chunk):
    if 0 <= coord.x < sz and 0 <= coord.y < sz and 0 <= coord.z < sz:
        return current_chunk.data[coord.x][coord.y][coord.z]

    if coord.x < 0:
        neighbor = nearby_chunks[0]
        if neighbor is None:
            return UNKNOW_BLOCK
        local_coord = (coord.x + sz, coord.y, coord.z)
        return neighbor.data[local_coord[0]][local_coord[1]][local_coord[2]]

    return UNKNOW_BLOCK
```
*Note: The source only explicitly details the negative axis case. Implementation for positive axes and other dimensions is not given in the sources [S1, unofficial].*

**Parameters:**
- `sz`: Chunk size. Not given in the sources [S1, unofficial].
- `nearby_chunks`: Array of chunk pointers. Fixed size and order implied by source indexing [S1, unofficial].

**Edge cases and pitfalls:**
- `UNKNOW_BLOCK`: Returned when a neighbor chunk is not loaded. The caller must handle this, likely by not rendering faces adjacent to empty space or by triggering chunk loading [S1, unofficial].
- Boundaries: The source only explicitly details the negative axis check. Implementation for positive axes and other dimensions is not given in the sources [S1, unofficial].

## Subtopics

### [Chunk Boundary Occlusion Culling](24534-chunk-boundary-occlusion-culling.md)
A method to determine if a voxel face on the boundary of a chunk is hidden by the absence of a neighboring chunk, preventing rendering of faces adjacent to empty space. It uses the result of boundary retrieval to optimize rendering.

## Operating characteristics
- Time complexity: Not given in the sources [S1, unofficial].
- Memory complexity: Not given in the sources [S1, unofficial].
- Strengths: Not given in the sources [S1, unofficial].
- Limitations: Not given in the sources [S1, unofficial].
- When to use: Not given in the sources [S1, unofficial].
- When not to use: Not given in the sources [S1, unofficial].

## Background
Originated in the `ft_vox` project, a simple voxel engine in OpenGL with custom procedural generation [S1, unofficial].

## Sources
[S1] zer0nim/ft_vox, https://github.com/zer0nim/ft_vox, fetched 2026-10-27 (unofficial)
