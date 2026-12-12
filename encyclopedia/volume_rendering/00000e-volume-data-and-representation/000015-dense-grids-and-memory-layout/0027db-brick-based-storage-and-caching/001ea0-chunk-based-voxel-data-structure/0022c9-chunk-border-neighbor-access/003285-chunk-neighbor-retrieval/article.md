# Chunk Neighbor Retrieval

Also called: GetAdjacentChunks, GetAllNeighborChunks

## Overview
Chunk Neighbor Retrieval is a method for determining the spatial coordinates of neighboring chunks relative to a given center chunk in a chunk-based voxel data structure [S1, unofficial]. It solves the problem of explicitly fetching the coordinates of adjacent chunks for subsequent processing [S1, unofficial]. It differs from [Chunk Border Neighbor Access](2860-chunk-border-neighbor-access.md) by focusing on direct coordinate retrieval rather than abstracting boundary logic into a unified coordinate system, and from [Padded Chunk Data Structure](4918-padded-chunk-data-structure.md) by relying on external neighbor lookups rather than internal data duplication [G].

## How it works
**Inputs and Outputs:**
- Input: `center_chunk`, a 3D integer coordinate $(x, y, z)$ representing the center chunk [S1, unofficial].
- Output: An array of 3D integer coordinates representing the neighbors [S1, unofficial].

**Data Structures:**
- `ChunkCoord`: A 3D integer coordinate tuple or struct containing fields $x$, $y$, and $z$ [G].
- `Neighbors`: A dynamic array or fixed-size list of `ChunkCoord` objects [G].

**Steps:**
The method provides two variants based on the required neighborhood scope: face-adjacent (6-neighbor) or full surrounding (26-neighbor) [S1, unofficial].
1. **Face-Adjacent Retrieval (6-Neighbor):** Reset the output array to size 6. Add `center_chunk` + $(1,0,0)$, $(-1,0,0)$, $(0,1,0)$, $(0,-1,0)$, $(0,0,1)$, $(0,0,-1)$ [S1, unofficial].
2. **Full Surrounding Retrieval (26-Neighbor):** Reset the output array to size 26. Loop $X$ from $-1$ to $1$, $Y$ from $-1$ to $1$, $Z$ from $-1$ to $1$. If $X$, $Y$, $Z$ are not all zero, add `center_chunk` + $(X,Y,Z)$ to the output [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from typing import NamedTuple, List

class ChunkCoord(NamedTuple):
    x: int
    y: int
    z: int

def get_face_adjacent_neighbors(center_chunk: ChunkCoord) -> List[ChunkCoord]:
    """Retrieves the 6 face-adjacent neighbor chunk coordinates."""
    neighbors = []
    offsets = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for dx, dy, dz in offsets:
        neighbors.append(ChunkCoord(center_chunk.x + dx, center_chunk.y + dy, center_chunk.z + dz))
    return neighbors

def get_all_neighbor_chunks(center_chunk: ChunkCoord) -> List[ChunkCoord]:
    """Retrieves all 26 surrounding neighbor chunk coordinates (including diagonals)."""
    neighbors = []
    for x in range(-1, 2):
        for y in range(-1, 2):
            for z in range(-1, 2):
                if x == 0 and y == 0 and z == 0:
                    continue
                neighbors.append(ChunkCoord(center_chunk.x + x, center_chunk.y + y, center_chunk.z + z))
    return neighbors
```

**Parameters and Edge Cases:**
- The method assumes a regular grid structure where chunk coordinates are contiguous integers [G].
- No boundary checks are performed within this method; it returns coordinates regardless of whether the chunk exists or is loaded [G].
- Precision issues are minimal as operations are integer-based [G].

## Subtopics

### [World Function / Neighbor Query](11595-world-function-neighbor-query.md)
Abstracts local chunk bounds into a global coordinate system to handle boundary checks and unloaded regions centrally, eliminating the need for explicit neighbor fetching in many cases [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ for both variants, as the number of neighbors (6 or 26) is constant and independent of the world size [G].
- **Memory Complexity:** $O(1)$ auxiliary space, storing a fixed number of coordinates [G].
- **Strengths:** Simple to implement, computationally inexpensive, and provides explicit neighbor identifiers for direct access [G].
- **Limitations:** Does not handle chunk existence or loading status; the caller must verify if the returned chunk coordinates are valid and loaded [G]. It does not abstract away boundary logic, requiring the caller to manage out-of-bounds conditions if the world has hard edges [G].

## Background
The method is documented in the context of voxel world generation and management, specifically within the `VoxelWorlds` project [S1, unofficial]. It serves as a low-level utility for navigating the chunk grid structure [G].

## Sources
[S1] draquel/VoxelWorlds, https://github.com/draquel/VoxelWorlds, fetched 2026-10-27 (unofficial)
