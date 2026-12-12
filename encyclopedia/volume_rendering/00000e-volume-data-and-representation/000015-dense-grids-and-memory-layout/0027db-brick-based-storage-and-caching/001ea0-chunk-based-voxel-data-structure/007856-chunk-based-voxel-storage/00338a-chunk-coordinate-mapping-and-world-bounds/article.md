# Chunk Coordinate Mapping and World Bounds

Also called: Chunk-based Voxelization and Position Mapping, Chunk-to-World Transform

## Overview
Chunk Coordinate Mapping and World Bounds decomposes a global voxel position into map-space chunk coordinates and chunk-local voxel coordinates [S1, S2, unofficial]. It differs from [Chunk Loading and Unloading via Hashmap and Area of Interest](4766-chunk-loading-and-unloading-via-hashmap-and-area-of-interest.md) by focusing strictly on the arithmetic translation between coordinate systems rather than the lifecycle management of chunk data structures, and from [Chunk Coordinate Normalization](12959-chunk-coordinate-normalization.md) by performing conversion without actively correcting invalid states [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: `pos` (global voxel position, typically `DNivec3` or integer triplet) [S1, unofficial].
*   Input: `chunkSize` (number of voxels along one axis per chunk) [S1, S2, S3, unofficial].
*   Output: `mapPos` (chunk position in map space) [S1, unofficial].
*   Output: `chunkPos` (local position within the chunk) [S1, unofficial].

**Data Structures:**
The method relies on integer arithmetic. The global position is an integer vector [G]. The chunk size is a scalar integer [G]. Not given in the sources.

**Steps:**
1.  **Calculate Chunk Index:** Compute the chunk index in the global grid by integer division of the global position by the chunk size [S1, unofficial].
    $$ \text{mapPos} = \lfloor \text{pos} / \text{chunkSize} \rfloor $$
2.  **Calculate Local Offset:** Compute the local position within the chunk by the modulo operation [S1, unofficial].
    $$ \text{chunkPos} = \text{pos} \pmod{\text{chunkSize}} $$

**Formulas:**
For a global position $P = (x, y, z)$ and chunk size $C$:
$$ \text{ChunkIndex}_i = \lfloor P_i / C \rfloor $$
$$ \text{LocalPos}_i = P_i - \text{ChunkIndex}_i \times C $$
Where $i \in \{x, y, z\}$ [S1, unofficial].
To handle negative coordinates consistently across programming languages, floor division must be used explicitly [S3, unofficial].
Some implementations use a fixed-point scaling approach to avoid floating-point division: $ \text{chunkMultiplier} = 100 / \text{chunkSize} $, $ \text{frac\_pos} = \lfloor |coord| \times 100 \rfloor \pmod{100} $, and adjusts the local position by mirroring it when $coord < 0$ [S3, unofficial].

**Parameters:**
*   `chunkSize`: Typical values are 16 or 32 voxels per axis, chosen based on memory/performance trade-offs [S2, S3, unofficial].
*   `chunkDistance`: Radius of loaded chunks around the viewer in chunk indices, used in conjunction with mapping to determine which chunks to load [S2, unofficial].
*   `chunkMultiplier`: Used in specific implementations to scale coordinates, calculated as $100 / \text{chunkSize}$ [S3, unofficial].

**Pitfalls:**
*   **Negative Coordinates:** Integer division and modulo operations behave differently for negative numbers in different programming languages [G]. In C++, `-1 / 32` truncates toward zero and `-1 % 32` yields `-1` [G]. This can lead to incorrect chunk indexing if the world extends into negative coordinates and the implementation assumes truncation toward zero aligns with the grid origin [S3, unofficial]. The local position must be normalized to $[0, \text{chunkSize}-1]$ [S3, unofficial].
*   **Boundary Errors:** Failing to handle the boundary between chunks correctly can cause sampling errors or gaps in rendering [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def map_chunk_coordinates(pos: tuple[int, int, int], chunk_size: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """
    Decomposes a global voxel position into chunk coordinates and local voxel coordinates.
    
    Args:
        pos: Global voxel position (x, y, z).
        chunk_size: Number of voxels per axis in a chunk.
        
    Returns:
        A tuple containing:
        - chunk_coords: The chunk index in the global grid (x, y, z).
        - local_coords: The local voxel position within the chunk (x, y, z).
    """
    chunk_coords = []
    local_coords = []
    
    for coord in pos:
        # Use floor division to handle negative coordinates correctly
        c_idx = coord // chunk_size
        l_idx = coord - c_idx * chunk_size
        
        chunk_coords.append(c_idx)
        local_coords.append(l_idx)
        
    return (tuple(chunk_coords), tuple(local_coords))
```

## Subtopics

### [Chunk Coordinate Normalization](12959-chunk-coordinate-normalization.md)
Chunk Coordinate Normalization adjusts a world-space position's chunk index and local offset so the local position falls within the chunk's physical bounds, preventing sampling errors from non-canonical inputs. It differs from [Chunk Coordinate Mapping and World Bounds](7013-chunk-coordinate-mapping-and-world-bounds.md) by actively correcting invalid states rather than merely converting between coordinate systems. Choose it when inputs may exceed chunk boundaries or require clamping [G].

### Chunk Distance Calculation
Chunk Distance Calculation determines the squared distance between the viewer position and the center of a chunk in world units, used to decide if a chunk should be loaded or unloaded [S4, unofficial]. It calculates the chunk center using `ChunkToWorldCenter(ChunkCoord, ChunkSize, VoxelSize)` and returns `FVector::DistSquared(ViewerPos, ChunkCenter)` [S4, unofficial]. Choose it for distance-based chunk culling or streaming [G].

### Face to Chunk Mapping
Face to Chunk Mapping builds a map from chunk positions to the list of mesh faces that overlap with each chunk, optimizing rendering by only processing relevant faces [S5, unofficial]. It calculates voxel size as `chunk_world_size / voxels_per_axis`, converts face bounding boxes to voxel indices via `(min * inv_voxel_size).floor().as_ivec3()`, and iterates over overlapping chunks to assign face indices [S5, unofficial]. Choose it when optimizing mesh rendering against chunked voxel grids [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per coordinate conversion [G].
*   **Memory Complexity:** $O(1)$ auxiliary space for the mapping calculation [G].
*   **Performance:** Extremely fast, suitable for per-voxel or per-vertex operations in real-time applications [G].
*   **Strengths:** Simple to implement, low overhead, essential for efficient spatial partitioning [G].
*   **Limitations:** Does not handle chunk loading/unloading logic itself; requires careful handling of negative coordinates to avoid bugs [S3, unofficial].

## Background
Chunk-based voxel storage is a common technique in voxel engines and 3D modeling software to manage large worlds efficiently [G]. The specific coordinate mapping method is a fundamental building block for any chunk-based system, allowing the renderer or physics engine to quickly locate data in memory based on world position [G]. Variants like [Chunk Loading and Unloading via Hashmap and Area of Interest](4766-chunk-loading-and-unloading-via-hashmap-and-area-of-interest.md) build upon this mapping to manage dynamic world loading [G].

## Sources
[S1] frozein/DoonEngine, https://github.com/frozein/DoonEngine, fetched 2026-10-26 (unofficial)
[S2] voxel/voxel-engine-stackgl, https://github.com/voxel/voxel-engine-stackgl, fetched 2026-10-27 (unofficial)
[S3] zAle711/Point-Cloud-Voxelization-Node, https://github.com/zAle711/Point-Cloud-Voxelization-Node, fetched 2026-10-27 (unofficial)
[S4] draquel/VoxelWorlds, https://github.com/draquel/VoxelWorlds, fetched 2026-10-27 (unofficial)
[S5] WildPixelGames/voxelis, https://github.com/WildPixelGames/voxelis, fetched 2026-10-26 (unofficial)
