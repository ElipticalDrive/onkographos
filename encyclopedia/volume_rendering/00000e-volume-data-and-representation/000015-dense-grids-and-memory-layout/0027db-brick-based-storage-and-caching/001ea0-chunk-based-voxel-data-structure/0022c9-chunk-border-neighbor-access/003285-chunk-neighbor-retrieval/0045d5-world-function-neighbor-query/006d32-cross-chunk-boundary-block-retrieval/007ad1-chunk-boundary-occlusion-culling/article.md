# Chunk Boundary Occlusion Culling

Also called: IsVoxelHiddenInWorld, Neighbor Chunk Visibility Check

## Overview
Chunk Boundary Occlusion Culling is a method to determine if a voxel face on the boundary of a chunk is hidden by the absence of a neighboring chunk, preventing rendering of faces adjacent to empty space [S1, unofficial]. It extends intra-chunk visibility checks by querying the global world state to ensure that faces at chunk borders are only rendered when an adjacent chunk exists and contains an active voxel [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** The global 3D position of the voxel face being tested ($P_{global}$) [S1, unofficial].
*   **Output:** A boolean value indicating if the voxel face is hidden (true) or visible (false) [S1, unofficial].

**Data Structures**
The implementation relies on two primary data structures defined in the source [S1, unofficial]:
1.  **World Class:** Contains a dictionary `chunks` where the key is a `Vector3Int` representing chunk coordinates and the value is a `Chunk` object [S1, unofficial].
2.  **Chunk Class:** Contains a 3D array `voxels[x, y, z]` where each element has a boolean property `isActive` [S1, unofficial].

**Algorithm Steps**
1.  **Retrieve Neighbor Chunk:** Call `GetChunkAt(globalPos)` to retrieve the neighbor chunk at that global position [S1, unofficial].
2.  **Check Chunk Existence:** If no chunk exists at `globalPos`, the face is adjacent to empty space and is considered hidden [S1, unofficial].
3.  **Transform to Local Coordinates:** If a neighbor chunk exists, convert the `globalPos` to the local position within the neighboring chunk using `InverseTransformPoint` [S1, unofficial].
4.  **Check Voxel Activity:** Call `IsVoxelActiveAt(localPos)` on the neighbor chunk to check if the voxel at that local position is active [S1, unofficial].
5.  **Determine Visibility:** If the neighbor voxel is active, the face is visible (not hidden) [S1, unofficial]. If the neighbor voxel is inactive or out of bounds, the face is hidden [S1, unofficial].

**Formulas**
The chunk index calculation for a given global position is defined as [S1, unofficial]:
$$
chunkIndex = \lfloor globalPos / chunkSize \rfloor \times chunkSize
$$
Where:
*   $globalPos$ is the global coordinate vector $(x, y, z)$ [S1, unofficial].
*   $chunkSize$ is the dimension of the chunk along one axis [S1, unofficial].
*   $\lfloor \cdot \rfloor$ denotes the floor function [S1, unofficial].

**Parameters**
*   **chunkSize:** The spatial extent of a single chunk [S1, unofficial]. Typical values are not specified in the sources [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Floating-Point to Integer Mapping:** Local positions passed to neighbor chunks are floating-point values, but voxel indices are integers [S1, unofficial]. Rounding is required to map the position to the correct voxel index [S1, unofficial].
*   **Out-of-Bounds Access:** Indices must be checked against `chunkSize` before accessing the voxel array to prevent runtime errors [S1, unofficial].

**Pseudocode**
The following Python-like pseudocode implements the core logic described in the sources [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def is_voxel_hidden_in_world(global_pos, world):
    """Determines if a voxel face at global_pos is hidden by the absence of a neighboring chunk or an inactive voxel."""
    neighbor_chunk = get_chunk_at(global_pos, world)
    if neighbor_chunk is None:
        return True
    local_pos = neighbor_chunk.inverse_transform_point(global_pos)
    is_active = is_voxel_active_at(local_pos, neighbor_chunk)
    return not is_active

def get_chunk_at(global_position, world):
    """Calculates the chunk coordinates and retrieves the chunk from the world dictionary."""
    chunk_size = world.chunk_size
    x_chunk = math.floor(global_position.x / chunk_size) * chunk_size
    y_chunk = math.floor(global_position.y / chunk_size) * chunk_size
    z_chunk = math.floor(global_position.z / chunk_size) * chunk_size
    chunk_coordinates = (x_chunk, y_chunk, z_chunk)
    return world.chunks.get(chunk_coordinates, None)

def is_voxel_active_at(local_pos, chunk):
    """Checks if the voxel at the given local position is active."""
    chunk_size = chunk.chunk_size
    x = round(local_pos.x)
    y = round(local_pos.y)
    z = round(local_pos.z)
    if 0 <= x < chunk_size and 0 <= y < chunk_size and 0 <= z < chunk_size:
        return chunk.voxels[x, y, z].is_active
    return False
```

## Subtopics

### Inter-Chunk Visibility Check
This variant extends face culling to adjacent chunks by converting local chunk coordinates to global world coordinates and querying the world's voxel data to prevent boundary artifacts [S1, unofficial]. It is used when rendering only visible faces per chunk causes artifacts at chunk borders where adjacent chunks hide voxels [S1, unofficial]. The method combines the intra-chunk check (`IsVoxelHiddenInChunk`) with the inter-chunk check (`IsVoxelHiddenInWorld`) using a logical AND: `return IsVoxelHiddenInChunk(x, y, z) && IsVoxelHiddenInWorld(globalPos)` [S1, unofficial]. `IsVoxelHiddenInChunk` handles the local chunk bounds and intra-chunk inactive voxel checks, returning `true` if the face is at the boundary or the voxel is inactive [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The core operation involves a dictionary lookup (`GetChunkAt`) and a constant-time array access (`IsVoxelActiveAt`) [S1, unofficial]. The dictionary lookup is $O(1)$ on average [S1, unofficial]. The coordinate transformation and rounding are $O(1)$ [S1, unofficial]. Thus, the visibility check per face is $O(1)$ [S1, unofficial].
*   **Memory Complexity:** The method itself does not allocate significant memory; it relies on the existing `World` and `Chunk` data structures [S1, unofficial].
*   **Performance:** The source notes that `GetChunkAt` is designed to be performant since it involves basic arithmetic calculations and a dictionary lookup, which is typically fast [S1, unofficial]. However, the performance can still depend on the size of the world and the number of chunks [S1, unofficial].
*   **Strengths:** Effectively culls faces adjacent to empty space, reducing the number of rendered triangles and improving rendering performance [S1, unofficial].
*   **Limitations:** Requires access to the global world state and neighbor chunks [S1, unofficial].
*   **When to use:** Use when generating meshes for chunk-based voxel worlds to optimize draw calls and reduce geometry count [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The method originates from the development of a high-performance voxel engine in Unity [S1, unofficial]. It was introduced to address the issue where flying inside a chunk shows that the bounds of chunks do not register the adjacent chunks and therefore render faces even though the next chunk is hiding the voxels [S1, unofficial]. The implementation is part of a broader effort to optimize voxel rendering by ensuring only visible faces are generated [S1, unofficial].

## Sources
[S1] Building a High-Performance Voxel Engine in Unity, https://medium.com/@adamy1558/building-a-high-performance-voxel-engine-in-unity-a-step-by-step-guide-part-2-mesh-generation-bcf1401a5b4b, fetched 2026-10-27 (unofficial)
