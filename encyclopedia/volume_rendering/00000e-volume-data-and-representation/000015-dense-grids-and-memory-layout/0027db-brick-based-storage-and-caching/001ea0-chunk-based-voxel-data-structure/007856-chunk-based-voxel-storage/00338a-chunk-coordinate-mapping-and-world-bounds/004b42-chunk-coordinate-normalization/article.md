# Chunk Coordinate Normalization

Also called: Coordinate Validation, Spatial Bounds Checking, World Position Normalization, isSampleCoordInChunkBounds, isVoxelCoordInChunkBounds, isWorldPositionCanonical

## Overview
Chunk Coordinate Normalization adjusts a world-space position's chunk index and local offset so the local position falls within the chunk's physical bounds, preventing sampling errors from non-canonical inputs [S1, unofficial]. It differs from [Chunk Coordinate Mapping and World Bounds](7013-chunk-coordinate-mapping-and-world-bounds.md) by actively correcting invalid states rather than merely converting between coordinate systems [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `worldPosition` containing `chunkCoord` (integer vector) and `localPosition` (float vector) [S1, unofficial].
- Output: Normalized `worldPosition` where `localPosition` components are in `[0, CHUNK_SIZE_METERS)` and `chunkCoord` reflects the shift [S1, unofficial].

**Data Structures:**
- `WorldPosition`:
  - `chunkCoord`: `vec3<int32_t>` (implementation dependent, but must support `int32_t` range) [S1, unofficial].
  - `localPosition`: `vec3<float>` [S1, unofficial].

**Steps:**
1. For each axis (x, y, z) of `localPosition`: calculate `chunkOffset = floor(localPosition[axis] / CHUNK_SIZE_METERS)` [S1, unofficial].
2. Update the chunk coordinate: `chunkCoord[axis] += chunkOffset` [S1, unofficial].
3. Update the local position: `localPosition[axis] -= chunkOffset * CHUNK_SIZE_METERS` [S1, unofficial].
4. Assert that the normalized `localPosition` components are `>= 0.0f` and `< CHUNK_SIZE_METERS` [S1, unofficial].
5. Assert that the final `chunkCoord` fits within the `int32_t` range (`std::numeric_limits<int32_t>::min()` to `std::numeric_limits<int32_t>::max()`) [S1, unofficial].

**Formulas:**
- $chunkOffset = \lfloor localPosition / CHUNK\_SIZE\_METERS \rfloor$
- $localPosition_{new} = localPosition_{old} - chunkOffset \times CHUNK\_SIZE\_METERS$
- $chunkCoord_{new} = chunkCoord_{old} + chunkOffset$ [S1, unofficial].

**Parameters:**
- `CHUNK_SIZE_METERS`: Float, physical size per chunk axis [S1, unofficial].
- `CHUNK_SIZE`: Integer, voxel count per chunk axis [S1, unofficial].
- `CHUNK_SAMPLE_SIZE`: Integer, sample count per chunk axis [S1, unofficial].

**Edge Cases and Pitfalls:**
- Chunk coordinate overflow: `chunkCoord` must fit in `int32_t`, handled by assert against `std::numeric_limits<int32_t>::min()` and `max()` [S1, unofficial].
- Non-canonical input: If `localPosition` components are outside `[0, CHUNK_SIZE_METERS)`, normalization adjusts chunk coordinates, and the final assert ensures canonical state [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize_world_position(world_position, chunk_size_meters):
    chunk_coord = world_position['chunkCoord']
    local_pos = world_position['localPosition']
    
    for axis in ['x', 'y', 'z']:
        chunk_offset = int(math.floor(local_pos[axis] / chunk_size_meters))
        chunk_coord[axis] += chunk_offset
        local_pos[axis] -= chunk_offset * chunk_size_meters
        
    for axis in ['x', 'y', 'z']:
        assert local_pos[axis] >= 0.0 and local_pos[axis] < chunk_size_meters
        
    int32_min = -2147483648
    int32_max = 2147483647
    for axis in ['x', 'y', 'z']:
        assert int32_min <= chunk_coord[axis] <= int32_max
        
    return {'chunkCoord': chunk_coord, 'localPosition': local_pos}
```

## Subtopics

### World Position Construction
Constructs a canonical `WorldPosition` from a chunk coordinate and a local position [S1, unofficial]. It calls `normalizeWorldPositionAxis` for each axis sequentially and asserts the result passes `isWorldPositionCanonical` [S1, unofficial]. If the input `localPosition` is non-canonical (outside `[0, CHUNK_SIZE_METERS)`), normalization adjusts chunk coordinates, and the final assert ensures canonical state [S1, unofficial].

### Floating-Point Precision Offset for Chunk Coordinates
Prevents floating-point precision loss at large world coordinates by applying a dynamic offset to camera position and chunk/block coordinates, keeping local coordinates within a small range [S2, unofficial]. If the camera X or Z is outside `[-1000, 1000]`, an offset is computed as $\lfloor pos / 1000 \rfloor \times 1000$, and the local position is updated using $pos \mod 1000$ [S2, unofficial]. This offset is applied to raycast points and block coordinates [S2, unofficial]. Negative coordinates require careful handling: `static_cast<int32_t>(pos) / 1000 * 1000` truncates toward zero, and `std::fmod` handles the remainder [S2, unofficial].

## Operating characteristics
- Time complexity: O(1) per axis, constant relative to scene size [G].
- Memory complexity: O(1), no additional data structures [G].
- Strengths: Ensures robust sampling by guaranteeing positions are within valid chunk bounds [S1, unofficial].
- Limitations: Requires assert checks for validation [S1, unofficial].
- When to use: Before sampling density fields or accessing chunk data to ensure coordinate validity [S1, unofficial].

## Background
Originated in chunk-based voxel rendering systems to handle coordinate normalization and validation [S1, unofficial]. Used in density field sampling and large-world coordinate management [S1, S2, unofficial].

## Sources
[S1] aaron-eugene/PlaneVoxelLab, https://github.com/aaron-eugene/PlaneVoxelLab, fetched 2026-10-27 (unofficial)
[S2] zer0nim/ft_vox, https://github.com/zer0nim/ft_vox, fetched 2026-10-27 (unofficial)
