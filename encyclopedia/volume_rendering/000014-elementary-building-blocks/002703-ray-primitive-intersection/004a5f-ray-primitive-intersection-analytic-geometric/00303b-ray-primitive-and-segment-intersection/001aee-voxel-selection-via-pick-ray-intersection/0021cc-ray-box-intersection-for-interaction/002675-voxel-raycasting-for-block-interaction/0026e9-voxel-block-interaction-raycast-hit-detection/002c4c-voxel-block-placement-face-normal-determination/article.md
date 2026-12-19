# Voxel Block Placement (Face Normal Determination)
Also called: FindAdjacentEmpty, Voxel Placement & Adjacency, createAdjacent, createBlock, getBlock, setBlock

## Overview
This method determines the empty voxel position adjacent to a hit solid block based on which face of the block was struck by a raycast [S2, unofficial]. It extends [Voxel Block Interaction (Raycast Hit Detection)](3912-voxel-block-interaction-raycast-hit-detection.md) by translating the continuous hit location into a discrete neighbor coordinate for block creation or retrieval [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- `HitLocation`: 3D world position of the raycast intersection [S2, unofficial].
- `ChunkSizeX`, `ChunkSizeY`, `ChunkSizeZ`: Integer dimensions of a chunk in voxels, initialized from engine defaults [S2, unofficial].
- `FindSolidBlock(HitLocation)`: Helper returning the chunk index and local block coordinates of the intersected solid block [S2, unofficial].

**Outputs:**
- `OutChunkIndex`: 2D integer vector identifying the chunk containing the target voxel [S2, unofficial].
- `OutLocalBlock`: 3D integer vector identifying the voxel's position within that chunk [S2, unofficial].
- Boolean return value indicating whether a valid, empty adjacent voxel was found [S2, unofficial].

**Data Structures:**
- `FIntPoint` and `FIntVector` are used for integer coordinate storage [S2, unofficial].
- `FVector` is used for floating-point position calculations [S2, unofficial].

**Steps:**
1. **Identify Hit Block:** Call `FindSolidBlock(HitLocation)` to obtain the chunk index `(SolidChunkX, SolidChunkY)` and local block coordinates `(SolidBlockX, SolidBlockY, SolidBlockZ)` of the intersected solid block [S2, unofficial].
2. **Calculate Global Coordinates:** Compute the global coordinates of the hit block: `SolidGX = SolidChunkX * ChunkSizeX + SolidBlockX`, `SolidGY = SolidChunkY * ChunkSizeY + SolidBlockY`, `SolidGZ = SolidBlockZ` [S2, unofficial].
3. **Calculate Block Center:** Compute the center of the hit block in world space: `SolidCenter = ((SolidGX + 0.5f) * S, (SolidGY + 0.5f) * S, (SolidGZ + 0.5f) * S)`, where `S` is the voxel size (typically 1.0) [G][S2, unofficial].
4. **Compute Offset Vector:** Calculate the offset from the block center to the hit location: `Offset = HitLocation - SolidCenter` [S2, unofficial].
5. **Determine Hit Face Axis:** Compare the absolute values of the offset components `Offset.X`, `Offset.Y`, `Offset.Z`. The axis with the largest absolute value determines the hit face [S2, unofficial].
6. **Calculate Target Global Coordinates:** Initialize target coordinates `(PlaceGX, PlaceGY, PlaceGZ)` to `(SolidGX, SolidGY, SolidGZ)`. Increment or decrement the coordinate corresponding to the hit face axis by 1, based on the sign of the offset component: `PlaceGX += (Offset.X > 0) ? 1 : -1` (or Y/Z equivalents) [S2, unofficial].
7. **Validate Z-Boundary:** Check if `PlaceGZ` is within `[0, ChunkSizeZ)`. If not, return false [S2, unofficial].
8. **Convert to Chunk/Local Coordinates:** Pass `(PlaceGX, PlaceGY, PlaceGZ)` to `GlobalToLocal` to obtain the target chunk index and local block coordinates [S2, unofficial].
9. **Check Occupancy:** Query the voxel at the calculated coordinates. If the block type is not Air, return false [S1, unofficial][S2, unofficial].
10. **Return Result:** Assign the calculated chunk and local coordinates to the output references and return true [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def FindAdjacentEmpty(HitLocation, ChunkSizeX, ChunkSizeY, ChunkSizeZ, FindSolidBlock, GlobalToLocal, IsAir):
    # Step 1: Identify hit block
    chunk_idx, local_block = FindSolidBlock(HitLocation)
    solid_chunk_x, solid_chunk_y = chunk_idx
    solid_block_x, solid_block_y, solid_block_z = local_block

    # Step 2: Calculate global coordinates
    solid_gx = solid_chunk_x * ChunkSizeX + solid_block_x
    solid_gy = solid_chunk_y * ChunkSizeY + solid_block_y
    solid_gz = solid_block_z

    # Step 3: Calculate block center (S=1.0 for unit voxels)
    S = 1.0
    center_x = (solid_gx + 0.5) * S
    center_y = (solid_gy + 0.5) * S
    center_z = (solid_gz + 0.5) * S

    # Step 4: Compute offset vector
    offset_x = HitLocation.x - center_x
    offset_y = HitLocation.y - center_y
    offset_z = HitLocation.z - center_z

    # Step 5 & 6: Determine hit face axis and calculate target global coordinates
    place_gx, place_gy, place_gz = solid_gx, solid_gy, solid_gz
    abs_x, abs_y, abs_z = abs(offset_x), abs(offset_y), abs(offset_z)

    if abs_x >= abs_y and abs_x >= abs_z:
        place_gx += 1 if offset_x > 0 else -1
    elif abs_y >= abs_x and abs_y >= abs_z:
        place_gy += 1 if offset_y > 0 else -1
    else:
        place_gz += 1 if offset_z > 0 else -1

    # Step 7: Validate Z-boundary
    if place_gz < 0 or place_gz >= ChunkSizeZ:
        return False, None, None

    # Step 8: Convert to chunk/local coordinates
    target_chunk_x, target_chunk_y, target_local_x, target_local_y, target_local_z = GlobalToLocal(place_gx, place_gy, place_gz, ChunkSizeX, ChunkSizeY, ChunkSizeZ)

    # Step 9: Check occupancy
    if not IsAir(target_chunk_x, target_chunk_y, target_local_x, target_local_y, target_local_z):
        return False, None, None

    # Step 10: Return result
    return True, (target_chunk_x, target_chunk_y), (target_local_x, target_local_y, target_local_z)

def GlobalToLocal(place_gx, place_gy, place_gz, ChunkSizeX, ChunkSizeY, ChunkSizeZ):
    # Standard integer division and modulo for chunk/local conversion [G]
    target_chunk_x = place_gx // ChunkSizeX
    target_chunk_y = place_gy // ChunkSizeY
    target_local_x = place_gx % ChunkSizeX
    target_local_y = place_gy % ChunkSizeY
    target_local_z = place_gz % ChunkSizeZ
    return target_chunk_x, target_chunk_y, target_local_x, target_local_y, target_local_z
```

**Parameters:**
- `ChunkSizeX`, `ChunkSizeY`, `ChunkSizeZ`: Integer dimensions of a chunk in voxels, initialized from engine defaults (e.g., `FChunkData::DefaultSizeX`) [S2, unofficial].
- `HitLocation`: Floating-point 3D vector representing the raycast intersection point [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** The sign logic uses strict greater-than (`> 0`), so hits exactly on a face center (offset component = 0) default to the negative direction [S2, unofficial].
- **Boundaries:** The Z-boundary check restricts placement to the vertical range of the current chunk layer [S2, unofficial].
- **Occupancy:** The method only verifies the target voxel is Air; it does not check for player collision. Safe placement requires an additional occupancy check [S1, unofficial].

## Subtopics

### Voxel Block Placement (Block Placement)
Places a block of a specific type in an empty voxel adjacent to a hit solid block [S2, unofficial]. If the requested type is Air, the operation returns false [S2, unofficial]. It calls `FindAdjacentEmpty` to obtain the chunk index and local block coordinates; if the lookup fails, it returns false [S2, unofficial]. It retrieves chunk data from `ChunkCache`; if the chunk is missing, it returns false [S2, unofficial]. It sets the block at the local coordinates to the requested type using `Data->SetBlock(LocalBlock.X, LocalBlock.Y, LocalBlock.Z, Type)` [S2, unofficial]. It records the modification in a `ModifiedBlocks` map keyed by chunk index, adding the local block and type [S2, unofficial]. Finally, it queues the chunk for mesh rebuild via `QueueRebuild(ChunkIndex)` [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ assuming chunk data is cached [S2, unofficial].
- **Strengths:** Simple, deterministic, and fast direct mapping of raycast results to voxel grid coordinates [S2, unofficial].
- **Limitations:** Assumes unit voxel size for center calculation and does not handle complex non-voxel collision shapes [S2, unofficial].

## Background
This method originates from the HawkDev15/VoxelWorld repository, where it implements face-normal-based adjacency determination for voxel interaction [S2, unofficial]. It serves as a core component for block placement and mining systems in voxel-based games [S1, unofficial].

## Sources
[S1] voxel/voxel-engine-stackgl, https://github.com/voxel/voxel-engine-stackgl, fetched 2026-10-27 (unofficial)
[S2] HawkDev15/VoxelWorld, https://github.com/HawkDev15/VoxelWorld, fetched 2026-10-28 (unofficial)
