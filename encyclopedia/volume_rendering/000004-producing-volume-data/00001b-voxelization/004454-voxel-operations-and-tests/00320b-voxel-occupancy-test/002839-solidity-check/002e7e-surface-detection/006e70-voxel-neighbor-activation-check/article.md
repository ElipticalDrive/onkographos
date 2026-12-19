# Voxel Neighbor Activation Check

Also called: GetActiveNeighbors

## Overview
Voxel Neighbor Activation Check determines which of the 6 adjacent voxels (neighbors) are active or solid for a given voxel at $(x, y, z)$, considering both internal chunk data and external heightmap boundaries [S1, unofficial]. It is distinguished from simple intra-grid neighbor checks by its explicit handling of inter-grid connectivity via heightmap queries when a neighbor crosses a chunk boundary [S1, unofficial].

## How it works
**Inputs:** `pos` (global chunk offset $(pos.x, pos.z)$), local voxel coordinates $(x, y, z)$, chunk dimensions `width`, `height`, `depth`, voxel data array `voxels`, heightmap query function `getHeightAt(cubic_size, cx, cz)`, and `cubic_size` [S1, unofficial].

**Outputs:** A `std::array<bool, 6>` where indices 0–5 correspond to neighbors in +X, -X, +Y, -Y, +Z, -Z directions respectively [S1, unofficial].

**Data Structures:** The `voxels` array is indexed as `voxels(x, y, z)` or flattened with a standard stride [S1, unofficial].

**Algorithm:** For each of the 6 directions, the method checks if the neighbor is within the current chunk's bounds [S1, unofficial]. If it is, it checks the `voxels` array for non-empty status [S1, unofficial]. If the neighbor is outside the chunk's bounds, it queries the external heightmap to determine if the neighbor's Y-coordinate is below the surface height (implying solid ground/voxel exists there) [S1, unofficial].

1. Check +X Neighbor (Index 0): If $x < \text{width} - 1$, check if `voxels(x+1, y, z)` is not Empty [S1, unofficial]. Else ($x = \text{width} - 1$), check if $y < \text{getHeightAt}(\text{cubic\_size}, \text{pos}.x + x + 1, \text{pos}.z + z)$ [S1, unofficial].
2. Check -X Neighbor (Index 1): If $x > 0$, check if `voxels(x-1, y, z)` is not Empty [S1, unofficial]. Else ($x = 0$), check if $y < \text{getHeightAt}(\text{cubic\_size}, \text{pos}.x + x - 1, \text{pos}.z + z)$ [S1, unofficial].
3. Check +Y Neighbor (Index 2): If $y < \text{height} - 1$, check if `voxels(x, y+1, z)` is not Empty [S1, unofficial]. Else ($y = \text{height} - 1$), check if $y + 1 < \text{getHeightAt}(\text{cubic\_size}, \text{pos}.x + x, \text{pos}.z + z)$ [S1, unofficial].
4. Check -Y Neighbor (Index 3): If $y > 0$, check if `voxels(x, y-1, z)` is not Empty [S1, unofficial]. Else ($y = 0$), check if $y - 1 < \text{getHeightAt}(\text{cubic\_size}, \text{pos}.x + x, \text{pos}.z + z)$ [S1, unofficial].
5. Check +Z Neighbor (Index 4): If $z < \text{depth} - 1$, check if `voxels(x, y, z+1)` is not Empty [S1, unofficial]. Else ($z = \text{depth} - 1$), check if $y < \text{getHeightAt}(\text{cubic\_size}, \text{pos}.x + x, \text{pos}.z + z + 1)$ [S1, unofficial].
6. Check -Z Neighbor (Index 5): If $z > 0$, check if `voxels(x, y, z-1)` is not Empty [S1, unofficial]. Else ($z = 0$), check if $y < \text{getHeightAt}(\text{cubic\_size}, \text{pos}.x + x, \text{pos}.z + z - 1)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
EMPTY_VALUE = 0  # [G] Standard placeholder for empty voxel data

def get_active_neighbors(pos_x, pos_y, pos_z, x, y, z, width, height, depth, voxels, get_height_at):
    """Returns a list of 6 booleans indicating if neighbors in +X, -X, +Y, -Y, +Z, -Z are active."""
    neighbors = [False] * 6
    
    # +X Neighbor (Index 0)
    if x < width - 1:
        neighbors[0] = voxels[x + 1, y, z] != EMPTY_VALUE
    else:
        neighbors[0] = y < get_height_at(1.0, pos_x + x + 1, pos_z + z)

    # -X Neighbor (Index 1)
    if x > 0:
        neighbors[1] = voxels[x - 1, y, z] != EMPTY_VALUE
    else:
        neighbors[1] = y < get_height_at(1.0, pos_x + x - 1, pos_z + z)

    # +Y Neighbor (Index 2)
    if y < height - 1:
        neighbors[2] = voxels[x, y + 1, z] != EMPTY_VALUE
    else:
        neighbors[2] = (y + 1) < get_height_at(1.0, pos_x + x, pos_z + z)

    # -Y Neighbor (Index 3)
    if y > 0:
        neighbors[3] = voxels[x, y - 1, z] != EMPTY_VALUE
    else:
        neighbors[3] = (y - 1) < get_height_at(1.0, pos_x + x, pos_z + z)

    # +Z Neighbor (Index 4)
    if z < depth - 1:
        neighbors[4] = voxels[x, y, z + 1] != EMPTY_VALUE
    else:
        neighbors[4] = y < get_height_at(1.0, pos_x + x, pos_z + z + 1)

    # -Z Neighbor (Index 5)
    if z > 0:
        neighbors[5] = voxels[x, y, z - 1] != EMPTY_VALUE
    else:
        neighbors[5] = y < get_height_at(1.0, pos_x + x, pos_z + z - 1)

    return neighbors
```

**Parameters:** `cubic_size` is passed to `getHeightAt` but its exact value or unit is not given in the sources [S1, unofficial]. `EMPTY_VALUE` represents the data value for an empty voxel [G].

**Edge Cases:** Boundary crossing requires consistent coordinate mapping between the chunk grid and the heightmap [S1, unofficial]. Floating-point comparisons at exact boundaries may suffer from precision errors [G].

## Subtopics

### [Surrounding Voxel Neighbor Traversal](21927-surrounding-voxel-neighbor-traversal.md)
Surrounding Voxel Neighbor Traversal is a method for iterating over the 6 immediate spatial neighbors (West, East, Bottom, Top, North, South) of a voxel at a given flat index within a `VoxelGrid`. It solves the boundary-crossing problem in chunked volumes by redirecting traversal to an adjacent `VoxelGrid` when a neighbor lies outside the current grid's dimensions. It is distinguished from simple intra-grid checks by its explicit inter-grid connectivity handling via a visitor pattern.

### Bidirectional Voxel Neighbor Linking
Bidirectional Voxel Neighbor Linking maintains explicit pointer references between opposite neighbors in a voxel graph [S2, unofficial]. When adding a voxel, it iterates through `Voxel.directions` with a step of 2 [S2, unofficial]. For each pair of opposite directions $i$ and $i+1$, it checks if `v.neighbors[i]` is null [S2, unofficial]. It calculates the neighbor position $r = v.\text{position} + \text{Voxel.directions}[i]$ and fetches the voxel $u$ at $r$ (trying the local chunk first, falling back to a global manager) [S2, unofficial]. If $u$ exists, it sets `v.neighbors[i] = u` and `u.neighbors[i+1] = v` [S2, unofficial]. When removing a voxel, it iterates $i$ from 0 to `v.neighbors.length` [S2, unofficial]. If `v.neighbors[i]` is not null, it nullifies the corresponding opposite reference in the neighbor using the index offset $i - \text{int}(\text{Voxel.directions}[i].\text{sum}())$ [S2, unofficial].

## Operating characteristics
Time complexity is $O(1)$ per voxel, as it performs a fixed number of checks (6) and array lookups or heightmap queries [S1, unofficial]. Memory complexity is $O(1)$ auxiliary space, returning a fixed-size array of 6 booleans [S1, unofficial]. Strengths include efficient handling of chunk boundaries without requiring global grid access for every neighbor check, leveraging heightmaps for external context [S1, unofficial]. Limitations include reliance on the correctness and availability of the `getHeightAt` function for boundary cases, and potential inaccuracies if the heightmap is not synchronized with the voxel data [S1, unofficial]. It is used when performing surface detection or occupancy tests in chunk-based voxel engines where external neighbors are defined by a heightmap rather than a full voxel grid [S1, unofficial].

## Background
The method originates from the Lensimax/VoxelEngine project, an unofficial voxel engine implementation [S1, unofficial]. It is used to determine voxel solidity in the context of surface detection, specifically handling the transition between internal chunk data and external heightmap-defined terrain [S1, unofficial].

## Sources
[S1] Lensimax/VoxelEngine: Voxel Engine is game ..., https://github.com/Lensimax/VoxelEngine, fetched 2026-10-27 (unofficial)
[S2] edgorman/Voxel-Engine, https://github.com/edgorman/Voxel-Engine, fetched 2026-10-27 (unofficial)
