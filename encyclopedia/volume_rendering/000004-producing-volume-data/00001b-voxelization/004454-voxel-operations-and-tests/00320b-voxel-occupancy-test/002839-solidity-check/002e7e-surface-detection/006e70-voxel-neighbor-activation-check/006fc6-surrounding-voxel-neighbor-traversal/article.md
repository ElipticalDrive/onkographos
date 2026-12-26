# Surrounding Voxel Neighbor Traversal

Also called: Multi-Grid Neighbor Check, SurroundingVoxelVisitor

## Overview
Surrounding Voxel Neighbor Traversal is a method for iterating over the 6 immediate spatial neighbors (West, East, Bottom, Top, North, South) of a voxel at a given flat index within a `VoxelGrid` [S1, unofficial]. It solves the boundary-crossing problem in chunked volumes by redirecting traversal to an adjacent `VoxelGrid` when a neighbor lies outside the current grid's dimensions [S1, unofficial]. It builds on [Voxel Neighbor Activation Check](21589-voxel-neighbor-activation-check.md) and is distinguished from simple intra-grid checks by its explicit inter-grid connectivity handling via a visitor pattern [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Input**:
    *   `flatIndex`: Integer index of the current voxel in the current `VoxelGrid` [S1, unofficial].
    *   `voxels`: The `VoxelGrid` instance containing the current voxel [S1, unofficial].
    *   `checker`: An object implementing the `ISurroundingVoxelVisitor` interface [S1, unofficial].
    *   `NeighborGrids`: A mapping associating directions (West, East, Bottom, Top, North, South) with optional adjacent `VoxelGrid` instances [S1, unofficial].
*   **Output**:
    *   Side effects via `checker.Check()` and `checker.CheckBelow()` calls for each valid neighbor [S1, unofficial].

### Data Structures
*   **VoxelGrid**:
    *   `GridSize`: Integer representing the cubic dimension size $N \times N \times N$ [S1, unofficial].
    *   `AsCoordinate(int flatIndex)`: Converts a flat index to a 3D coordinate $(x, y, z)$ [S1, unofficial].
    *   `AsFlatIndex(int x, int y, int z)`: Converts a 3D coordinate to a flat index [S1, unofficial].
*   **ISurroundingVoxelVisitor**:
    *   `Check(int flatIndex, VoxelGrid grid)`: Invoked for neighbors in the positive X, positive Y, positive Z, negative X, and negative Z directions [S1, unofficial].
    *   `CheckBelow(int flatIndex, VoxelGrid grid)`: Invoked specifically for the neighbor in the negative Y direction (Bottom) [S1, unofficial].

### Strides and Coordinates
Let $N$ be `voxels.GridSize`. The strides for moving to adjacent voxels in the flat array are:
$$ xInc = 1 $$
$$ yInc = N $$
$$ zInc = N^2 $$
The current voxel's coordinates $(x, y, z)$ are derived from `flatIndex` using `voxels.AsCoordinate(flatIndex)` [S1, unofficial].

### Algorithm Steps
1.  **Initialize Strides**: Calculate $xInc=1$, $yInc=N$, $zInc=N^2$ [S1, unofficial].
2.  **Convert Index**: Get $(x, y, z) = \text{voxels.AsCoordinate}(\text{flatIndex})$ [S1, unofficial].
3.  **Check West Neighbor (X-1)**: If $x > 0$, call `checker.Check(flatIndex - xInc, voxels)`. Else, if `NeighborGrids[WEST]` exists, call `checker.Check(otherGrid.AsFlatIndex(N-1, y, z), otherGrid)` [S1, unofficial].
4.  **Check East Neighbor (X+1)**: If $x < N - 1$, call `checker.Check(flatIndex + xInc, voxels)`. Else, if `NeighborGrids[EAST]` exists, call `checker.Check(otherGrid.AsFlatIndex(0, y, z), otherGrid)` [S1, unofficial].
5.  **Check Bottom Neighbor (Y-1)**: If $y > 0$, call `checker.CheckBelow(flatIndex - yInc, voxels)`. Else, if `NeighborGrids[BOTTOM]` exists, call `checker.CheckBelow(otherGrid.AsFlatIndex(x, N-1, z), otherGrid)` [S1, unofficial].
6.  **Check Top Neighbor (Y+1)**: If $y < N - 1$, call `checker.Check(flatIndex + yInc, voxels)`. Else, if `NeighborGrids[TOP]` exists, call `checker.Check(otherGrid.AsFlatIndex(x, 0, z), otherGrid)` [S1, unofficial].
7.  **Check North Neighbor (Z-1)**: If $z > 0$, call `checker.Check(flatIndex - zInc, voxels)`. Else, if `NeighborGrids[NORTH]` exists, call `checker.Check(otherGrid.AsFlatIndex(x, y, N-1), otherGrid)` [S1, unofficial].
8.  **Check South Neighbor (Z+1)**: If $z < N - 1$, call `checker.Check(flatIndex + zInc, voxels)`. Else, if `NeighborGrids[SOUTH]` exists, call `checker.Check(otherGrid.AsFlatIndex(x, y, 0), otherGrid)` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Direction:
    WEST, EAST, BOTTOM, TOP, NORTH, SOUTH = range(6)

def SurroundingVoxelNeighborTraversal(flatIndex, voxels, checker, NeighborGrids):
    """
    Iterates over the 6 neighbors of a voxel.
    :param flatIndex: int, flat index of the current voxel
    :param voxels: VoxelGrid, the current grid
    :param checker: ISurroundingVoxelVisitor, the visitor object
    :param NeighborGrids: dict, mapping Direction to optional VoxelGrid
    """
    N = voxels.GridSize
    
    # Calculate strides
    xInc = 1
    yInc = N
    zInc = N * N
    
    # Convert flat index to coordinates
    x, y, z = voxels.AsCoordinate(flatIndex)
    
    # 1. West Neighbor (X-1)
    if x > 0:
        checker.Check(flatIndex - xInc, voxels)
    elif NeighborGrids.get(Direction.WEST) is not None:
        otherGrid = NeighborGrids[Direction.WEST]
        neighborFlatIndex = otherGrid.AsFlatIndex(N - 1, y, z)
        checker.Check(neighborFlatIndex, otherGrid)
        
    # 2. East Neighbor (X+1)
    if x < N - 1:
        checker.Check(flatIndex + xInc, voxels)
    elif NeighborGrids.get(Direction.EAST) is not None:
        otherGrid = NeighborGrids[Direction.EAST]
        neighborFlatIndex = otherGrid.AsFlatIndex(0, y, z)
        checker.Check(neighborFlatIndex, otherGrid)
        
    # 3. Bottom Neighbor (Y-1)
    if y > 0:
        checker.CheckBelow(flatIndex - yInc, voxels)
    elif NeighborGrids.get(Direction.BOTTOM) is not None:
        otherGrid = NeighborGrids[Direction.BOTTOM]
        neighborFlatIndex = otherGrid.AsFlatIndex(x, N - 1, z)
        checker.CheckBelow(neighborFlatIndex, otherGrid)
        
    # 4. Top Neighbor (Y+1)
    if y < N - 1:
        checker.Check(flatIndex + yInc, voxels)
    elif NeighborGrids.get(Direction.TOP) is not None:
        otherGrid = NeighborGrids[Direction.TOP]
        neighborFlatIndex = otherGrid.AsFlatIndex(x, 0, z)
        checker.Check(neighborFlatIndex, otherGrid)
        
    # 5. North Neighbor (Z-1)
    if z > 0:
        checker.Check(flatIndex - zInc, voxels)
    elif NeighborGrids.get(Direction.NORTH) is not None:
        otherGrid = NeighborGrids[Direction.NORTH]
        neighborFlatIndex = otherGrid.AsFlatIndex(x, y, N - 1)
        checker.Check(neighborFlatIndex, otherGrid)
        
    # 6. South Neighbor (Z+1)
    if z < N - 1:
        checker.Check(flatIndex + zInc, voxels)
    elif NeighborGrids.get(Direction.SOUTH) is not None:
        otherGrid = NeighborGrids[Direction.SOUTH]
        neighborFlatIndex = otherGrid.AsFlatIndex(x, y, 0)
        checker.Check(neighborFlatIndex, otherGrid)
```

### Parameters and Edge Cases
*   **Grid Size ($N$)**: The method assumes a cubic grid where all dimensions are equal to `GridSize` [S1, unofficial].
*   **Missing Neighbor Grids**: If a neighbor is out of bounds and no `NeighborGrid` exists for that direction, the neighbor is simply skipped [S1, unofficial].
*   **Flat Index Conversion**: The correctness of the method relies on `AsCoordinate` and `AsFlatIndex` being consistent with the stride calculations ($xInc=1, yInc=N, zInc=N^2$) [S1, unofficial].
*   **Precision**: Flat index arithmetic assumes $N^2$ fits within the integer type used for indices [G].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per voxel, as it performs a fixed number of checks (6) and coordinate conversions [G].
*   **Memory Complexity**: $O(1)$ auxiliary space, excluding the storage of the `NeighborGrids` map [G].
*   **Measured Performance**: Not given in the sources.
*   **Strengths**: Handles chunked volume boundaries without requiring global coordinate mapping or complex conditional logic within the visitor itself [S1, unofficial].
*   **Limitations**: Does not handle diagonal neighbors or higher-order neighborhoods [G]. Requires efficient flat index conversion in the underlying grid structure [G].

## Background
The method is documented in the `Wrecker` repository as a generic visitor pattern implementation for voxel grid neighbor checks [S1, unofficial]. It is designed for multi-grid environments where continuous surface detection and occupancy testing must cross chunk boundaries seamlessly [S1, unofficial].

## Sources
[S1] generatives/Wrecker, https://github.com/generatives/Wrecker, fetched 2026-10-27 (unofficial)
