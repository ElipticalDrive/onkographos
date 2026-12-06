# Slice Filling with BFS Propagation

Also called: FillXY2, FillXZ2, FillYZ2

## Overview
Slice Filling with BFS Propagation extends simple slice filling by propagating filled voxels to adjacent neighbors within the same 2D slice plane using a Breadth-First Search (BFS) if the neighbor is also empty in both the main voxel grid and the current buffer [S1, unofficial]. It solves the problem of efficiently marking empty space in a voxel grid while respecting solid boundaries, ensuring connectivity is maintained across the slice [S1, unofficial]. It is distinguished from its sibling [Slice Filling (Simple)](1691-slice-filling-simple.md) by using BFS propagation to fill contiguous empty regions rather than scanning linearly from both ends [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D voxel grid (`voxels_`) containing solid/empty states, and a 2D slice buffer (`voxels_buffer_`) for the current slice being processed [S1, unofficial].
- Output: The `voxels_buffer_` updated with filled empty space [S1, unofficial].

**Data Structures:**
- `voxels_`: A 3D array or flattened vector representing the main voxel grid [S1, unofficial].
- `voxels_buffer_`: A 2D array or flattened vector representing the current slice [S1, unofficial].
- Each element holds a state (e.g., solid or empty) [S1, unofficial].
- `BfsSolid`: A function or queue-based mechanism that performs BFS propagation from a given voxel index [S1, unofficial].

**Numbered Steps:**
The method processes a specific 2D slice along one axis (X, Y, or Z) [S1, unofficial]. For each slice, it performs a forward scan and a backward scan [S1, unofficial].
1. **Initialize**: Determine the bounds of the slice ($l_x, u_x, l_y, u_y, l_z, u_z$) based on the axis being processed [G].
2. **Forward Scan**: Iterate through the slice in the primary direction, then the secondary direction (e.g., for FillYZ2, iterate $y$ from $l_y$ to $u_y$, then $z$ from $l_z$ to $u_z$) [S1, unofficial].
   - Compute the voxel index for the current position [G].
   - Load the state from `voxels_` [S1, unofficial].
   - If the voxel is solid, break the forward scan for this direction [S1, unofficial].
   - If the voxel is empty, check its 4 neighbors in the 2D plane (using DI_4 offsets) [S1, unofficial].
   - For each neighbor within bounds:
     - Compute the neighbor's index [G].
     - Load the combined state from `voxels_` and `voxels_buffer_` [S1, unofficial].
     - If the neighbor is not solid, call `BfsSolid` on the neighbor's index [S1, unofficial].
3. **Backward Scan**: Iterate through the slice in the reverse primary direction, then the reverse secondary direction (e.g., for FillYZ2, iterate $z$ from $u_z$ down to $l_z$, then $y$ from $u_y$ down to $l_y$) [S1, unofficial].
   - Compute the voxel index for the current position [G].
   - Load the state from `voxels_` [S1, unofficial].
   - If the voxel is solid, break the backward scan for this direction [S1, unofficial].
   - If the voxel is empty, check its 4 neighbors in the 2D plane [S1, unofficial].
   - For each neighbor within bounds:
     - Compute the neighbor's index [G].
     - Load the combined state from `voxels_` and `voxels_buffer_` [S1, unofficial].
     - If the neighbor is not solid, call `BfsSolid` on the neighbor's index [S1, unofficial].

**Formulas:**
- Voxel Index Calculation: Not given in the sources. Standard 3D array layout uses $x + y \cdot W + z \cdot W \cdot H$ for dimensions $W, H, D$ [G].
- Neighbor Offsets (DI_4): Not given in the sources. For a 2D plane, the 4 neighbors are $(x \pm 1, y)$ and $(x, y \pm 1)$ in local plane coordinates [G].

**Parameters:**
- `BfsSolid`: Function to perform BFS propagation from a voxel index [S1, unofficial]. Typical implementation uses a queue to propagate to adjacent empty voxels [G].

**Edge Cases and Pitfalls:**
- Boundary Checks: Ensure neighbor indices are within the slice bounds to avoid out-of-bounds access [G].
- Solid Voxels: If a solid voxel is encountered, the scan in that direction stops, preventing propagation through solid objects [S1, unofficial].
- Precision: Use integer arithmetic for indices to avoid floating-point errors [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
SOLID = 1
EMPTY = 0

def slice_filling_bfs(voxels, voxels_buffer, slice_axis, bounds):
    lx, ux = bounds['x']
    ly, uy = bounds['y']
    lz, uz = bounds['z']
    W, H, D = voxels.shape

    def idx(x, y, z):
        return x + y * W + z * W * H

    def in_slice_bounds(x, y, z):
        return lx <= x <= ux and ly <= y <= uy and lz <= z <= uz

    def bfs_solid(start_idx):
        queue = [start_idx]
        visited = {start_idx}
        while queue:
            ci = queue.pop(0)
            voxels_buffer[ci] = EMPTY
            z = ci // (W * H)
            rem = ci % (W * H)
            y = rem // W
            x = rem % W
            if slice_axis == 'x':
                offsets = [(0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0)]
            elif slice_axis == 'y':
                offsets = [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]
            else:
                offsets = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
            for dx, dy, dz in offsets:
                nx, ny, nz = x + dx, y + dy, z + dz
                if in_slice_bounds(nx, ny, nz):
                    ni = idx(nx, ny, nz)
                    if ni not in visited and voxels[ni] == EMPTY and voxels_buffer[ni] == EMPTY:
                        visited.add(ni)
                        queue.append(ni)

    if slice_axis == 'x': # FillYZ2
        for y in range(ly, uy + 1):
            for z in range(lz, uz + 1):
                i = idx(lx, y, z)
                if voxels[i] == SOLID: break
                for dy, dz in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                    ny, nz = y + dy, z + dz
                    if in_slice_bounds(lx, ny, nz):
                        ni = idx(lx, ny, nz)
                        if voxels[ni] == EMPTY and voxels_buffer[ni] == EMPTY:
                            bfs_solid(ni)
        for z in range(uz, lz - 1, -1):
            for y in range(uy, ly - 1, -1):
                i = idx(lx, y, z)
                if voxels[i] == SOLID: break
                for dy, dz in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                    ny, nz = y + dy, z + dz
                    if in_slice_bounds(lx, ny, nz):
                        ni = idx(lx, ny, nz)
                        if voxels[ni] == EMPTY and voxels_buffer[ni] == EMPTY:
                            bfs_solid(ni)
    elif slice_axis == 'y': # FillXZ2
        for z in range(lz, uz + 1):
            for x in range(lx, ux + 1):
                i = idx(x, ly, z)
                if voxels[i] == SOLID: break
                for dx, dz in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    nx, nz = x + dx, z + dz
                    if in_slice_bounds(nx, ly, nz):
                        ni = idx(nx, ly, nz)
                        if voxels[ni] == EMPTY and voxels_buffer[ni] == EMPTY:
                            bfs_solid(ni)
        for x in range(ux, lx - 1, -1):
            for z in range(uz, lz - 1, -1):
                i = idx(x, ly, z)
                if voxels[i] == SOLID: break
                for dx, dz in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    nx, nz = x + dx, z + dz
                    if in_slice_bounds(nx, ly, nz):
                        ni = idx(nx, ly, nz)
                        if voxels[ni] == EMPTY and voxels_buffer[ni] == EMPTY:
                            bfs_solid(ni)
    else: # FillXY2
        for x in range(lx, ux + 1):
            for y in range(ly, uy + 1):
                i = idx(x, y, lz)
                if voxels[i] == SOLID: break
                for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    nx, ny = x + dx, y + dy
                    if in_slice_bounds(nx, ny, lz):
                        ni = idx(nx, ny, lz)
                        if voxels[ni] == EMPTY and voxels_buffer[ni] == EMPTY:
                            bfs_solid(ni)
        for y in range(uy, ly - 1, -1):
            for x in range(ux, lx - 1, -1):
                i = idx(x, y, lz)
                if voxels[i] == SOLID: break
                for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    nx, ny = x + dx, y + dy
                    if in_slice_bounds(nx, ny, lz):
                        ni = idx(nx, ny, lz)
                        if voxels[ni] == EMPTY and voxels_buffer[ni] == EMPTY:
                            bfs_solid(ni)
    return voxels_buffer
```

## Subtopics

### [BFS Light Propagation](2164-bfs-light-propagation.md)
BFS Light Propagation is a voxel lighting algorithm that computes indirect illumination by propagating light intensity from source voxels to adjacent non-opaque neighbors using a Breadth-First Search (BFS) queue. It solves the problem of efficiently filling interior voxel volumes with accurate light levels while respecting opaque block boundaries, serving as the core lighting pass for chunk-based voxel renderers. It is distinguished from its sibling [Slice Filling with BFS Propagation](1909-slice-filling-with-bfs-propagation.md) by operating on the full 3D padded chunk volume rather than being restricted to 2D slice planes, allowing light to propagate vertically and horizontally across the entire chunk.

### [Flood Fill for Minkowski Sum Boundary Identification](14571-flood-fill-for-minkowski-sum-boundary-identification.md)
This method identifies the outer boundary of a Minkowski sum by propagating a "filled" state from the exterior into the interior volume, stopping when blocked by the object's boundary. It builds on [Slice Filling with BFS Propagation](1909-slice-filling-with-bfs-propagation.md) by using a global iterative flood fill rather than slice-local propagation to determine which voxels are outside the Minkowski sum. Unlike Lien's method, which handles internal holes and generates exact boundary representations, this approach is approximate but significantly faster.

## Operating characteristics
- Time Complexity: Not given in the sources.
- Memory Complexity: Not given in the sources.
- Measured Performance: Not given in the sources.
- Scaling: Not given in the sources.
- Strengths: Efficiently fills contiguous empty regions in a slice, respecting solid boundaries [G].
- Limitations: Restricted to 2D slice planes, which may limit propagation in 3D volumes [G].
- When to Use: When filling empty space in a voxel grid within a specific slice [G].
- When Not to Use: When 3D propagation is required [G].

## Background
- Origin: The method extends simple slice filling by incorporating BFS propagation [S1, unofficial].
- History: The method is part of the voxelizer project [S1, unofficial].
- Usage: Not given in the sources.

## Sources
[S1] topskychen/voxelizer, https://github.com/topskychen/voxelizer, fetched 2026-10-27 (unofficial)
