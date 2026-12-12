# Adjacency-Based Mesh Rebuilding

Also called: Chunk Boundary Mesh Regeneration, Incremental Section Mesh Update, Section Rebuild

## Overview
Adjacency-Based Mesh Rebuilding is an incremental mesh update strategy for chunk-based voxel rendering that regenerates geometry only for chunks sharing a face with a modified voxel [S1, unofficial][S2, unofficial]. It solves the problem of maintaining visual consistency when voxels are added or removed without triggering a global remesh of the entire chunk or volume [S1, unofficial]. Unlike static surface extraction methods, it identifies boundary conditions locally and triggers targeted rebuilds for affected neighbors [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: The world position of the modified voxel $(wx, wy, wz)$, the chunk dimensions $(C_x, C_y, C_z)$, and a boolean `rebuild` flag [S1, unofficial][S2, unofficial].
- Output: Updated mesh data structures for the chunk containing the modified voxel and any adjacent chunks that share a boundary face with it [S1, unofficial].

**Data Structures:**
- `Chunk`: Contains mesh buffers and a flag indicating if the mesh is dirty [S2, unofficial].
- `Voxel`: The grid data structure storing block types [S1, unofficial].
- `chunk_size`: A vector $(C_x, C_y, C_z)$ defining the dimensions of a single chunk in voxels [S2, unofficial].

**Steps:**
1. **Calculate Local and Chunk Coordinates:**
   Compute the chunk coordinates $(cx, cy, cz)$ and the local voxel coordinates $(lx, ly, lz)$ within that chunk [S1, unofficial][S2, unofficial].
   $$
   cx = \lfloor wx / C_x \rfloor, \quad cy = \lfloor wy / C_y \rfloor, \quad cz = \lfloor wz / C_z \rfloor
   $$
   $$
   lx = wx - cx \cdot C_x, \quad ly = wy - cy \cdot C_y, \quad lz = wz - cz \cdot C_z
   $$
2. **Rebuild Local Chunk:**
   Always rebuild the mesh of the chunk containing the modified voxel, as the internal topology may have changed [S1, unofficial].
3. **Check Boundary Conditions and Rebuild Neighbors:**
   If the modified voxel lies on a chunk boundary, the adjacent chunk sharing that face must also be rebuilt because the shared surface geometry has changed [S1, unofficial][S2, unofficial].
   - **X-Axis Boundaries:**
     - If $lx == 0$, the voxel is on the left face. Rebuild the adjacent chunk at $(wx - 1, wy, wz)$ [S1, unofficial][S2, unofficial].
     - If $lx == C_x - 1$, the voxel is on the right face. Rebuild the adjacent chunk at $(wx + 1, wy, wz)$ [S1, unofficial][S2, unofficial].
   - **Y-Axis Boundaries:**
     - If $ly == 0$, the voxel is on the bottom face. Rebuild the adjacent chunk at $(wx, wy - 1, wz)$ [S1, unofficial][S2, unofficial].
     - If $ly == C_y - 1$, the voxel is on the top face. Rebuild the adjacent chunk at $(wx, wy + 1, wz)$ [S1, unofficial][S2, unofficial].
   - **Z-Axis Boundaries:**
     - If $lz == 0$, the voxel is on the back face. Rebuild the adjacent chunk at $(wx, wy, wz - 1)$ [S1, unofficial][S2, unofficial].
     - If $lz == C_z - 1$, the voxel is on the front face. Rebuild the adjacent chunk at $(wx, wy, wz + 1)$ [S1, unofficial][S2, unofficial].
   (Note: One implementation maps the Z-axis boundary check to a secondary coordinate variable, e.g., `chunk_coords.y` [S2, unofficial].)

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def rebuild_adjacent_chunks(modified_world_pos, chunk_size, rebuild):
    wx, wy, wz = modified_world_pos
    Cx, Cy, Cz = chunk_size
    
    # 1. Calculate chunk and local coordinates
    cx = math.floor(wx / Cx)
    cy = math.floor(wy / Cy)
    cz = math.floor(wz / Cz)
    
    lx = wx - cx * Cx
    ly = wy - cy * Cy
    lz = wz - cz * Cz
    
    # 2. Rebuild the chunk containing the modified voxel
    rebuild_chunk_mesh((cx, cy, cz))
    
    # 3. Check boundaries and rebuild neighbors
    if not rebuild:
        return
        
    # X-axis boundaries
    if lx == 0:
        rebuild_chunk_mesh((wx - 1, wy, wz))
    if lx == Cx - 1:
        rebuild_chunk_mesh((wx + 1, wy, wz))
        
    # Y-axis boundaries
    if ly == 0:
        rebuild_chunk_mesh((wx, wy - 1, wz))
    if ly == Cy - 1:
        rebuild_chunk_mesh((wx, wy + 1, wz))
        
    # Z-axis boundaries
    if lz == 0:
        rebuild_chunk_mesh((wx, wy, wz - 1))
    if lz == Cz - 1:
        rebuild_chunk_mesh((wx, wy, wz + 1))

def rebuild_chunk_mesh(chunk_pos):
    # The sources do not give the mesh generation algorithm [G]
    pass
```

**Parameters:**
- `rebuild`: A boolean flag indicating if the mesh regeneration should be triggered immediately [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Out-of-Bounds Chunks:** The algorithm assumes adjacent chunks exist. In practice, checks must be added to ensure chunk coordinates are within the valid world bounds before attempting a rebuild [G].
- **Precision:** Integer division and floor operations must be consistent across platforms to ensure $lx, ly, lz$ are calculated correctly [G].
- **Degenerate Input:** If the chunk size is 1, every voxel is on a boundary, potentially triggering rebuilds of all 6 neighbors for every change, leading to performance degradation [G].

## Subtopics

### [Chunk Mesh Building Pipeline](10914-chunk-mesh-building-pipeline.md)
Orchestrates the full incremental reconstruction including lighting and vegetation updates. It sets itself apart from simple adjacency rebuilding by managing full chunk state transitions and explicit neighbor dependency checks. Choose it when the rebuild cycle requires integrated lighting and vegetation synchronization.

### [Dynamic Boundary Projection Algorithm (DBPA) Voxel Removal and Mesh Update](20806-dynamic-boundary-projection-algorithm-dbpa-voxel-removal-and.md)
An incremental update method for smooth mesh visualization during voxel removal. It sets itself apart from static surface extraction methods by preserving the BPA front invariant property through iterative edge loop management and a glue operation. Choose it when maintaining a non-blocky, smooth visualization is required during volume carving.

## Operating characteristics
Not given in the sources.

## Background
Originating from implementations of voxel-based games like Minecraft, this method was developed to handle the dynamic nature of voxel worlds where players constantly modify the terrain [S1, unofficial][S2, unofficial].

## Sources
[S1] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
[S2] StormCreeper/Voxel_Game, https://github.com/StormCreeper/Voxel_Game, fetched 2026-10-27 (unofficial)
