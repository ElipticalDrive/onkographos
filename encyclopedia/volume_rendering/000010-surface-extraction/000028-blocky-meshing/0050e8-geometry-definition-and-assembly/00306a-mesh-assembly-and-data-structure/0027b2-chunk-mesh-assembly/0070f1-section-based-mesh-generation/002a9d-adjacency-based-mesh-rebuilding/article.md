# Adjacency-Based Mesh Rebuilding

Also called: Chunk Boundary Mesh Regeneration, Incremental Section Mesh Update, Section Rebuild

## Overview
Adjacency-Based Mesh Rebuilding is an incremental mesh update strategy for chunk-based voxel rendering that regenerates geometry only for chunks sharing a face with a modified voxel [S1, unofficial][S2, unofficial]. It solves the problem of maintaining visual consistency when voxels are added or removed without triggering a global remesh of the entire chunk or volume [S1, unofficial]. Unlike static surface extraction methods, it identifies boundary conditions locally and triggers targeted rebuilds for affected neighbors [S2, unofficial]. It differs from the broader Chunk Mesh Building Pipeline by focusing solely on the geometric adjacency logic rather than the full state transition, lighting, or vegetation updates [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: The world position of the modified voxel $(wx, wy, wz)$, the chunk dimensions $(C_x, C_y, C_z)$, and the current chunk grid state.
- Output: Updated mesh data structures for the chunk containing the modified voxel and any adjacent chunks that share a boundary face with it.

**Data Structures:**
- `Chunk`: Contains mesh buffers and a flag indicating if the mesh is dirty.
- `Voxel`: The grid data structure storing block types.
- `chunk_size`: A vector $(C_x, C_y, C_z)$ defining the dimensions of a single chunk in voxels.

**Steps:**
1. **Calculate Local and Chunk Coordinates:**
   Compute the chunk coordinates $(cx, cy, cz)$ and the local voxel coordinates $(lx, ly, lz)$ within that chunk.
   $$
   cx = \lfloor wx / C_x \rfloor, \quad cy = \lfloor wy / C_y \rfloor, \quad cz = \lfloor wz / C_z \rfloor
   $$
   $$
   lx = wx - cx \cdot C_x, \quad ly = wy - cy \cdot C_y, \quad lz = wz - cz \cdot C_z
   $$
   [S1, unofficial][S2, unofficial]

2. **Rebuild Local Chunk:**
   Always rebuild the mesh of the chunk containing the modified voxel, as the internal topology may have changed [S1, unofficial].

3. **Check Boundary Conditions and Rebuild Neighbors:**
   If the modified voxel lies on a chunk boundary, the adjacent chunk sharing that face must also be rebuilt because the shared surface geometry has changed.
   - **X-Axis Boundaries:**
     - If $lx == 0$, the voxel is on the left face. Rebuild the adjacent chunk at $(cx - 1, cy, cz)$ [S1, unofficial].
     - If $lx == C_x - 1$, the voxel is on the right face. Rebuild the adjacent chunk at $(cx + 1, cy, cz)$ [S1, unofficial].
   - **Y-Axis Boundaries:**
     - If $ly == 0$, the voxel is on the bottom face. Rebuild the adjacent chunk at $(cx, cy - 1, cz)$ [S1, unofficial].
     - If $ly == C_y - 1$, the voxel is on the top face. Rebuild the adjacent chunk at $(cx, cy + 1, cz)$ [S1, unofficial].
   - **Z-Axis Boundaries:**
     - If $lz == 0$, the voxel is on the back face. Rebuild the adjacent chunk at $(cx, cy, cz - 1)$ [S1, unofficial].
     - If $lz == C_z - 1$, the voxel is on the front face. Rebuild the adjacent chunk at $(cx, cy, cz + 1)$ [S1, unofficial].
   [S1, unofficial][S2, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rebuild_adjacent_chunks(modified_world_pos, chunk_size):
    wx, wy, wz = modified_world_pos
    Cx, Cy, Cz = chunk_size
    
    # 1. Calculate chunk and local coordinates
    cx = floor(wx / Cx)
    cy = floor(wy / Cy)
    cz = floor(wz / Cz)
    
    lx = wx - cx * Cx
    ly = wy - cy * Cy
    lz = wz - cz * Cz
    
    # 2. Rebuild the chunk containing the modified voxel
    rebuild_chunk_mesh(cx, cy, cz)
    
    # 3. Check boundaries and rebuild neighbors
    # X-axis boundaries
    if lx == 0:
        rebuild_chunk_mesh(cx - 1, cy, cz)
    if lx == Cx - 1:
        rebuild_chunk_mesh(cx + 1, cy, cz)
        
    # Y-axis boundaries
    if ly == 0:
        rebuild_chunk_mesh(cx, cy - 1, cz)
    if ly == Cy - 1:
        rebuild_chunk_mesh(cx, cy + 1, cz)
        
    # Z-axis boundaries
    if lz == 0:
        rebuild_chunk_mesh(cx, cy, cz - 1)
    if lz == Cz - 1:
        rebuild_chunk_mesh(cx, cy, cz + 1)
```
[S1, unofficial][S2, unofficial]

**Parameters:**
- `chunk_size`: Typically $(16, 16, 256)$ or $(16, 16, 16)$ depending on the implementation's sectioning strategy [S1, unofficial].
- `rebuild`: A boolean flag indicating if the mesh regeneration should be triggered immediately [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Out-of-Bounds Chunks:** The algorithm assumes adjacent chunks exist. In practice, checks must be added to ensure $cx-1, cx+1, cy-1, cy+1, cz-1, cz+1$ are within the valid world bounds before attempting a rebuild [G].
- **Precision:** Integer division and floor operations must be consistent across platforms to ensure $lx, ly, lz$ are calculated correctly [G].
- **Degenerate Input:** If the chunk size is 1, every voxel is on a boundary, potentially triggering rebuilds of all 6 neighbors for every change, leading to performance degradation [G].

## Subtopics

### [Chunk Mesh Building Pipeline](10914-chunk-mesh-building-pipeline.md)
Orchestrates the full incremental reconstruction including lighting and vegetation, managing state transitions beyond just geometry.

### [Dynamic Boundary Projection Algorithm (DBPA) Voxel Removal and Mesh Update](20806-dynamic-boundary-projection-algorithm-dbpa-voxel-removal-and.md)
An incremental update method for smooth mesh visualization during voxel removal, building on adjacency logic but focusing on edge loop management.

## Operating characteristics
- **Time Complexity:** $O(1)$ per modified voxel, as it only affects the local chunk and up to 6 neighbors.
- **Memory Complexity:** $O(N)$ where $N$ is the number of chunks, as each chunk stores its mesh data.
- **Performance:** Significantly faster than global remeshing for sparse updates. Performance scales with the number of boundary voxels modified [S1, unofficial].
- **Strengths:** Efficient for dynamic worlds with frequent small changes.
- **Limitations:** Requires careful handling of chunk boundaries and neighbor synchronization. Not suitable for non-chunk-based voxel structures [S1, unofficial].

## Background
Originating from implementations of voxel-based games like Minecraft, this method was developed to handle the dynamic nature of voxel worlds where players constantly modify the terrain [S1, unofficial][S2, unofficial]. It is widely used in real-time voxel engines to maintain high frame rates by avoiding expensive global mesh regeneration [S1, unofficial].

## Sources
[S1] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
[S2] StormCreeper/Voxel_Game, https://github.com/StormCreeper/Voxel_Game, fetched 2026-10-27 (unofficial)
