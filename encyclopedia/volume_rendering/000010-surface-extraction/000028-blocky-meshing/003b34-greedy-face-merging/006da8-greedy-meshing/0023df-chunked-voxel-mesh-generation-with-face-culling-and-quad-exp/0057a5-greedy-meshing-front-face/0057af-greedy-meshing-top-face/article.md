# Greedy Meshing (Top Face)

Also called: Greedy Meshing for Top/Bottom Faces, TopBottomGreedyMeshing, TopGreedyMesh

## Overview
Greedy Meshing (Top Face) is a surface extraction algorithm that merges adjacent coplanar faces on the top ($Y+$) and bottom ($Y-$) of voxel chunks into larger quads to reduce draw calls [S1, unofficial]. It operates on 2D slices of the chunk [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: A voxel chunk of size $SIZE \times SIZE \times SIZE$ ($SIZE=16$), a block type identifier map, and a visibility mask for the top and bottom faces [S1, unofficial].
- **Output**: A list of quads representing the merged top and bottom surfaces [S1, unofficial].

**Data Structures**
- `mask[x, z]`: Integer array of size $SIZE \times SIZE$. Stores the block type identifier at $(x, z)$ for the current layer, or $0$ if the face is occluded [S1, unofficial].
- `used[x, z]`: Boolean array of size $SIZE \times SIZE$. Tracks which cells have already been merged into a quad to prevent double-counting [S1, unofficial].
- `xExtend[x, z]`: Integer array of size $SIZE \times SIZE$. Stores the horizontal extent of the contiguous block of identical faces ending at $x$ [S1, unofficial].

**Parameters**
- `SIZE`: The width and depth of the chunk slice. Constant value $16$ [S1, unofficial].

**Algorithm Steps**
1. **Precompute Horizontal Extents**: For each Y layer (top and bottom), compute `xExtend` arrays [S1, unofficial]. Iterate $x$ from $SIZE-1$ down to $0$:
   - If `mask[x, z] == 0`, set `xExtend[x, z] = 0` [S1, unofficial].
   - Otherwise, if $x == SIZE-1$, set `xExtend[x, z] = 1` [S1, unofficial].
   - If `mask[x+1, z] == mask[x, z]`, set `xExtend[x, z] = xExtend[x+1, z] + 1` [S1, unofficial].
   - Else, set `xExtend[x, z] = 1` [S1, unofficial].
2. **Process Layers**: Call `ProcessTopBottomLayer` for the top mask and bottom mask separately, passing the precomputed `xExtend` arrays [S1, unofficial].
3. **Greedy Expansion**: Iterate $z$ from $0$ to $SIZE-1$ and $x$ from $0$ to $SIZE-1$ [S1, unofficial].
   - Skip if `mask[x, z] == 0` or `used[x, z]` is true [S1, unofficial].
   - Determine width $w$ as the number of contiguous identical, unused cells in the X direction starting at $x$ [G].
   - Initialize depth $d = 1$ and `canExpand = true` [G].
   - While $z + d < SIZE$ and `canExpand`:
     - Check all $dx$ from $0$ to $w-1$ [S1, unofficial].
     - If `mask[x+dx, z+d] != id` OR `xExtend[x+dx, z+d] < (w - dx)` OR `used[x+dx, z+d]`, set `canExpand = false` and break [S1, unofficial].
     - If `canExpand` remains true, increment $d$ [S1, unofficial].
   - Mark all cells in the rectangle $[x, x+w) \times [z, z+d)$ as `used = true` [S1, unofficial].
   - Call `CreateTopBottomFace` with coordinates $(x, y, z)$, dimensions $(w, d)$, block type `id`, and `isTop` flag [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def greedy_mesh_top_bottom(chunk, size=16):
    quads = []
    for y in [0, size - 1]:
        is_top = (y == size - 1)
        # Not given in sources; standard face culling check [G]
        mask = [[0] * size for _ in range(size)]
        for z in range(size):
            for x in range(size):
                has_block = chunk[y][x][z] != 0
                neighbor_y = y + 1 if is_top else y - 1
                neighbor_empty = (neighbor_y < 0 or neighbor_y >= size or
                                  chunk[neighbor_y][x][z] == 0)
                if has_block and neighbor_empty:
                    mask[x][z] = chunk[y][x][z]
                    
        x_extend = [[0] * size for _ in range(size)]
        for z in range(size):
            for x in range(size - 1, -1, -1):
                if mask[x][z] == 0:
                    x_extend[x][z] = 0
                elif x == size - 1:
                    x_extend[x][z] = 1
                elif mask[x + 1][z] == mask[x][z]:
                    x_extend[x][z] = x_extend[x + 1][z] + 1
                else:
                    x_extend[x][z] = 1
                    
        used = [[False] * size for _ in range(size)]
        for z in range(size):
            for x in range(size):
                if mask[x][z] == 0 or used[x][z]:
                    continue
                w = 1
                while x + w < size and mask[x + w][z] == mask[x][z] and not used[x + w][z]:
                    w += 1
                d = 1
                can_expand = True
                while z + d < size and can_expand:
                    for dx in range(w):
                        if (mask[x + dx][z + d] != mask[x][z] or
                            x_extend[x + dx][z + d] < (w - dx) or
                            used[x + dx][z + d]):
                            can_expand = False
                            break
                    if can_expand:
                        d += 1
                for dz in range(d):
                    for dx in range(w):
                        used[x + dx][z + dz] = True
                quads.append(create_top_bottom_face(x, y, z, w, d, mask[x][z], is_top))
    return quads

def create_top_bottom_face(x, y, z, w, d, block_id, is_top):
    return {"position": (x, y, z), "dimensions": (w, d), "block_id": block_id, "normal": (0, 1 if is_top else -1, 0)}
```

**Edge Cases and Pitfalls**
- **Boundaries**: The loop bounds for $x$ and $z$ must strictly respect $SIZE$ to avoid out-of-bounds access [S1, unofficial].
- **Degenerate Input**: If `mask[x, z] == 0`, the cell is skipped entirely, ensuring no quads are generated for occluded faces [S1, unofficial].

## Subtopics

### Greedy Meshing (Side Face)
Handles $X+$ faces. Choose when optimizing for side views.

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: Not given in the sources.
- **Limitations**: Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] gera310/Godot4.6-voxel-with-Csharp-and-GDScript, https://github.com/gera310/Godot4.6-voxel-with-Csharp-and-GDScript, fetched 2026-10-26 (unofficial)
