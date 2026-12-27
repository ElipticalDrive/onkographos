# Chunk Meshing with Greedy Merge

Also called: 2D Plane Extraction, Greedy Mesher, Greedy Meshing (2D Plane Extraction), meshChunk

## Overview
Chunk Meshing with Greedy Merge is a surface extraction algorithm that reduces vertex count and draw calls in voxel rendering by merging adjacent coplanar faces of the same block type into maximal rectangles [S1, unofficial][S3, unofficial][S4, unofficial]. It builds on [Greedy face merging](8935-greedy-face-merging.md) by processing the chunk's block array to generate optimized geometry for all six faces while handling visibility culling against neighbors [S1, unofficial][S2, unofficial]. Unlike [Voxel Mesh Generation (Run-based Greedy Meshing)](3127-voxel-mesh-generation-run-based-greedy-meshing.md) which merges along scanlines, or [Binary Greedy Meshing with Packed Quads](3312-binary-greedy-meshing-with-packed-quads.md) which uses bit-packed occupancy masks, this method explicitly separates top/bottom face generation from side face generation and expands rectangles greedily on 2D slices [S1, unofficial][S3, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- A 1D array of block IDs representing the chunk, indexed as `x + (chunkWidth * y)` for the current face projection [S4, unofficial].
- Chunk dimensions: `chunkWidth` and `chunkHeight` (and `chunkLength` for 3D context, though the greedy merge operates on 2D planes) [S4, unofficial].
- Block size (world units per voxel), typically `0.25` [S4, unofficial].
- Color lookup table indexed by block ID [S4, unofficial].
- Adjacent chunk block arrays for neighbor culling [S1, unofficial].

**Outputs:**
- A list of vertices, each containing a 3D position and a color [S3, unofficial][S4, unofficial].
- A 1D array of integer indices forming triangles from the vertices [S3, unofficial].

### Data Structures
- **Vertex**: A struct containing a `Vector3` position and a `Color32` color [S3, unofficial][S4, unofficial].
- **Block Array**: 1D array of bytes (`byte[]` or `Uint8Array`), size `chunkWidth * chunkHeight` [S4, unofficial].
- **Finished Grid**: 2D boolean array (`bool[,]` or `List[List[bool]]`) of size `CHUNK_SIZE x CHUNK_SIZE` tracking processed cells [S3, unofficial].
- **Triangle List**: 1D array of integers representing vertex indices [S3, unofficial].

### Algorithm Steps
The algorithm processes each face of the chunk. For a given face, the 3D chunk is projected into a 2D grid. The following steps describe the greedy merge logic for one such 2D plane [S3, unofficial]:

1. **Initialization**:
   - Initialize the `finished` grid: iterate `x` and `y` from `0` to `CHUNK_SIZE`; set `finished[x][y]` to `true` if `sheet.blocks[x][y]` is empty/air, otherwise `false` [S3, unofficial].
   - Initialize empty lists for vertices and triangles [S4, unofficial].
   - Set `index = 0` for tracking vertex positions in the triangle list [S4, unofficial].

2. **Iteration**:
   - Iterate through the 2D block array using nested loops: `x` from `0` to `chunkWidth - 1`, and `y` from `0` to `chunkHeight - 1` [S3, unofficial].

3. **Block Check**:
   - Retrieve the block ID at the current position: `blockID = blocks[x + (chunkWidth * y)]` [S4, unofficial].
   - If `blockID == 0` (empty/air) or `finished[y][x]` is `true`, skip to the next iteration [S3, unofficial][S4, unofficial].

4. **Horizontal Expansion (Width)**:
   - Initialize `width = 1` [S3, unofficial].
   - Iterate `w` from `x + 1` to `CHUNK_SIZE` [S3, unofficial].
   - If `sheet.blocks[w][y]` equals `blockID` and `!finished[w][y]`, increment `width` [S3, unofficial].
   - Break otherwise [S3, unofficial].

5. **Vertical Expansion (Height)**:
   - Initialize `height = 1` [S3, unofficial].
   - Iterate `h` from `y + 1` to `CHUNK_SIZE` [S3, unofficial].
   - Check if all cells in the row segment from `x` to `x + width - 1` at height `h` are equal to `blockID` and not finished [S3, unofficial].
   - If all match, increment `height` [S3, unofficial].
   - Break otherwise [S3, unofficial].

6. **Mark Processed**:
   - Mark the merged region as processed by setting `finished[x + i][y + j]` to `true` for all `i` in `[0, width)` and `j` in `[0, height)` [S3, unofficial].

7. **Quad Generation**:
   - Calculate center coordinates: `xCenter = (x + width / 2.0) * size`, `yCenter = (y + height / 2.0) * size`, `zPos = (z * size)` where `z` is the depth coordinate of the face [S4, unofficial].
   - Calculate half-dimensions: `halfWidth = (width * size) / 2.0`, `halfHeight = (height * size) / 2.0` [S4, unofficial].
   - Get color from `colors[blockID - 1]` (assuming 1-based indexing for colors) [S4, unofficial].

8. **Vertex Addition**:
   - Add four vertices to the `vertices` list with positions forming the quad corners relative to the center and half-dimensions, and the calculated color [S4, unofficial].
   - The four corners are:
     - `(xCenter - halfWidth, yCenter - halfHeight, zPos)`
     - `(xCenter + halfWidth, yCenter - halfHeight, zPos)`
     - `(xCenter + halfWidth, yCenter + halfHeight, zPos)`
     - `(xCenter - halfWidth, yCenter + halfHeight, zPos)` [S4, unofficial].
   - Indices for these vertices are `index` to `index + 3` [S4, unofficial].

9. **Triangle Addition**:
   - Add two triangles to the `triangles` list using the four vertex indices to form a quad:
     - Triangle 1: `(index + 0, index + 1, index + 2)`
     - Triangle 2: `(index + 2, index + 3, index + 0)` [S4, unofficial].
   - Increment `index` by 4 [S4, unofficial].

10. **Finalization**:
    - After processing all faces, call `meshAllFaces` or equivalent to finalize buffers, handle special blocks (fluids, plants), and apply lighting/masks if required [S5, unofficial].
    - Return the generated mesh data [S5, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class Vertex:
    pos: Tuple[float, float, float]
    color: Tuple[int, int, int, int]

def chunk_meshing_with_greedy_merge(sheet: List[List[int]], width: int, height: int, block_size: float, z_face: int, colors: List[Tuple[int, int, int, int]]) -> Tuple[List[Vertex], List[int]]:
    """
    Generate a mesh for a single 2D face of a voxel chunk using greedy merging.
    
    Args:
        sheet: 2D array of block IDs, indexed as sheet[y][x]
        width: Width of the chunk in blocks
        height: Height of the chunk in blocks
        block_size: World size of a single voxel block (e.g., 0.25)
        z_face: The Z-coordinate (or depth) of the face being meshed
        colors: Lookup table for block colors, indexed by block ID
        
    Returns:
        vertices: List of Vertex objects
        triangles: List of integer indices
    """
    vertices: List[Vertex] = []
    triangles: List[int] = []
    index: int = 0
    
    # finished[x][y] is True if the cell is empty/air or already processed
    finished: List[List[bool]] = [[True if sheet[y][x] == 0 else False for x in range(width)] for y in range(height)]

    for y in range(height):
        for x in range(width):
            if finished[y][x]:
                continue

            block_id: int = sheet[y][x]
            color: Tuple[int, int, int, int] = colors[block_id - 1] if block_id > 0 else (0, 0, 0, 255)

            # Calculate width
            w: int = 1
            while x + w < width and not finished[y][x + w] and sheet[y][x + w] == block_id:
                w += 1

            # Calculate height
            h: int = 1
            while y + h < height:
                # Check if all cells in the row segment from x to x+w-1 at height y+h match
                match: bool = True
                for dx in range(w):
                    if finished[y + h][x + dx] or sheet[y + h][x + dx] != block_id:
                        match = False
                        break
                if match:
                    h += 1
                else:
                    break

            # Mark region as finished
            for dy in range(h):
                for dx in range(w):
                    finished[y + dy][x + dx] = True

            # Calculate quad geometry
            x_center: float = (x + w / 2.0) * block_size
            y_center: float = (y + h / 2.0) * block_size
            z_pos: float = z_face * block_size
            half_width: float = (w * block_size) / 2.0
            half_height: float = (h * block_size) / 2.0

            # Add vertices
            vertices.append(Vertex((x_center - half_width, y_center - half_height, z_pos), color))
            vertices.append(Vertex((x_center + half_width, y_center - half_height, z_pos), color))
            vertices.append(Vertex((x_center + half_width, y_center + half_height, z_pos), color))
            vertices.append(Vertex((x_center - half_width, y_center + half_height, z_pos), color))

            # Add triangles
            triangles.append(index)
            triangles.append(index + 1)
            triangles.append(index + 2)
            triangles.append(index + 2)
            triangles.append(index + 3)
            triangles.append(index)

            index += 4

    return vertices, triangles
```

### Parameters
- `block_size`: The world size of a single voxel block, typically `0.25` [S4, unofficial].
- `chunk_width`, `chunk_height`: Dimensions of the chunk, typically `16x16` or similar powers of two [S1, unofficial][S4, unofficial].

### Edge Cases and Pitfalls
- **Indexing Assumption**: The algorithm assumes the block array is indexed as `x + (chunkWidth * y)` [S4, unofficial]. Deviations from this layout will cause incorrect merging [S4, unofficial].
- **Boundary Checks**: The height check loop bounds must not exceed `chunkHeight` [S4, unofficial]. Similarly, width checks must not exceed `chunkWidth` [S4, unofficial].
- **Empty Blocks**: Block ID `0` is treated as empty and skipped [S4, unofficial]. Ensure that non-empty blocks do not use `0` as an ID [G].
- **Color Indexing**: Colors are often indexed by `blockID - 1`, implying 1-based block IDs [S4, unofficial]. Handle `blockID == 0` separately to avoid out-of-bounds access [G].
- **Neighbor Culling**: Boundary checks for neighbor blocks must look up neighbors in a `NeighborBlocks` dictionary; if a neighbor is not found, treat it as air [S1, unofficial]. This prevents rendering hidden faces at chunk edges [S1, unofficial].
- **Transparent Faces**: Transparent faces require depth sorting or separate meshes because standard depth testing may fail with blending; implementations use `CompareFunction::GreaterEqual` as a workaround [S3, unofficial].

## Operating characteristics
- **Time Complexity**: $O(W \times H)$ for a face of size $W \times H$, as each block is visited and processed once [S3, unofficial]. The horizontal and vertical expansion checks take $O(W)$ and $O(H)$ respectively, but since blocks are marked as finished, the total work remains linear with respect to the number of blocks [S3, unofficial].
- **Memory Complexity**: $O(V + T)$ where $V$ is the number of vertices and $T$ is the number of triangles in the output mesh [S3, unofficial]. The algorithm requires a `finished` grid of size $W \times H$ [S3, unofficial].
- **Performance**: Significantly reduces draw calls and vertex count compared to per-block meshing by merging coplanar faces [S1, unofficial][S3, unofficial]. Performance depends on the homogeneity of the chunk; highly varied chunks yield less benefit [G].
- **Strengths**: Simple to implement, efficient for large homogeneous areas, reduces GPU overhead [S1, unofficial][S3, unofficial].
- **Limitations**: Does not handle complex geometry or non-rectangular shapes [G]. Requires careful handling of neighbor culling for correct global rendering [S1, unofficial]. Transparent faces require depth sorting or separate meshes [S3, unofficial].

## Background
The algorithm is a standard technique in voxel engine development, often referred to as "Greedy Meshing" or "2D Plane Extraction" [S1, unofficial][S2, unofficial][S3, unofficial]. It is widely used in games like Minecraft and its clones to optimize rendering [S2, unofficial]. The specific implementation details described here are derived from various open-source voxel engine projects [S1, unofficial][S2, unofficial][S3, unofficial].

## Sources
[S1] gera310/Godot4.6-voxel-with-Csharp-and-GDScript, https://github.com/gera310/Godot4.6-voxel-with-Csharp-and-GDScript, fetched 2026-10-26 (unofficial)
[S2] Phase 2: voxel engine com chunks, meshing e edição, https://github.com/EduardoLavall/blockbound/issues/4, fetched 2026-10-26 (unofficial)
[S3] mwbryant/logic_voxels, https://github.com/mwbryant/logic_voxels, fetched 2026-10-27 (unofficial)
[S4] BloodyFish/UnityVoxelEngine, https://github.com/BloodyFish/UnityVoxelEngine, fetched 2026-10-27 (unofficial)
[S5] nerima-games/mc-meshing, https://github.com/nerima-games/mc-meshing, fetched 2026-10-28 (unofficial)
