# Bitmask-based Culling

Also called: Bitmask-Based Face Culling, Bitmask-Based Face Culling & Quad Generation, Greedy Meshing Mask Culling, Voxel Face Bitmask Generation

## Overview
Bitmask-based culling generates surface quads for a voxel chunk by using 2D bitmasks to cull occluded faces, thereby reducing draw calls and vertex count [S1, unofficial]. It solves the problem of naively rendering all six faces of every solid voxel by determining face visibility through bitwise operations on slice masks [S1, unofficial]. Unlike sibling methods that rely on continuous geometric clipping or complex placement logic, this approach uses a matrix of precomputed integer bitmasks to perform fast, deterministic occlusion tests that cull entire faces when fully covered by neighbors [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D voxel chunk of size $CHUNK\_SIZE \times CHUNK\_SIZE \times CHUNK\_SIZE$ [S1, unofficial].
- Output: A set of visible surface quads and a count of visible faces [S1, unofficial].

**Data Structures:**
1.  `opaqueMask`: A 3D array of bitmasks with layout `opaqueMask[CHUNK_SIZE][CHUNK_SIZE][CHUNK_SIZE]` [S1, unofficial]. Each element `opaqueMask[y][z]` is a 2D bitmask (conceptually `Bitmap<CHUNK_SIZE>`) representing the filled voxels along the x-axis for the slice at coordinates $(y, z)$ [S1, unofficial]. If a bit is set, the corresponding voxel is opaque/solid; if clear, it is empty/transparent [G].
2.  `faceMasks`: A 3D array with layout `faceMasks[6+2][CHUNK_SIZE][CHUNK_SIZE]` storing precomputed face visibility masks for each chunk face direction [S1, unofficial]. The first 6 indices correspond to the 6 spatial directions (e.g., -Y, +Y, -Z, +Z, -X, +X), and the remaining indices may store auxiliary masks or be unused depending on implementation [S1, unofficial].
3.  `Quad` (Optional, for greedy meshing): A packed integer structure used to store quad attributes. Layout (32-bit):
    -   Bits 31-27 (5 bits): Position X
    -   Bits 26-22 (5 bits): Position Y
    -   Bits 21-17 (5 bits): Position Z
    -   Bits 16-10 (7 bits): Material ID
    -   Bits 9-5 (5 bits): Length X
    -   Bits 4-0 (5 bits): Length Y [S1, unofficial].

**Algorithm Steps:**
1.  Initialize a boolean flag `quadsHaveChanged` to `false` [S1, unofficial].
2.  Clear the `faceMasks` array [S1, unofficial].
3.  Iterate through the chunk's vertical slices ($y$) from $0$ to $CHUNK\_SIZE - 1$ [S1, unofficial].
4.  For each $y$, iterate through the depth slices ($z$) from $0$ to $CHUNK\_SIZE - 1$ [S1, unofficial].
5.  Copy the current slice's opaque mask to a temporary variable: `currOpaqueMask = opaqueMask[y][z]` [S1, unofficial].
6.  Compute the visibility mask for the face in the negative Y direction (bottom face):
    -   If $y > 0$: The face is visible where the current voxel is opaque AND the voxel below ($y-1$) is NOT opaque [S1, unofficial].
        $$ faceMasks[0][y][z] = currOpaqueMask \ \& \ (\sim opaqueMask[y - 1][z]) $$
    -   If $y = 0$: There is no lower neighbor within the chunk [S1, unofficial]. The face is visible for all opaque voxels in this slice [S1, unofficial].
        $$ faceMasks[0][y][z] = currOpaqueMask $$
7.  Repeat the bitwise culling logic for the remaining face indices (1-5) using the appropriate adjacent slice masks (e.g., for +Y, compare with $y+1$; for Z directions, compare with $z-1$ and $z+1$) to determine visible faces [S1, unofficial].
8.  Iterate through the `faceMasks` to generate geometry [G]. For each set bit in a face mask, emit a quad at the corresponding voxel position [G]. If greedy meshing is applied, adjacent visible faces of the same material are merged into larger quads using the `Quad` packing structure [S1, unofficial].

**Parameters:**
-   $CHUNK\_SIZE$: The dimension of the voxel chunk. Typical values are 16, 32, or 64 [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
-   **Boundary Voxels:** Voxels at the chunk boundaries (e.g., $y=0$) lack a neighbor in the negative direction [S1, unofficial]. The algorithm must handle this by directly assigning the full opaque mask without bitwise negation of a non-existent neighbor [S1, unofficial].
-   **Inter-Chunk Consistency:** When processing multiple chunks, the neighbor check for boundary voxels must access the adjacent chunk's `opaqueMask` to correctly cull faces shared between chunks [G].
-   **Precision:** Bitwise operations are exact, but the size of the bitmask type must match $CHUNK\_SIZE$. If $CHUNK\_SIZE > 32$ or $64$, multi-word bitmasks or larger integer types are required [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bitmask_cull_chunk(opaque_mask, chunk_size):
    """
    opaque_mask: list of lists of ints, opaque_mask[y][z] is a bitmask for the x-axis slice.
    Returns: list of visible Quad objects.
    """
    face_masks = [[[0] * chunk_size for _ in range(chunk_size)] for _ in range(6)]
    visible_quads = []

    for y in range(chunk_size):
        for z in range(chunk_size):
            curr_mask = opaque_mask[y][z]

            # Face 0: -Y (bottom)
            if y > 0:
                face_masks[0][y][z] = curr_mask & ~opaque_mask[y - 1][z]
            else:
                face_masks[0][y][z] = curr_mask

            # Face 1: +Y (top)
            if y < chunk_size - 1:
                face_masks[1][y][z] = curr_mask & ~opaque_mask[y + 1][z]
            else:
                face_masks[1][y][z] = curr_mask

            # Face 2: -Z (front)
            if z > 0:
                face_masks[2][y][z] = curr_mask & ~opaque_mask[y][z - 1]
            else:
                face_masks[2][y][z] = curr_mask

            # Face 3: +Z (back)
            if z < chunk_size - 1:
                face_masks[3][y][z] = curr_mask & ~opaque_mask[y][z + 1]
            else:
                face_masks[3][y][z] = curr_mask

            # Faces 4 (-X) and 5 (+X) require bit-level iteration within the slice mask
            for x in range(chunk_size):
                if (curr_mask >> x) & 1:
                    # Face 4: -X (left)
                    if x > 0 and not ((curr_mask >> (x - 1)) & 1):
                        visible_quads.append(Quad(x, y, z, 4))
                    elif x == 0:
                        visible_quads.append(Quad(x, y, z, 4))
                    # Face 5: +X (right)
                    if x < chunk_size - 1 and not ((curr_mask >> (x + 1)) & 1):
                        visible_quads.append(Quad(x, y, z, 5))
                    elif x == chunk_size - 1:
                        visible_quads.append(Quad(x, y, z, 5))

    return visible_quads

class Quad:
    """Simple container for quad attributes matching the 32-bit packed layout."""
    def __init__(self, x, y, z, face_index):
        self.x = x
        self.y = y
        self.z = z
        self.face_index = face_index
```

## Subtopics

### [Voxel Block Placement with Face Culling](923-voxel-block-placement-with-face-culling.md)
Voxel Block Placement with Face Culling is a technique for dynamically updating a voxel chunk's internal state and face visibility when blocks are placed or removed, using neighbor checks to toggle shared faces without regenerating the entire mesh. It is chosen when frequent, small modifications to the voxel world occur, allowing for incremental updates rather than full mesh regeneration.

### [Face Coverage Mask Culling](3397-face-coverage-mask-culling.md)
Face Coverage Mask Culling is a voxel mesh optimization method that determines face visibility using discrete bitmasks instead of boolean solid flags. It solves the visibility ambiguity of partial shapes (stairs, slabs, leaves) where a single face contains both covered and uncovered regions. Unlike sibling methods that rely on continuous geometric clipping or complex placement logic, this approach uses a matrix of precomputed integer bitmasks to perform fast, deterministic occlusion tests that cull entire faces when fully covered by neighbors.

### [Voxel Face Culling](8747-voxel-face-culling.md)
Voxel Face Culling is a surface extraction optimization that reduces rendering load by generating geometry only for voxel faces adjacent to empty space (air) or transparent blocks, thereby hiding internal faces between solid blocks. It solves the problem of naively rendering all six faces of every solid voxel, which results in massive overdraw and high vertex counts [G]. Unlike its sibling [Voxel Block Placement with Face Culling](923-voxel-block-placement-with-face-culling.md), which often relies on block placement logic, Voxel Face Culling focuses strictly on the geometric adjacency check to determine face visibility [G]. It differs from [Face Coverage Mask Culling](3397-face-coverage-mask-culling.md) by operating on individual voxel boundaries rather than aggregated coverage masks [G].

### [Voxel Mesh Generation with Interior Face Culling](14209-voxel-mesh-generation-with-interior-face-culling.md)
This method converts a set of 2D pixel coordinates into a 3D triangle mesh representing a voxelized image, where each pixel corresponds to a unit cube. It solves the problem of generating efficient surface geometry from discrete 2D data by emitting only exterior faces and culling interior faces between adjacent same-group pixels. Unlike general surface extraction methods that operate on 3D volumes, this approach operates directly on 2D pixel grids, assuming a fixed depth (Z-axis) extent.

### Buried Bitmask Optimization
Buried Bitmask Optimization is a bitmask used to track which blocks in a chunk are 'buried' (fully surrounded by opaque blocks), allowing the renderer to skip mesh generation for those blocks [S2, unofficial]. The process involves resetting the buried bitmask for the chunk, creating mapped adjacent chunks for neighbor access, and iterating through all blocks to determine if they are buried by calling `block->isBuried(...)` [S2, unofficial]. If all blocks in the chunk are buried (checked via `buriedBitmask->AreAllBlocksSet()`), the mesh is marked as empty and generation is skipped [S2, unofficial]. When generating the mesh, any block that is air or has its buried flag set in the bitmask is skipped [S2, unofficial].

## Operating characteristics
-   **Time Complexity:** Not given in the sources.
-   **Memory Complexity:** $O(V)$ for storing the `opaqueMask` and `faceMasks` arrays [S1, unofficial].
-   **Measured Performance:** Significant reduction in draw calls and vertex count compared to naive voxel rendering [S1, unofficial].
-   **Strengths:** Fast bitwise operations; simple logic; effective for static or semi-static chunks [S1, S2, unofficial].
-   **Limitations:** Requires full chunk regeneration or careful incremental updates for dynamic changes; does not handle partial face coverage (e.g., slabs) natively without extensions like Face Coverage Mask Culling [S2, unofficial].
-   **When to use:** Ideal for Minecraft-like voxel engines with chunk-based world management [S1, unofficial].
-   **When not to use:** Not given in the sources.

## Background
Bitmask-based culling originated in the context of voxel engine development, particularly in games like Minecraft, where efficient mesh generation is critical for performance [S1, S2, unofficial]. The technique leverages the discrete nature of voxel data to replace expensive geometric intersection tests with fast bitwise logical operations [S1, unofficial].

## Sources
[S1] IVSOP/VoxelEngine, https://github.com/IVSOP/VoxelEngine, fetched 2026-10-26 (unofficial)
[S2] gabkhanfig/Cube, https://github.com/gabkhanfig/Cube, fetched 2026-10-27 (unofficial)
