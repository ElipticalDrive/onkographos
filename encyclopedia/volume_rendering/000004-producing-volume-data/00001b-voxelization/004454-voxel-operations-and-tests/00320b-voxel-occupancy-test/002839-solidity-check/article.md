# Solidity Check

Also called: Void Check with Boundary Handling, Voxel Solid Check, isSolid

## Overview
Solidity Check determines whether a voxel at coordinates $(x, y, z)$ in a 3D grid is occupied by solid material or is empty (void) [S2, S3, unofficial]. It serves as a fundamental query primitive for voxel-based operations, including collision detection and surface detection [S1, S2, S3, unofficial]. Unlike basic occupancy tests that only query a single coordinate, this method explicitly handles boundary conditions, coordinate wrapping for horizontal axes, and chunk-based memory layouts to ensure consistent behavior at world edges [S1, S3, unofficial].

## How it works
**Inputs:**
- World coordinates $(x, y, z)$ as integers [S3, unofficial].
- Map dimensions: width $W$, height $H$, depth $D$ [S2, S3, unofficial].
- Chunk size $C$ and chunk data array [S1, unofficial].

**Outputs:**
- Boolean: `True` if solid, `False` if void [S2, S3, unofficial].

**Data Structures:**
- `libvxl_map`: Contains `width`, `height`, `depth`, and a pointer to `chunks` [S3, unofficial].
- `libvxl_chunk`: Contains a pointer to `blocks`, `length`, and `index` [S3, unofficial].
- Voxel storage layout varies by implementation; some use flat arrays per chunk, while others use packed bit structures within blocks [S1, S3, unofficial].

**Steps:**
1. **Z-axis Boundary Check:** If $z < 0$, return `False` (void) [S3, unofficial]. If $z \ge D$, return `True` (solid) [S3, unofficial].
2. **Global Bounds & Wrapping:** If $x < 0$ or $y < 0$ or $x \ge W$ or $y \ge H$, return `False` (void) per [S2, unofficial], or apply modulo wrapping $x' = x \pmod W$, $y' = y \pmod H$ per [S3, unofficial]. $z$ is not wrapped [S3, unofficial].
3. **Chunk Index Calculation:** Calculate the chunk index containing $(x', y', z)$ using a dense layout formula [G]. If the calculated index is $-1$ (out of bounds), return `False` (void) [S1, unofficial].
4. **Local Voxel Index:** Calculate the local offset within the chunk: $idx = (x' \pmod C) + (z \pmod C) \cdot C + (y' \pmod C) \cdot C^2$ [S1, unofficial].
5. **Value Extraction & Return:** Check the voxel state at $idx$. Sources disagree on the solid/void bit convention: [S2, unofficial] treats `1` as solid, while [S1, unofficial] treats `0` as solid and non-zero values as void [S1, S2, unofficial]. Return the corresponding boolean.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solidity_check(x, y, z, width, height, depth, chunk_size, chunks):
    # Step 1: Z-axis boundary check
    if z < 0:
        return False  # Void [S3, unofficial]
    if z >= depth:
        return True   # Solid [S3, unofficial]

    # Step 2: Global bounds check
    if x < 0 or y < 0 or x >= width or y >= height:
        return False  # Void [S2, unofficial]

    # Step 3: Coordinate wrapping for X and Y
    x_wrapped = x % width
    y_wrapped = y % height

    # Step 4: Chunk index calculation (dense layout) [G]
    chunks_per_z_slice = (width // chunk_size) * (height // chunk_size)
    chunks_per_y_row = width // chunk_size
    bx = x_wrapped // chunk_size
    by = y_wrapped // chunk_size
    bz = z // chunk_size
    chunk_index = bz * chunks_per_z_slice + by * chunks_per_y_row + bx

    if chunk_index < 0 or chunk_index >= len(chunks):
        return False  # Void (out of bounds chunk) [S1, unofficial]

    chunk = chunks[chunk_index]

    # Step 5: Local voxel index within chunk
    lx = x_wrapped % chunk_size
    ly = y_wrapped % chunk_size
    lz = z % chunk_size
    local_idx = lx + lz * chunk_size + ly * (chunk_size * chunk_size)

    # Step 6: Retrieve voxel state
    # Convention varies: [S2, unofficial] treats 1 as solid, [S1, unofficial] treats 0 as solid
    voxel_val = chunk.blocks[local_idx]
    return voxel_val == 1
```

**Parameters:**
- `chunk_size`: Not given in the sources.
- `width`, `height`, `depth`: Dimensions of the world map [S3, unofficial].

**Edge Cases:**
- $z < 0$: Always void [S3, unofficial].
- $z \ge depth$: Always solid [S3, unofficial].
- $x, y$ out of bounds: Always void [S2, unofficial].
- Chunk not loaded or index $-1$: Treated as void [S1, unofficial].

## Subtopics

### [Surface Detection](5803-surface-detection.md)
Identifies boundary voxels by checking their immediate neighborhood for non-solid elements. It distinguishes boundary elements from interior ones, enabling surface-specific operations like tension application or geometric area measurement. Unlike basic occupancy tests that only query a single coordinate, this method evaluates the 6-connected neighborhood or spherical occlusion to determine surface status.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Not given in the sources.
- **Strengths:** Handles boundaries consistently, supports coordinate wrapping, integrates with chunk-based memory layouts [S1, S3, unofficial].
- **Limitations:** Requires chunk management and boundary/wrapping logic [S1, S3, unofficial].

## Background
`libvxl` by xtreme8000 provides a C implementation for voxel map handling, including this check [S3, unofficial]. Python and JavaScript implementations exist in community repositories, though specific usage contexts for those implementations are not detailed in the provided sources [S1, S2, unofficial].

## Sources
[S1] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
[S2] RainArcanjo/CubWrldJS, https://github.com/RainArcanjo/CubWrldJS, fetched 2026-10-27 (unofficial)
[S3] xtreme8000/libvxl, https://github.com/xtreme8000/libvxl, fetched 2026-10-28 (unofficial)
