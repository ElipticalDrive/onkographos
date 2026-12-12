# Solidity Check

Also called: Void Check with Boundary Handling, Voxel Solid Check, isSolid

## Overview
Solidity Check determines whether a specific voxel coordinate $(x, y, z)$ in a 3D grid is occupied by solid material or is empty (void) [S2, S3, unofficial]. It serves as the fundamental query primitive for voxel-based collision detection, culling, and surface detection [S1, S2, S3, unofficial]. Unlike simple point-in-box tests, this method explicitly handles boundary conditions, coordinate wrapping for horizontal axes, and chunk-based memory layouts to ensure consistent behavior at world edges [S1, S3, unofficial]. It distinguishes itself from siblings like [Voxel Filled Check](1705-voxel-filled-check.md) by incorporating specific boundary logic (e.g., treating out-of-bounds as solid) rather than just querying raw occupancy bits [S1, S3, unofficial].

## How it works
**Inputs:**
- World coordinates $(x, y, z)$ as integers [S3, unofficial].
- Map dimensions: width $W$, height $H$, depth $D$ [S2, S3, unofficial].
- Chunk size: $C$ (typically a power of 2, e.g., 16 or 32) [S1, S3, unofficial].
- Chunk data structure: an array of chunks, where each chunk contains a packed array of voxel states [S1, S3, unofficial].

**Outputs:**
- Boolean: `True` if the voxel is solid, `False` if it is void/empty [S2, S3, unofficial].

**Data Structures:**
- `libvxl_map`: Contains `width`, `height`, `depth`, and a pointer to `chunks` [S3, unofficial].
- `libvxl_chunk`: Contains a pointer to `blocks` (or voxel data), `length`, and `index` [S3, unofficial].
- Voxel storage: In `libvxl`, voxels are packed into bits within `libvxl_block` structures, where each block represents a sub-volume [S3, unofficial]. In simpler implementations (like [S1, unofficial]), a flat boolean or integer array is used per chunk.

**Steps:**
1. **Z-axis Boundary Check:** If $z < 0$, return `False` (void) [S3, unofficial]. If $z \ge D$, return `True` (solid) [S3, unofficial]. This prevents rendering holes at the top of the world [S1, unofficial].
2. **X/Y-axis Boundary Check:** If $x < 0$ or $x \ge W$ or $y < 0$ or $y \ge H$, return `True` (solid) [S1, S3, unofficial]. Out-of-bounds chunks are treated as solid to prevent edge artifacts [S1, unofficial]. (Note: [S2, unofficial] returns `False` for out-of-bounds, but [S1, unofficial] and [S3, unofficial] specify solid for boundary handling.)
3. **Coordinate Wrapping:** For valid $x$ and $y$, apply modulo wrapping: $x' = x \pmod W$, $y' = y \pmod H$ [S3, unofficial]. $z$ is not wrapped; it is used directly for chunk indexing [S3, unofficial].
4. **Chunk Index Calculation:** Calculate the chunk index containing $(x', y', z)$ using a standard dense layout formula [G]. In `libvxl`, chunks are organized linearly or by Z-slice [S3, unofficial].
5. **Local Voxel Index:** Calculate the local offset within the chunk. For a 3D chunk of size $C \times C \times C$:
   $$ local\_idx = (x' \pmod C) + (z \pmod C) \cdot C + (y' \pmod C) \cdot C^2 $$
   This ordering places $x$ as the least significant index, followed by $z$, then $y$ [S1, unofficial].
6. **Value Extraction:** Retrieve the voxel state from the chunk's data. If stored as bits/ints, check if the value at $local\_idx$ is non-zero (1 = solid, 0 = void) [S2, unofficial].
7. **Return Result:** Return `True` if solid, `False` otherwise [S2, S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solidity_check(x, y, z, width, height, depth, chunk_size, chunks):
    # Step 1: Z-axis boundary check
    if z < 0:
        return False  # Void
    if z >= depth:
        return True   # Solid (boundary)

    # Step 2: X/Y-axis boundary check
    if x < 0 or x >= width or y < 0 or y >= height:
        return True   # Solid (boundary)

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
        return True  # Solid (out of bounds chunk) [S1, unofficial]

    chunk = chunks[chunk_index]

    # Step 5: Local voxel index within chunk
    lx = x_wrapped % chunk_size
    ly = y_wrapped % chunk_size
    lz = z % chunk_size
    local_idx = lx + lz * chunk_size + ly * (chunk_size * chunk_size)

    # Step 6: Retrieve voxel state
    # Convention varies: [S2, unofficial] uses 1=solid, [S1, unofficial] uses 0=solid
    is_solid = chunk.data[local_idx] != 0

    return is_solid
```

**Parameters:**
- `chunk_size`: Typically 16 or 32 [S1, S3, unofficial].
- `width`, `height`, `depth`: Dimensions of the world map [S3, unofficial].

**Edge Cases:**
- $z < 0$: Always void [S3, unofficial].
- $z \ge depth$: Always solid [S3, unofficial].
- $x, y$ out of bounds: Always solid [S1, S3, unofficial].
- Chunk not loaded: Treated as solid to prevent holes [S1, unofficial].

## Subtopics

### [Surface Detection](5803-surface-detection.md)
Identifies boundary voxels by checking neighbors. Uses Solidity Check as a primitive to distinguish surface from interior.

## Operating characteristics
- **Time Complexity:** $O(1)$ per query, assuming chunk lookup is $O(1)$ [S1, S3, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Performance:** Fast for random access if chunks are in memory [S3, unofficial].
- **Strengths:** Handles boundaries consistently, supports wrapping, efficient bit-packing [S1, S3, unofficial].
- **Limitations:** Requires chunk management, may have cache misses for random access [S3, unofficial].

## Background
Originated in voxel-based game engines and 3D modeling tools. `libvxl` by xtreme8000 provides a C implementation for voxel map handling [S3, unofficial]. Python implementations like StanislavPetrovV/Minecraft use it for world generation and collision [S1, unofficial]. JavaScript implementations like RainArcanjo/CubWrldJS use it for browser-based voxel rendering [S2, unofficial].

## Sources
[S1] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
[S2] RainArcanjo/CubWrldJS, https://github.com/RainArcanjo/CubWrldJS, fetched 2026-10-27 (unofficial)
[S3] xtreme8000/libvxl, https://github.com/xtreme8000/libvxl, fetched 2026-10-28 (unofficial)
