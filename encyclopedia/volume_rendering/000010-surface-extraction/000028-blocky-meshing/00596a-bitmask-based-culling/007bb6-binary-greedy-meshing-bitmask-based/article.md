# Binary Greedy Meshing (Bitmask-based)

Also called: Binary greedy meshing algorythm, Face Culling with Bitmasks, Greedy Meshing via Bitmasks

## Overview
Binary greedy meshing reduces vertex count and draw calls in voxel rendering by merging adjacent coplanar faces of the same block type into larger rectangular quads using 64-bit integer bitmasks [S1, unofficial]. It differs from standard face culling by identifying continuous runs of solid blocks via bitwise edge detection, though the current implementation hardcodes face lengths to zero, meaning it generates one quad per detected segment start rather than fully extended rectangles [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A voxel chunk of dimensions `CHUNK_WIDTH` × `CHUNK_HEIGHT` × `CHUNK_WIDTH` [S1, unofficial].
- Input: Neighbor chunk data for boundary integration [S1, unofficial].
- Output: Six arrays of `DATA_TYPE` (64-bit integers), one for each face direction (Backward X, Forward X, Backward Y, Forward Y, Backward Z, Forward Z) [S1, unofficial].

**Data Structures:**
- `DATA_TYPE`: A 64-bit integer with the following layout [S1, unofficial]:
  - Bits 0-4: X coordinate (5 bits)
  - Bits 5-9: Y coordinate (5 bits)
  - Bits 10-14: Z coordinate (5 bits)
  - Bits 15-21: Block ID (7 bits)
  - Bits 22-26: Face length X (5 bits, hardcoded to 0 in current implementation) [S1, unofficial]
  - Bits 27-31: Face length Y (5 bits, hardcoded to 0 in current implementation) [S1, unofficial]
  - Bits 32-63: Unused/Reserved [S1, unofficial]
- Bitmask Arrays: Three arrays of 64-bit integers initialized to 0 [S1, unofficial]. The X and Z axes use size `(CHUNK_WIDTH + 2) × (CHUNK_HEIGHT + 2)`, while the Y-axis bitmask is explicitly sized `(CHUNK_WIDTH + 2) × (CHUNK_WIDTH + 2)`, assuming a square X-Z cross-section [S1, unofficial].

**Steps:**
1. **Initialize Bitmasks:** Create `xAxisBitmask`, `yAxisBitmask`, and `zAxisBitmask` arrays of the specified sizes, initialized to 0 [S1, unofficial].
2. **Populate Bitmasks:** Iterate over all voxels `(x, y, z)` in the chunk [S1, unofficial]. If `BLOCK_AT(chunk, x, y, z)` is non-zero (solid), set the corresponding bit in the relevant axis bitmask [S1, unofficial]:
   - X-axis (Y-Z planes): `xAxisBitmask[y * CHUNK_HEIGHT + z] |= (1 << (x + 1))` [S1, unofficial].
   - Y-axis (X-Z planes): `yAxisBitmask[z * CHUNK_WIDTH + x] |= (1 << (y + 1))` [S1, unofficial].
   - Z-axis (X-Y planes): `zAxisBitmask[y * CHUNK_HEIGHT + x] |= (1 << (z + 1))` [S1, unofficial].
   The bit shift is offset by 1 to allow for neighbor data integration at the boundaries [S1, unofficial].
3. **Integrate Neighbor Data:** For each axis, check if adjacent chunks are loaded and contain solid blocks at the boundary [S1, unofficial]:
   - X-axis: If the negative X neighbor is loaded and has a solid block at `x=CHUNK_WIDTH-1`, set bit 0 in `xAxisBitmask` [S1, unofficial]. If the positive X neighbor is loaded and has a solid block at `x=0`, set bit `CHUNK_WIDTH + 1` [S1, unofficial].
   - Y-axis: If the negative Y neighbor is loaded and has a solid block at `y=CHUNK_HEIGHT-1`, set bit 0 in `yAxisBitmask` [S1, unofficial]. If the positive Y neighbor is loaded and has a solid block at `y=0`, set bit `CHUNK_HEIGHT + 1` in `yAxisBitmask` [S1, unofficial].
   - Z-axis: If the negative Z neighbor is loaded and has a solid block at `z=CHUNK_WIDTH-1`, set bit 0 in `zAxisBitmask` [S1, unofficial]. If the positive Z neighbor is loaded and has a solid block at `z=0`, set bit `CHUNK_WIDTH + 1` [S1, unofficial].
4. **Process Each Axis:** For each axis (X, Y, Z), iterate through the columns (or rows) of the corresponding bitmask array [S1, unofficial]. Let `col` be the 64-bit integer value for a column [S1, unofficial].
5. **Calculate Edge Masks:**
   - Forward edge mask (start of a segment): `forwardCol = col & ~(col >> 1)` [S1, unofficial]. Then shift right by 1: `forwardCol = forwardCol >> 1` [S1, unofficial].
   - Backward edge mask (end of a segment): `backwardCol = col & ~(col << 1)` [S1, unofficial]. Then shift right by 1: `backwardCol = backwardCol >> 1` [S1, unofficial].
6. **Apply Boundary Masks:** Ensure segments do not extend beyond the chunk's logical width by masking out bits beyond `CHUNK_WIDTH`:
   - `forwardCol = forwardCol & ~((1 << CHUNK_WIDTH))` [S1, unofficial].
   - `backwardCol = backwardCol & ~((1 << CHUNK_WIDTH))` [S1, unofficial].
7. **Generate Quads:** Iterate through each bit position `j` from 0 to `CHUNK_WIDTH - 1` [S1, unofficial]:
   - If the `j`-th bit is set in `forwardCol`, generate a quad for the forward face [S1, unofficial].
   - If the `j`-th bit is set in `backwardCol`, generate a quad for the backward face [S1, unofficial].
8. **Encode and Store Data:** For each generated quad, encode the data into a `DATA_TYPE` integer [S1, unofficial]:
   - Set X, Y, Z coordinates from the current position [S1, unofficial].
   - Set Block ID from `BLOCK_AT(chunk, x, y, z)` [S1, unofficial].
   - Set Face Length X and Y to 0 (hardcoded in current implementation) [S1, unofficial].
   - Push the encoded data into the appropriate vertex buffer array (`vertices[0]` to `vertices[5]`) corresponding to the face direction [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def binary_greedy_meshing(chunk, neighbors):
    CHUNK_WIDTH = chunk.width
    CHUNK_HEIGHT = chunk.height
    vertices = [ [] for _ in range(6) ]  # 0:BackX, 1:FwdX, 2:BackY, 3:FwdY, 4:BackZ, 5:FwdZ
    
    # Initialize bitmasks
    xAxisBitmask = [0] * ((CHUNK_WIDTH + 2) * (CHUNK_HEIGHT + 2))
    yAxisBitmask = [0] * ((CHUNK_WIDTH + 2) * (CHUNK_WIDTH + 2))
    zAxisBitmask = [0] * ((CHUNK_WIDTH + 2) * (CHUNK_HEIGHT + 2))
    
    # Populate bitmasks
    for y in range(CHUNK_HEIGHT):
        for z in range(CHUNK_WIDTH):
            for x in range(CHUNK_WIDTH):
                if chunk.block(x, y, z) != 0:
                    xAxisBitmask[y * CHUNK_HEIGHT + z] |= (1 << (x + 1))
                    yAxisBitmask[z * CHUNK_WIDTH + x] |= (1 << (y + 1))
                    zAxisBitmask[y * CHUNK_HEIGHT + x] |= (1 << (z + 1))
    
    # Integrate neighbor data (X-axis)
    if neighbors[4] is not None:  # Negative X
        for y in range(CHUNK_HEIGHT):
            for z in range(CHUNK_WIDTH):
                if neighbors[4].block(CHUNK_WIDTH - 1, y, z) != 0:
                    xAxisBitmask[y * CHUNK_HEIGHT + z] |= (1 << 0)
    if neighbors[5] is not None:  # Positive X
        for y in range(CHUNK_HEIGHT):
            for z in range(CHUNK_WIDTH):
                if neighbors[5].block(0, y, z) != 0:
                    xAxisBitmask[y * CHUNK_HEIGHT + z] |= (1 << (CHUNK_WIDTH + 1))
                    
    # Integrate neighbor data (Y-axis)
    if neighbors[2] is not None:  # Negative Y
        for x in range(CHUNK_WIDTH):
            for z in range(CHUNK_WIDTH):
                if neighbors[2].block(x, CHUNK_HEIGHT - 1, z) != 0:
                    yAxisBitmask[z * CHUNK_WIDTH + x] |= (1 << 0)
    if neighbors[3] is not None:  # Positive Y
        for x in range(CHUNK_WIDTH):
            for z in range(CHUNK_WIDTH):
                if neighbors[3].block(x, 0, z) != 0:
                    yAxisBitmask[z * CHUNK_WIDTH + x] |= (1 << (CHUNK_HEIGHT + 1))
                    
    # Integrate neighbor data (Z-axis)
    if neighbors[0] is not None:  # Negative Z
        for x in range(CHUNK_WIDTH):
            for y in range(CHUNK_HEIGHT):
                if neighbors[0].block(x, y, CHUNK_WIDTH - 1) != 0:
                    zAxisBitmask[y * CHUNK_HEIGHT + x] |= (1 << 0)
    if neighbors[1] is not None:  # Positive Z
        for x in range(CHUNK_WIDTH):
            for y in range(CHUNK_HEIGHT):
                if neighbors[1].block(x, y, 0) != 0:
                    zAxisBitmask[y * CHUNK_HEIGHT + x] |= (1 << (CHUNK_WIDTH + 1))
                    
    # Process X-axis (Y-Z planes)
    for i in range(CHUNK_HEIGHT * CHUNK_WIDTH):
        col = xAxisBitmask[i]
        forwardXCol = col & ~(col >> 1)
        forwardXCol >>= 1
        forwardXCol &= ~((1 << CHUNK_WIDTH))
        backwardXCol = col & ~(col << 1)
        backwardXCol >>= 1
        backwardXCol &= ~((1 << CHUNK_WIDTH))
        
        y_coord = i // CHUNK_WIDTH
        z_coord = i % CHUNK_WIDTH
        
        for j in range(CHUNK_WIDTH):
            if (forwardXCol >> j) & 1:
                data = (j & 0x1F) | ((y_coord & 0x1F) << 5) | ((z_coord & 0x1F) << 10) | ((chunk.block(j, y_coord, z_coord) & 0x7F) << 15) | (0 << 22) | (0 << 27)
                vertices[1].append(data)
            if (backwardXCol >> j) & 1:
                data = (j & 0x1F) | ((y_coord & 0x1F) << 5) | ((z_coord & 0x1F) << 10) | ((chunk.block(j, y_coord, z_coord) & 0x7F) << 15) | (0 << 22) | (0 << 27)
                vertices[0].append(data)
                
    # Process Y-axis (X-Z planes)
    for i in range(CHUNK_WIDTH * CHUNK_WIDTH):
        col = yAxisBitmask[i]
        forwardYCol = col & ~(col >> 1)
        forwardYCol >>= 1
        forwardYCol &= ~((1 << CHUNK_WIDTH))
        backwardYCol = col & ~(col << 1)
        backwardYCol >>= 1
        backwardYCol &= ~((1 << CHUNK_WIDTH))
        
        x_coord = i % CHUNK_WIDTH
        z_coord = i // CHUNK_WIDTH
        
        for j in range(CHUNK_WIDTH):
            if (forwardYCol >> j) & 1:
                data = ((x_coord & 0x1F) << 0) | ((j & 0x1F) << 5) | ((z_coord & 0x1F) << 10) | ((chunk.block(x_coord, j, z_coord) & 0x7F) << 15) | (0 << 22) | (0 << 27)
                vertices[3].append(data)
            if (backwardYCol >> j) & 1:
                data = ((x_coord & 0x1F) << 0) | ((j & 0x1F) << 5) | ((z_coord & 0x1F) << 10) | ((chunk.block(x_coord, j, z_coord) & 0x7F) << 15) | (0 << 22) | (0 << 27)
                vertices[2].append(data)
                
    # Process Z-axis (X-Y planes)
    for i in range(CHUNK_HEIGHT * CHUNK_WIDTH):
        col = zAxisBitmask[i]
        forwardZCol = col & ~(col >> 1)
        forwardZCol >>= 1
        forwardZCol &= ~((1 << CHUNK_WIDTH))
        backwardZCol = col & ~(col << 1)
        backwardZCol >>= 1
        backwardZCol &= ~((1 << CHUNK_WIDTH))
        
        x_coord = i % CHUNK_HEIGHT
        y_coord = i // CHUNK_HEIGHT
        
        for j in range(CHUNK_WIDTH):
            if (forwardZCol >> j) & 1:
                data = ((x_coord & 0x1F) << 0) | ((y_coord & 0x1F) << 5) | ((j & 0x1F) << 10) | ((chunk.block(x_coord, y_coord, j) & 0x7F) << 15) | (0 << 22) | (0 << 27)
                vertices[5].append(data)
            if (backwardZCol >> j) & 1:
                data = ((x_coord & 0x1F) << 0) | ((y_coord & 0x1F) << 5) | ((j & 0x1F) << 10) | ((chunk.block(x_coord, y_coord, j) & 0x7F) << 15) | (0 << 22) | (0 << 27)
                vertices[4].append(data)
                
    return vertices
```

**Parameters:**
- `CHUNK_HEIGHT`: The height of the chunk in voxels. Used for bitmask array sizing [S1, unofficial].
- `CHUNK_WIDTH`: The width of the chunk in voxels. Used for bitmask array sizing and boundary masking [S1, unofficial].

**Edge Cases and Pitfalls:**
- The current implementation hardcodes the face length fields to 0, implying that the greedy meshing logic for determining the *extent* (length) of the merged face is not fully implemented in this code snippet, or the length is implicitly handled by the renderer/vertex format differently [S1, unofficial].
- Neighbor data integration is critical for correct boundary handling; failure to integrate neighbor data will result in incorrect merging across chunk boundaries [S1, unofficial].
- The bitmask array sizing assumes a square cross-section for the Y-axis bitmask (`CHUNK_WIDTH × CHUNK_WIDTH`), which may not be general for all chunk shapes [S1, unofficial].

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Measured Performance:** Not given in the sources.
**Scaling:** Scales linearly with chunk size [S1, unofficial].
**Strengths:** Efficient bitwise operations for edge detection; reduces vertex count by merging coplanar faces [S1, unofficial].
**Limitations:** Current implementation does not fully implement greedy meshing for face lengths; hardcoded to 0 [S1, unofficial]. Assumes square cross-section for Y-axis bitmask [S1, unofficial].
**When to use:** When rendering voxel chunks with many coplanar faces of the same block type [S1, unofficial].
**When not to use:** When face lengths are critical and not handled by the renderer; when chunk shapes are not square in cross-section [S1, unofficial].

## Background
Binary greedy meshing was introduced in a rework of the mesh generation system in the `ft_vox` project by HaSYxD in July-August 2025 [S1, unofficial]. It aims to allow for fast greedy meshing and potential LOD support [S1, unofficial].

## Sources
[S1] complete rework of the mesh generation system. Ground work to allow for fast greedy meshing and potential LOD suppport, https://github.com/DailyWind00/ft_vox/pull/29/commits/7be5f65f5cd10e7e3cc8020c9bd187ce6e52c356, fetched 2026-11-08 (unofficial)
[S2] Code clean-up and finishing-up in preparation for the greedy meshing algorythm, https://github.com/DailyWind00/ft_vox/pull/29/commits/ce4399ed7202d06ff126733371bd7273ab5bdde0, fetched 2026-11-08 (unofficial)
