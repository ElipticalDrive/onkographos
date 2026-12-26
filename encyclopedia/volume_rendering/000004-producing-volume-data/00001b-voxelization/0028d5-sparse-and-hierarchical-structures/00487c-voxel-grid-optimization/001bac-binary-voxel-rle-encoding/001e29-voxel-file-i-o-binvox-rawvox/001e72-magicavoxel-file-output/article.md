# MagicaVoxel File Output
Also called: MagicaVoxel Export, VOX File Export

## Overview
Exports voxel particles to the MagicaVoxel `.vox` binary format, handling grid sizing and chunk structure [S1, unofficial].

## How it works
**Inputs:** A list of voxel particles (position $p=(x,y,z)$ and color index $c$), resolution $res$, and optional flags for squared padding [S1, unofficial].
**Outputs:** A binary `.vox` file [S1, unofficial].

**Data Structures:**
The file consists of a header followed by chunks [S1, unofficial]. Each chunk has an ID (4 bytes), a size (4 bytes), and content [S1, unofficial].
- **Header:** `'VOX '` (4 bytes), version `150` (4 bytes, little-endian u32) [S1, unofficial].
- **MAIN Chunk:** ID `'MAIN'`, size = sum of child chunk sizes + padding [S1, unofficial].
- **SIZE Chunk:** ID `'SIZE'`, size `12`, padding `0`, dimensions $size_x, size_y, size_z$ (4 bytes each, little-endian u32) [S1, unofficial].
- **XYZI Chunk:** ID `'XYZI'`, content size $4 + N \times 4$ (where $N$ is voxel count), padding `0`, count $N$ (4 bytes, u32), followed by $N$ tuples of $(vx, vy, vz, index)$ (4 bytes each: i32, i32, i32, u8) [S1, unofficial].

**Steps:**
1. **Calculate Bounding Box:** Initialize $min\_x, min\_y, min\_z$ to $+\infty$ and $max\_x, max\_y, max\_z$ to $-\infty$ [S1, unofficial]. Iterate over all particles $p_i$ to update bounds [S1, unofficial].
2. **Compute Grid Dimensions:**
   $$size\_x = \text{round}\left(\frac{max\_x - min\_x}{res}\right) + 1$$
   $$size\_y = \text{round}\left(\frac{max\_y - min\_y}{res}\right) + 1$$
   $$size\_z = \text{round}\left(\frac{max\_z - min\_z}{res}\right) + 1$$
   Clamp each dimension to a maximum of 256 to respect MagicaVoxel's per-model limit [S1, unofficial].
3. **Write Header:** Write `'VOX '` and version `150` as little-endian u32 [S1, unofficial].
4. **Write MAIN Chunk:** Calculate total size of children: $SIZE$ chunk (24 bytes) + $XYZI$ chunk (16 bytes + $4 \times N$ bytes) [S1, unofficial]. Write ID `'MAIN'` and calculated size [S1, unofficial].
5. **Write SIZE Chunk:** Write ID `'SIZE'`, size `12`, padding `0` [S1, unofficial]. Write $size_x, size_y, size_z$ as little-endian u32 [S1, unofficial].
6. **Write XYZI Chunk:** Calculate voxel coordinates for each particle:
   $$vx = \text{round}\left(\frac{p.x - min\_x}{res}\right)$$
   $$vy = \text{round}\left(\frac{p.y - min\_y}{res}\right)$$
   $$vz = \text{round}\left(\frac{p.z - min\_z}{res}\right)$$
   (Note: Source [S2, unofficial] uses coordinate transformation $(x, z, y)$ for export, implying a swap of Y and Z axes relative to standard Cartesian or source grid [S2, unofficial].)
   Write ID `'XYZI'`, content size $4 + N \times 4$, padding `0` [S1, unofficial]. Write count $N$ [S1, unofficial]. Write each particle's $(vx, vy, vz, index)$ as little-endian integers/byte [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct

def export_vox(particles, resolution, squared=False, f=None):
    if not particles:
        raise ValueError("No particles to export.")

    # 1. Calculate Bounding Box
    min_x = min_y = min_z = float('inf')
    max_x = max_y = max_z = float('-inf')
    for p in particles:
        min_x = min(min_x, p.x)
        max_x = max(max_x, p.x)
        min_y = min(min_y, p.y)
        max_y = max(max_y, p.y)
        min_z = min(min_z, p.z)
        max_z = max(max_z, p.z)

    # 2. Compute Grid Dimensions
    size_x = int(round((max_x - min_x) / resolution)) + 1
    size_y = int(round((max_y - min_y) / resolution)) + 1
    size_z = int(round((max_z - min_z) / resolution)) + 1

    # Clamp to 256
    size_x = min(size_x, 256)
    size_y = min(size_y, 256)
    size_z = min(size_z, 256)

    # 3. Write Header
    write_bytes(b'VOX ', f)
    write_u32_le(150, f)

    # 4. Prepare XYZI Data
    xyzis = []
    for p in particles:
        # Coordinate transformation: x, z, y [S2, unofficial]
        vx = int(round((p.x - min_x) / resolution))
        vz = int(round((p.z - min_z) / resolution))
        vy = int(round((p.y - min_y) / resolution))
        xyzis.append((vx, vy, vz, p.index))

    n_voxels = len(xyzis)

    # 5. Write MAIN Chunk
    main_children_size = 24 + 16 + n_voxels * 4
    
    write_bytes(b'MAIN', f)
    write_u32_le(main_children_size, f)

    # 6. Write SIZE Chunk
    write_bytes(b'SIZE', f)
    write_u32_le(12, f)
    write_u32_le(0, f) # padding
    write_u32_le(size_x, f)
    write_u32_le(size_y, f)
    write_u32_le(size_z, f)

    # 7. Write XYZI Chunk
    write_bytes(b'XYZI', f)
    write_u32_le(4 + n_voxels * 4, f)
    write_u32_le(0, f) # padding
    write_u32_le(n_voxels, f)
    for vx, vy, vz, idx in xyzis:
        write_i32_le(vx, f)
        write_i32_le(vy, f)
        write_i32_le(vz, f)
        write_u8(idx, f)

def write_bytes(data, f):
    f.write(data)

def write_u32_le(val, f):
    f.write(struct.pack('<I', val))

def write_i32_le(val, f):
    f.write(struct.pack('<i', val))

def write_u8(val, f):
    f.write(struct.pack('B', val))
```

**Edge Cases:**
- **Empty Input:** Bail out if no particles exist [S1, unofficial].
- **Grid Size Limit:** If calculated dimensions exceed 256, clamp to 256 [S1, unofficial].
- **Filename:** If no extension is provided, append a random integer and `.vox` [S2, unofficial].

## Subtopics

### VOX Export
Exports the voxel grid to the `.vox` format with specific handling for squared padding and coordinate transformation $(x, z, y)$ [S2, unofficial]. If squared, it loops over end dimensions, adding voxels within original bounds or `VOXEL_EMPTY` otherwise [S2, unofficial]. If not squared, it loops over `_numDivs` and adds voxels if `_grid[positionIndex]._value > VOXEL_FREE`, storing `_value - VOXEL_FREE` [S2, unofficial]. It handles filename generation by appending a random integer if no `.vox` extension exists [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of particles, for bounding box calculation and chunk writing [S1, unofficial].
- **Memory Complexity:** $O(N)$ to store particle data and the XYZI list [S1, unofficial].
- **Strengths:** Sparse representation is efficient for low-density scenes [S1, unofficial]. Simple chunk structure [S1, unofficial].
- **Limitations:** Limited to 256x256x256 per model [S1, unofficial]. No hierarchical compression (unlike binvox) [G].
- **When to use:** When exporting to MagicaVoxel for editing or rendering [S1, unofficial].
- **When not to use:** For very large, dense volumes where hierarchical storage is needed [G].

## Background
Originated from the MagicaVoxel software by Eric Haines [G]. The `.vox` format is a binary container used by the application [G]. The method described here implements the exporter for this format, often found in voxelization tools like `voxelizer-rs` and `VoxelFragmentML` [S1, S2, unofficial].

## Sources
[S1] voxelizer-rs, https://github.com/lhemerly/voxelizer-rs, fetched 2026-10-28 (unofficial)
[S2] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
