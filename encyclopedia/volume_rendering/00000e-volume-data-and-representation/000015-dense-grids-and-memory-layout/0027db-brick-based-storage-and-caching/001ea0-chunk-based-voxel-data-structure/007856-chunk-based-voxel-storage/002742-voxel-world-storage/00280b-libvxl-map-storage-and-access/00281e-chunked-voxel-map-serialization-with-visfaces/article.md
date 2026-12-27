# Chunked Voxel Map Serialization with Visfaces

Also called: Visface mask computation, libvxl_kv6_block serialization

## Overview
This method serializes a chunked voxel map into a compact file format by iterating through the spatial grid and computing a 6-bit visibility face mask (visfaces) for each block based on its immediate solid neighbors [S1, unofficial]. It differs from sibling span-based column encoding by explicitly tracking face visibility per block rather than compressing contiguous solid spans [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A `libvxl_map` structure containing geometry data, width, height, and depth dimensions [S1, unofficial].
- Output: A serialized file containing a stream of `libvxl_kv6_block` structures [S1, unofficial].

**Data Structures:**
The core output unit is `struct libvxl_kv6_block` [S1, unofficial]:
- `color`: `uint32_t`, masked to 24 bits (`0xFFFFFF`) [S1, unofficial].
- `z`: Extracted from the block's position key [S1, unofficial].
- `normal`: Fixed to `0` [S1, unofficial].
- `visfaces`: `uint8_t`, a 6-bit mask where bits correspond to neighbor directions:
  - Bit 0 (`0x01`): +x face.
  - Bit 1 (`0x02`): -x face.
  - Bit 2 (`0x04`): +y face.
  - Bit 3 (`0x08`): -y face.
  - Bit 4 (`0x10`): +z face.
  - Bit 5 (`0x20`): -z face [S1, unofficial].

**Steps:**
1. Iterate $y$ from $0$ to `map->height` and $x$ from $0$ to `map->width` [S1, unofficial].
2. Retrieve the chunk at position $(x, y)$ using `chunk_fposition(map, x, y)` [S1, unofficial].
3. Iterate through the blocks within the chunk [S1, unofficial].
4. Verify the block's x-coordinate matches the current loop variable $x$ using `key_getx(next->position) == x` [S1, unofficial].
5. Create a `libvxl_kv6_block` instance [S1, unofficial].
6. Mask the block's color to 24 bits [S1, unofficial].
7. Extract the $z$ coordinate using `key_getz` [S1, unofficial].
8. Set the `normal` field to $0$ [S1, unofficial].
9. Compute the `visfaces` mask by checking the 6 immediate neighbors (±x, ±y, ±z) using `libvxl_map_issolid` [S1, unofficial]. Bits are set for faces where the neighbor is not solid [G].
10. Write the block to the output file [S1, unofficial].
11. Increment $x$ offset, $xy$ offset, and chunk offset counters [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Kv6Block:
    def __init__(self):
        self.color = 0
        self.z = 0
        self.normal = 0
        self.visfaces = 0

def serialize_chunked_map(map, file):
    CHUNK_SIZE = 16
    def get_chunk_at(m, cx, cy):
        cx_idx = cx // CHUNK_SIZE
        cy_idx = cy // CHUNK_SIZE
        return m.chunks[cy_idx * m.chunk_width + cx_idx]

    def get_block_x(pos):
        return pos & 0xFF

    def get_block_z(pos):
        return (pos >> 16) & 0xFF

    def is_solid(m, x, y, z):
        if not (0 <= x < m.width and 0 <= y < m.height and 0 <= z < m.depth):
            return False
        byte_idx = (z * m.width + y) * m.width + x
        bit_idx = byte_idx % 8
        return (m.geometry[byte_idx] >> bit_idx) & 1

    xoffset = 0
    xyoffset = 0
    chunk_offsets = 0
    for y in range(map.height):
        for x in range(map.width):
            chunk = get_chunk_at(map, x, y)
            for block in chunk.blocks:
                if get_block_x(block.position) != x:
                    break
                chunk_offsets += 1
                kv6 = Kv6Block()
                kv6.color = block.color & 0xFFFFFF
                kv6.z = get_block_z(block.position)
                kv6.normal = 0
                mask = 0
                if not is_solid(map, x + 1, y, kv6.z): mask |= 0x01
                if not is_solid(map, x - 1, y, kv6.z): mask |= 0x02
                if not is_solid(map, x, y + 1, kv6.z): mask |= 0x04
                if not is_solid(map, x, y - 1, kv6.z): mask |= 0x08
                if not is_solid(map, x, y, kv6.z + 1): mask |= 0x10
                if not is_solid(map, x, y, kv6.z - 1): mask |= 0x20
                kv6.visfaces = mask
                file.write(bytes([kv6.color & 0xFF, (kv6.color >> 8) & 0xFF, (kv6.color >> 16) & 0xFF,
                                  kv6.z, kv6.normal, kv6.visfaces]))
                xoffset += 1
                xyoffset += 1
```

**Parameters:**
- `LIBVXL_CHUNK_SIZE`: 16 (internal chunk dimension) [S1, unofficial].

**Edge Cases:**
- The visfaces mask only tracks immediate 6-connected neighbors. Diagonal or non-adjacent occlusion is not computed [S1, unofficial].
- Boundary checks are required when accessing neighbors at $x=0$, $x=width$, etc., to avoid out-of-bounds memory access [G].

## Subtopics

### [Voxel Map Lookup](4226-voxel-map-lookup.md)
Retrieves the color of a voxel at a specific $(x, y, z)$ coordinate within a chunked voxel map. It solves the problem of efficient sparse voxel access by combining global geometry culling with binary search within sorted block arrays. It is distinguished from its sibling [Chunked Voxel Map Serialization with Visfaces](4201-chunked-voxel-map-serialization-with-visfaces.md) by its read-only access pattern and lack of visibility face computation, focusing instead on direct coordinate-to-color mapping.

## Operating characteristics
- **Memory Complexity:** Depends on the chunk size and map dimensions [S1, unofficial]. The geometry array size is calculated as `(map->width * map->height * map->depth + (sizeof(size_t) * 8 - 1)) / (sizeof(size_t) * 8) * sizeof(size_t)` [S1, unofficial].
- **Time Complexity:** Proportional to the number of blocks in the map, as each block is visited once during serialization [S1, unofficial].
- **Strengths and Limitations:** Provides fast face visibility culling for rendering but does not account for diagonal or distant occlusion [S1, unofficial].

## Background
This method is part of the `libvxl` library, an unofficial implementation for reading and writing `.vxl` maps used in the game 'Ace of Spades' (Voxel Space) [S1, unofficial].

## Sources
[S1] xtreme8000/libvxl, https://github.com/xtreme8000/libvxl, fetched 2026-10-28 (unofficial)
