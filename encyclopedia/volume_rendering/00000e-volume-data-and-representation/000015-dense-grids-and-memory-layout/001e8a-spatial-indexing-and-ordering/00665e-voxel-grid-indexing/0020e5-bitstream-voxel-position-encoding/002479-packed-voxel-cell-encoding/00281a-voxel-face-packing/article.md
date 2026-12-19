# Voxel Face Packing

Also called: Packed Voxel Cell Encoding with Face/Type Info

## Overview
Voxel Face Packing is a bit-packing scheme that encodes a voxel’s local 3D position, its material type, and the specific face direction of a ray-voxel intersection into a single 32-bit unsigned integer [S1, unofficial]. It builds on [Packed Voxel Cell Encoding](3281-packed-voxel-cell-encoding.md) by extending the coordinate and axis data with explicit type and face direction fields, allowing the ray marcher to return not just the hit voxel, but also its semantic type and the exact surface normal direction in a compact format [S1, unofficial].

## How it works
**Inputs:**
- `x`: Local x-coordinate of the voxel center, integer in range $[0, 15]$ [S1, unofficial].
- `y`: Local y-coordinate of the voxel center, integer in range $[0, 15]$ [S1, unofficial].
- `z`: Local z-coordinate of the voxel center, integer in range $[0, 15]$ [S1, unofficial].
- `type`: Voxel type identifier, integer in range $[0, 255]$ [S1, unofficial].
- `direction`: Face direction index, integer in range $[0, 5]$ [S1, unofficial].

**Output:**
- A single 32-bit unsigned integer (`uint32_t`) [S1, unofficial].

**Data Structure (Bit Layout):**
The 32-bit integer is laid out as follows, from most significant bit (bit 31) to least significant bit (bit 0) [S1, unofficial]:
- Bits 31–28 (4 bits): `x` (value $0..15$) [S1, unofficial].
- Bits 27–24 (4 bits): `y` (value $0..15$) [S1, unofficial].
- Bits 23–20 (4 bits): `z` (value $0..15$) [S1, unofficial].
- Bits 19–12 (8 bits): `type` (value $0..255$) [S1, unofficial].
- Bits 11–9 (3 bits): `direction` (value $0..5$) [S1, unofficial].
- Bits 8–0 (9 bits): Unused (reserved) [S1, unofficial].

**Packing Formula:**
The packed value $P$ is computed using bitwise shifts and logical OR [S1, unofficial]:
$$ P = (x \ll 28) \mid (y \ll 24) \mid (z \ll 20) \mid (type \ll 12) \mid (direction \ll 9) $$

**Unpacking Formula:**
Given a packed value $P$, the fields are recovered by shifting right and masking [S1, unofficial]:
- $x = (P \gg 28) \ \& \ 0b1111$
- $y = (P \gg 24) \ \& \ 0b1111$
- $z = (P \gg 20) \ \& \ 0b1111$
- $type = (P \gg 12) \ \& \ 0xFF$
- $direction = (P \gg 9) \ \& \ 0b111$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pack_voxel_face(x: int, y: int, z: int, type_id: int, direction: int) -> int:
    """
    Packs voxel coordinates, type, and face direction into a single uint32.
    
    Args:
        x: Local x coordinate [0..15]
        y: Local y coordinate [0..15]
        z: Local z coordinate [0..15]
        type_id: Voxel type identifier [0..255]
        direction: Face direction index [0..5]
        
    Returns:
        Packed 32-bit integer
    """
    if not (0 <= x <= 15):
        raise ValueError("x must be in range [0, 15]")
    if not (0 <= y <= 15):
        raise ValueError("y must be in range [0, 15]")
    if not (0 <= z <= 15):
        raise ValueError("z must be in range [0, 15]")
    if not (0 <= type_id <= 255):
        raise ValueError("type_id must be in range [0, 255]")
    if not (0 <= direction <= 7):
        raise ValueError("direction must be in range [0, 7]")
        
    # Pack using bitwise shifts and OR, aligning with the explicit bit layout
    packed = (x << 28) | (y << 24) | (z << 20) | (type_id << 12) | (direction << 9)
    return packed

def unpack_voxel_face(packed: int) -> dict:
    """
    Unpacks a 32-bit integer into its constituent fields.
    
    Args:
        packed: Packed 32-bit integer
        
    Returns:
        Dictionary with keys 'x', 'y', 'z', 'type', 'direction'
    """
    x = (packed >> 28) & 0b1111
    y = (packed >> 24) & 0b1111
    z = (packed >> 20) & 0b1111
    type_id = (packed >> 12) & 0xFF
    direction = (packed >> 9) & 0b111
    
    return {
        'x': x,
        'y': y,
        'z': z,
        'type': type_id,
        'direction': direction
    }
```

**Edge Cases and Pitfalls:**
- The lower 9 bits (bits 8–0) are unused [S1, unofficial]. Implementers should ensure these bits are zeroed during packing to avoid ambiguity, though they are ignored during unpacking [S1, unofficial].
- The `direction` field uses only 3 bits, supporting up to 8 directions, but only indices $0..5$ are defined [S1, unofficial]. Values $6$ and $7$ are invalid for face directions [S1, unofficial].
- Coordinate ranges are limited to 4 bits ($0..15$) [S1, unofficial]. This implies the packing is designed for local coordinates within a small block or chunk (e.g., a $16 \times 16 \times 16$ voxel chunk), not global world coordinates [S1, unofficial]. Global coordinates must be decomposed into chunk ID and local coordinates before packing [G].

## Subtopics

### [Packed Voxel Vertex Unpacking & Rendering](4805-packed-voxel-vertex-unpacking-rendering.md)
Extends the unpacking process to render voxel geometry efficiently by decoding material ID, face ID, ambient occlusion ID, and flip ID per vertex. It differs from standard voxel rendering by encoding multiple vertex attributes into a single 32-bit integer per vertex, reducing memory bandwidth and enabling efficient GPU-side geometry generation without transmitting individual vertex data.

## Operating characteristics
- **Time Complexity:** Packing and unpacking are $O(1)$ bitwise operations [S1, unofficial].
- **Memory Complexity:** Uses exactly 32 bits (4 bytes) per voxel face hit [S1, unofficial].
- **Strengths:** Extremely compact representation; allows transmitting or storing voxel hit data with minimal bandwidth; enables efficient GPU-based processing where register space is limited [S1, unofficial].
- **Limitations:** Limited to local coordinates within a $16^3$ block; does not store global position or chunk ID; only supports 6 face directions (though 3 bits allow 8) [S1, unofficial].
- **When to use:** When ray marching results need to be passed between shader stages or to the CPU with minimal overhead, and the voxel context is local to a known chunk [G].
- **When not to use:** For global coordinate storage or when more than 6 face directions are needed [G].

## Background
This method is described in the context of web-based voxel terrain rendering, specifically in the `web_voxel_terrain` repository [S1, unofficial]. It is an adaptation of packed voxel cell encoding techniques to include semantic type and face direction information for efficient rendering and collision detection [S1, unofficial].

## Sources
[S1] andrewbloese-00/web_voxel_terrain, https://github.com/andrewbloese-00/web_voxel_terrain, fetched 2026-10-27 (unofficial)
