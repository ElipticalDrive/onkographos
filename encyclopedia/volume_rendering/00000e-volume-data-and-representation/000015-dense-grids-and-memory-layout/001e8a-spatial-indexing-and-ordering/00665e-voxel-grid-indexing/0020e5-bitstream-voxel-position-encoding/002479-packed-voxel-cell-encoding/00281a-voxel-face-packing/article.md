# Voxel Face Packing

Also called: Packed Voxel Cell Encoding with Face/Type Info

## Overview
Voxel Face Packing encodes a voxel’s local 3D position, material type, and face direction index into a single 32-bit unsigned integer [S1, unofficial]. It extends [Packed Voxel Cell Encoding](3281-packed-voxel-cell-encoding.md) by adding explicit semantic type and face direction fields to the coordinate data [S1, unofficial].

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
The 32-bit integer is laid out from most significant bit (bit 31) to least significant bit (bit 0) [S1, unofficial]:
- Bits 31–28 (4 bits): `x` (value $0..15$) [S1, unofficial].
- Bits 27–24 (4 bits): `y` (value $0..15$) [S1, unofficial].
- Bits 23–20 (4 bits): `z` (value $0..15$) [S1, unofficial].
- Bits 19–12 (8 bits): `type` (value $0..255$) [S1, unofficial].
- Bits 11–9 (3 bits): `direction` (value $0..5$) [S1, unofficial].
- Bits 8–0 (9 bits): Unused (reserved) [S1, unofficial].

**Packing Formula:**
The packed value $P$ is computed using bitwise shifts and logical OR [S1, unofficial]:
$$ P = (x \ll 28) \mid (y \ll 24) \mid (z \ll 20) \mid (type \ll 12) \mid (direction \ll 9) $$
*(Note: The source notes contain a conflicting code snippet using lower-bit shifts; the layout description above is used as the authoritative specification.)*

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
    """Packs voxel coordinates, type, and face direction into a single uint32."""
    if not (0 <= x <= 15): raise ValueError("x must be in range [0, 15]")
    if not (0 <= y <= 15): raise ValueError("y must be in range [0, 15]")
    if not (0 <= z <= 15): raise ValueError("z must be in range [0, 15]")
    if not (0 <= type_id <= 255): raise ValueError("type_id must be in range [0, 255]")
    if not (0 <= direction <= 5): raise ValueError("direction must be in range [0, 5]")
    
    # Align with the authoritative bit layout (bits 31-28 down to 11-9)
    packed = (x << 28) | (y << 24) | (z << 20) | (type_id << 12) | (direction << 9)
    return packed

def unpack_voxel_face(packed: int) -> dict:
    """Unpacks a 32-bit integer into its constituent fields."""
    x = (packed >> 28) & 0b1111
    y = (packed >> 24) & 0b1111
    z = (packed >> 20) & 0b1111
    type_id = (packed >> 12) & 0xFF
    direction = (packed >> 9) & 0b111
    
    return {'x': x, 'y': y, 'z': z, 'type': type_id, 'direction': direction}
```

**Edge Cases and Pitfalls:**
- The lower 9 bits (bits 8–0) are explicitly reserved and unused [S1, unofficial]. Implementers should zero these bits during packing to prevent undefined behavior in downstream consumers [G].
- The `direction` field uses 3 bits but only indices $0..5$ are valid; values $6$ and $7$ are undefined [S1, unofficial].
- Coordinates are limited to 4 bits ($0..15$), indicating this scheme is intended for local chunk coordinates rather than global world space [S1, unofficial].

## Subtopics

### [Packed Voxel Vertex Unpacking & Rendering](4805-packed-voxel-vertex-unpacking-rendering.md)
Extends the unpacking process to render voxel geometry efficiently by decoding material ID, face ID, ambient occlusion ID, and flip ID per vertex. It differs from standard voxel rendering by encoding multiple vertex attributes into a single 32-bit integer per vertex, reducing memory bandwidth and enabling efficient GPU-side geometry generation without transmitting individual vertex data.

## Operating characteristics
- Memory usage is exactly 32 bits (4 bytes) per packed voxel face hit [S1, unofficial].
- The representation is extremely compact, minimizing memory bandwidth for transmitting or storing voxel hit data, and fits within a single GPU register [S1, unofficial].
- It is restricted to local coordinates within a $16^3$ block, does not store global position or chunk ID, and supports only 6 face directions despite 3-bit capacity [S1, unofficial].
- It should be used when ray marching results require minimal overhead transfer between shader stages or to the CPU, and the voxel context is local to a known chunk [G].
- It should not be used for global coordinate storage or when more than 6 face directions are required [G].

## Background
Not given in the sources.

## Sources
[S1] andrewbloese-00/web_voxel_terrain, https://github.com/andrewbloese-00/web_voxel_terrain, fetched 2026-10-27 (unofficial)
