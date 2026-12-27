# Instance Data Layout
Also called: ShapeInstance Struct Layout
## Overview
Instance Data Layout is a tightly packed data structure used to pass instance-specific metadata (position, texture, tint, shape ID, orientation) to the GPU for instanced rendering of voxel shapes [S1, unofficial]. It solves the problem of efficiently transferring per-instance attributes for dense grid rendering by minimizing padding and enabling direct memory mapping [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: A collection of voxel instances, each defined by position, texture ID, shape type, rotation, and tint color [S1, unofficial].
- Output: A contiguous buffer of serialized `ShapeInstance` structs [S1, unofficial].

**Data Structures:**
The core structure is `ShapeInstance`, defined with explicit layout and 1-byte packing to minimize memory footprint [S1, unofficial].

| Field | Type | Size | Offset | Description |
|-------|------|------|--------|-------------|
| `position` | `Vector3` (float[3]) | 12 bytes | 0 | World-space position of the instance. |
| `texture` | `int` | 4 bytes | 12 | Index into the texture array. |
| `shape` | `ushort` | 2 bytes | 16 | Unique shape identifier. |
| `rotation` | `ushort` | 2 bytes | 18 | Rotation encoding. |
| `tint` | `Vector3` (float[3]) | 12 bytes | 20 | Color tint applied to the instance. |

**Total Size:** 32 bytes [S1, unofficial].

**Rotation Encoding:**
The `rotation` field encodes orientation using a specific formula [S1, unofficial]:
$$ \text{rotation} = (\text{up} \times 4) + \text{forward} $$
Where:
- `up` is a `Direction` enum value representing the primary axis direction [S1, unofficial].
- `forward` is an integer in the range [0, 3] representing clockwise rotation perpendicular to the `up` axis [S1, unofficial].

**Shader Combination:**
In shader code, the `shape` and `rotation` fields are combined into a single `uint` to reduce texture lookups or simplify indexing [S1, unofficial].

**Pitfalls:**
- The `shape` field is truncated to `ushort` (2 bytes), limiting the number of unique shapes to 65,535 [S1, unofficial].
- The constructor may accept an `int` for shape, but storage truncation occurs, potentially causing data loss if values exceed 65,535 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct

class ShapeInstance:
    def __init__(self, position, texture, shape, rotation, tint):
        self.position = position  # Vector3, 12 bytes, offset 0
        self.texture = texture    # int, 4 bytes, offset 12
        self.shape = shape        # ushort, 2 bytes, offset 16
        self.rotation = rotation  # ushort, 2 bytes, offset 18
        self.tint = tint          # Vector3, 12 bytes, offset 20

    def pack(self):
        """Pack the struct into a 32-byte byte array using explicit 1-byte packing."""
        # Format: 3 floats (position), 1 int (texture), 1 ushort (shape), 1 ushort (rotation), 3 floats (tint)
        # Little-endian, no padding, matches LayoutKind.Explicit, Pack = 1 [S1, unofficial].
        return struct.pack('<3fIHH3f',
                           self.position.x, self.position.y, self.position.z,
                           self.texture,
                           self.shape,
                           self.rotation,
                           self.tint.x, self.tint.y, self.tint.z)

    @staticmethod
    def encode_rotation(up, forward):
        """Encode rotation as per source specification: (int)up * 4 + forward [S1, unofficial]."""
        # Assumes up converts to integer value [G].
        return (int(up) * 4) + forward
```
## Subtopics

### [Packed mesh data layout](16303-packed-mesh-data-layout.md)
Packed mesh data layout is a method for storing mesh and square (quad) data in tightly packed GPU buffers to minimize memory bandwidth usage and simplify compute shader access. It builds on [Instance Data Layout](3992-instance-data-layout.md) by organizing instance-specific geometry into fixed-size records and separate contiguous arrays, enabling efficient indirect rendering and frustum culling.

### ShapeInfo Data Layout
`ShapeInfo` is a struct containing detailed geometric parameters for various voxel shapes [S2, unofficial]. It includes: `position` (Vector3), `shape` (int), `color` (Vector3), `sphereRadius` (float), `boxDimensions` (Vector3), `roundBoxDimensions` (Vector3), `roundBoxFactor` (float), `torusOuterRadius` (float), `torusInnerRadius` (float), `coneHeight` (float), `coneRatio` (Vector2) [S2, unofficial]. Fields are packed in declaration order [S2, unofficial]. Total size is 80 bytes: 19 floats (76 bytes) + 1 int (4 bytes) [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Memory: Fixed 32 bytes per instance for `ShapeInstance` [S1, unofficial].
- Time: O(1) per instance for packing/unpacking [G].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Not given in the sources.

**Strengths and Limitations:**
- Strengths: Minimal memory footprint, explicit control over layout, efficient GPU access [S1, unofficial].
- Limitations: Shape ID limited to 65,535 due to `ushort` truncation [S1, unofficial].

**When to use it:**
- Use for dense voxel rendering where instance data is large and bandwidth is a concern [S1, unofficial].

**When not to use it:**
- Not given in the sources.
## Background
Not given in the sources.
## Sources
[S1] rarefushion/Cubic-Grid_Voxel_Renderer, https://github.com/rarefushion/Cubic-Grid_Voxel_Renderer, fetched 2026-10-27 (unofficial)
[S2] Kobakat/VolumetricRayCasting, https://github.com/Kobakat/VolumetricRayCasting, fetched 2026-10-26 (unofficial)
