# Block Render Data Structure & Instance Generation

Also called: BlockRenderData, Face Tint Mixing

## Overview
This method defines the `BlockRenderData` structure and the generation process for assembling voxel face attributes into renderable instances [S1, unofficial]. It packs per-face texture IDs and color tints into a single struct, enabling fine-grained material control per voxel face [S1, unofficial]. It builds on [Mesh Assembly and Data Structure](6268-mesh-assembly-and-data-structure.md) by handling the final attribute packing before GPU submission [G].

## How it works
**Inputs:**
- A mapping from texture names to integer IDs (`textureIDByName`) [S1, unofficial].
- Per-face texture names for each of the six directions (Back, Front, Top, Bottom, Left, Right) [S1, unofficial].
- Per-face tint colors (optional, defaulting to white) [S1, unofficial].
- An `IShape` reference defining the geometric primitive [S1, unofficial].

**Outputs:**
- A `BlockRenderData` instance containing the resolved texture IDs, tints, and shape reference [S1, unofficial].

**Data Structures:**
The `BlockRenderData` struct contains six `int` fields for face texture IDs (`faceBack`, `faceFront`, `faceTop`, `faceBottom`, `faceLeft`, `faceRight`), six `Vector3` fields for face tints (`tintBack`, `tintFront`, `tintTop`, `tintBottom`, `tintLeft`, `tintRight`), and one `IShape` reference (`shape`) [S1, unofficial].

**Steps:**
1. **Texture ID Mapping:** For each of the six face directions, fetch the corresponding texture ID from the name-to-ID mapping [S1, unofficial].
2. **Tint Collection:** Collect the tint color for each face, defaulting to white (`Vector3(1, 1, 1)`) if not explicitly provided [S1, unofficial].
3. **Face Tint Mixing:** Mix the provided face tints with base block tints using element-wise multiplication before instance generation, or replace the base block tints entirely with the provided face tints [S1, unofficial].
4. **Instance Generation:** Construct a `BlockRenderData` instance for each voxel, populating the six texture IDs, six tints, and the associated `IShape` reference [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def __mul__(self, other):
        return Vector3(self.x * other.x, self.y * other.y, self.z * other.z)

class BlockRenderData:
    def __init__(self, face_back, face_front, face_top, face_bottom, face_left, face_right,
                 tint_back, tint_front, tint_top, tint_bottom, tint_left, tint_right, shape):
        self.face_back = face_back
        self.face_front = face_front
        self.face_top = face_top
        self.face_bottom = face_bottom
        self.face_left = face_left
        self.face_right = face_right
        self.tint_back = tint_back
        self.tint_front = tint_front
        self.tint_top = tint_top
        self.tint_bottom = tint_bottom
        self.tint_left = tint_left
        self.tint_right = tint_right
        self.shape = shape

def generate_block_data(texture_name_to_id, face_texture_names, face_tints, shape):
    WHITE = Vector3(1.0, 1.0, 1.0)
    directions = ['Back', 'Front', 'Top', 'Bottom', 'Left', 'Right']
    texture_ids = []
    tints = []

    for direction in directions:
        tex_name = face_texture_names.get(direction)
        texture_ids.append(texture_name_to_id[tex_name] if tex_name is not None else 0)
        tint = face_tints.get(direction, WHITE)
        tints.append(tint)

    return BlockRenderData(
        texture_ids[0], texture_ids[1], texture_ids[2],
        texture_ids[3], texture_ids[4], texture_ids[5],
        tints[0], tints[1], tints[2],
        tints[3], tints[4], tints[5],
        shape
    )
```

**Parameters:**
- Default tint is white (`Vector3(1, 1, 1)`) [S1, unofficial].
- Mixing defaults to element-wise multiplication, with an alternative mode for direct replacement [S1, unofficial].

**Edge Cases:**
- Missing texture names default to ID `0` [G].
- Missing face tints default to white [S1, unofficial].

## Operating characteristics
Time and memory complexity, measured performance, strengths, limitations, and usage guidelines are not given in the sources [S1, unofficial].

## Background
Origin and development history are not given in the sources [S1, unofficial].

## Sources
[S1] rarefushion/Cubic-Grid_Voxel_Renderer, https://github.com/rarefushion/Cubic-Grid_Voxel_Renderer, fetched 2026-10-27 (unofficial)
