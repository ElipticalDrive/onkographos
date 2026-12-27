# Block Render Data Structure & Instance Generation

Also called: BlockRenderData, Face Tint Mixing

## Overview
This method defines the data structure for a single block's face attributes and the factory methods to populate it [S1, unofficial]. It aggregates per-face texture IDs and color tints into a single `BlockRenderData` struct, enabling consistent attribute passing for mesh assembly [S1, unofficial]. It differs from sibling methods by embedding per-face tint and texture ID resolution directly into the block data creation step [S1, unofficial].

## How it works
**Inputs:**
- A mapping from texture names to integer IDs (`textureIDByName`) [S1, unofficial].
- Texture names and optional `Vector3` tints for each of the 6 directions (Back, Front, Top, Bottom, Left, Right) [S1, unofficial].
- A reference to the base geometry shape (`IShape`) [S1, unofficial].

**Outputs:**
- A `BlockRenderData` instance containing resolved texture IDs, tints, and the shape reference [S1, unofficial].

**Data Structures:**
The core data structure is `BlockRenderData`, a struct containing [S1, unofficial]:
- 6 integer fields for face texture IDs: `faceBack`, `faceFront`, `faceTop`, `faceBottom`, `faceLeft`, `faceRight` [S1, unofficial].
- 6 `Vector3` fields for face tints: `tintBack`, `tintFront`, `tintTop`, `tintBottom`, `tintLeft`, `tintRight` [S1, unofficial].
- 1 reference to the base shape: `shape` [S1, unofficial].

**Steps:**
1. **Texture ID Mapping:** Convert string-based texture names to integer IDs using the `textureIDByName` dictionary [S1, unofficial].
2. **Tint Initialization:** Default tints to white (`Vector3(1, 1, 1)`) if not explicitly provided [S1, unofficial].
3. **Face Tint Mixing:** Mix provided face tints with base block tints by element-wise multiplication, or replace base block tints entirely with provided face tints [S1, unofficial].
4. **Struct Construction:** Populate the `BlockRenderData` fields with the resolved texture IDs, final tints, and the shape reference [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __mul__(self, other):
        return Vector3(self.x * other.x, self.y * other.y, self.z * other.z)
    def __repr__(self):
        return f"Vector3({self.x}, {self.y}, {self.z})"

WHITE = Vector3(1, 1, 1)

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

def create_block_render_data(texture_name_map, face_back_name, face_front_name, face_top_name, face_bottom_name, face_left_name, face_right_name,
                             tint_back, tint_front, tint_top, tint_bottom, tint_left, tint_right, shape):
    # Step 1: Map texture names to IDs
    face_back = texture_name_map[face_back_name]
    face_front = texture_name_map[face_front_name]
    face_top = texture_name_map[face_top_name]
    face_bottom = texture_name_map[face_bottom_name]
    face_left = texture_name_map[face_left_name]
    face_right = texture_name_map[face_right_name]
    
    # Step 2: Handle Tints (Default to White if None)
    tint_back = tint_back if tint_back is not None else WHITE
    tint_front = tint_front if tint_front is not None else WHITE
    tint_top = tint_top if tint_top is not None else WHITE
    tint_bottom = tint_bottom if tint_bottom is not None else WHITE
    tint_left = tint_left if tint_left is not None else WHITE
    tint_right = tint_right if tint_right is not None else WHITE
    
    # Step 3: Apply Tints (Mix or Replace logic handled upstream; pass resolved tints directly)
    final_tint_back = tint_back
    final_tint_front = tint_front
    final_tint_top = tint_top
    final_tint_bottom = tint_bottom
    final_tint_left = tint_left
    final_tint_right = tint_right
    
    # Step 4: Return Struct
    return BlockRenderData(face_back, face_front, face_top, face_bottom, face_left, face_right,
                           final_tint_back, final_tint_front, final_tint_top, final_tint_bottom, final_tint_left, final_tint_right, shape)
```

**Parameters:**
- `textureIDByName`: Dictionary mapping texture names to integer IDs [S1, unofficial].
- `White`: Default tint vector `Vector3(1, 1, 1)` [S1, unofficial].

**Edge Cases:**
- **Missing Texture Names:** If a texture name is not in `textureIDByName`, a lookup error occurs [S1, unofficial].
- **Null Tints:** Tints default to white if not provided [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Defined by the `BlockRenderData` struct layout: 6 integer fields, 6 `Vector3` fields (each containing 3 components), and 1 object reference [S1, unofficial].
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
The implementation details are provided in the source repository [S1, unofficial]. Its specific usage context in rendering engines is not given in the sources.

## Sources
[S1] rarefushion/Cubic-Grid_Voxel_Renderer, https://github.com/rarefushion/Cubic-Grid_Voxel_Renderer, fetched 2026-10-27 (unofficial)
