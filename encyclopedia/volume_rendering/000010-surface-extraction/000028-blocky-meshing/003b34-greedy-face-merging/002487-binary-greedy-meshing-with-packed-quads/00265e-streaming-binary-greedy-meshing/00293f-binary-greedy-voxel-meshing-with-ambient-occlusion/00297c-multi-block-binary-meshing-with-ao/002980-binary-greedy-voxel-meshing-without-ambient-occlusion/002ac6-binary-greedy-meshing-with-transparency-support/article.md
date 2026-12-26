# Binary Greedy Meshing with Transparency Support

Also called: Binary Greedy Mesher with Transparency Support, NE/NETC Face Culling, Transparent Voxel Greedy Mesher

## Overview
Binary greedy meshing with transparency support extends standard binary greedy meshing to correctly render voxel chunks containing partially transparent blocks (e.g., glass) and opaque blocks with internal gaps (e.g., doors) [S1, unofficial]. It solves the problem of over-culling faces that are visible through transparent voxels by generating face masks that include transparent voxels adjacent to solid ones, ensuring correct visibility while maintaining minimal face count [S1, unofficial]. Unlike its sibling [Binary Greedy Voxel Meshing without Ambient Occlusion](4536-binary-greedy-voxel-meshing-without-ambient-occlusion.md), which treats all non-air blocks as opaque for culling purposes, this method distinguishes between solid and transparent states to preserve necessary geometry for rendering pipelines that respect depth testing [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- A chunk of voxel data where each voxel contains a `BlockData` structure with `is_solid()` and `is_transparent()` predicates [S1, unofficial].
- An optional `opaque_faces_bitset` field in `BlockData`, defined as a `u8` bitmask where bits 0–5 indicate if the corresponding face (up, down, left, right, front, back) is opaque [S1, unofficial].
- `CHUNK_SIZE_P`, defined as the dimension of the chunk grid plus padding [S1, unofficial].
- `CHUNK_SIZE`, used for padding boundary limits [S1, unofficial].

**Outputs:**
- Face masks (`col_face_masks` or `face_cols`) that determine which voxel positions contribute to mesh vertices for each of the 6 face directions [S1, unofficial].
- Mesh vertices generated from these masks, mapped to local voxel coordinates [S1, unofficial].

### Data Structures
The algorithm relies on 64-bit integer bitmasks to represent voxel occupancy along each axis [S1, unofficial]. The layout assumes a chunk size of 64 or less per axis to fit within a `u64` [S1, unofficial].

1. **`axis_cols`**: `[[[u64; CHUNK_SIZE_P]; CHUNK_SIZE_P]; 3]` stores bitmasks for all solid voxels [S1, unofficial]. Index `[axis][coord1][coord2]` contains a `u64` where the bit at position `coord3` is set if the voxel at `(coord1, coord2, coord3)` is solid [S1, unofficial]. Axis 0 (X): `axis_cols[0][z][x]` has bit `y` set [S1, unofficial]. Axis 1 (Y): `axis_cols[1][y][z]` has bit `x` set [S1, unofficial]. Axis 2 (Z): `axis_cols[2][y][x]` has bit `z` set [S1, unofficial].
2. **`axis_cols_opaque`**: `[[[u64; CHUNK_SIZE_P]; CHUNK_SIZE_P]; 3]` stores bitmasks for solid AND non-transparent voxels [S1, unofficial]. Layout identical to `axis_cols`, but bits are only set if the voxel is solid and `is_transparent()` is false [S1, unofficial].
3. **`col_face_masks`**: `[[[u64; CHUNK_SIZE_P]; CHUNK_SIZE_P]; 6]` stores the final culling masks for mesh generation [S1, unofficial]. Index `2 * axis + 0` corresponds to the descending face mask [S1, unofficial]. Index `2 * axis + 1` corresponds to the ascending face mask [S1, unofficial].
4. **`face_cols`** (Optional, for per-face transparency): `[[[u64; CHUNK_SIZE_P]; CHUNK_SIZE_P]; 6]` stores bitmasks for solid voxels, indexed by specific face direction (0–5) rather than axis [S1, unofficial].
5. **`face_cols_opaque`** (Optional, for per-face transparency): `[[[u64; CHUNK_SIZE_P]; CHUNK_SIZE_P]; 6]` stores bitmasks for solid and opaque voxels, indexed by specific face direction [S1, unofficial].

### Steps
1. Initialize `axis_cols`, `axis_cols_opaque`, `col_face_masks`, `face_cols`, and `face_cols_opaque` to zero [S1, unofficial].
2. Iterate over every voxel `(x, y, z)` in the chunk [S1, unofficial]. For each voxel with `BlockData b`:
   - If `b.is_solid()` is true, set the corresponding bit in `axis_cols` for all three axes [S1, unofficial].
   - If `b.is_solid()` and `not b.is_transparent()` is true, set the corresponding bit in `axis_cols_opaque` for all three axes [S1, unofficial].
   - If using per-face transparency, set bits in `face_cols` for all 6 faces, and use `opaque_faces_bitset` to conditionally set bits in `face_cols_opaque` [S1, unofficial].
3. Iterate over each `axis` in `0..3`, and coordinates `z`, `x` in `0..CHUNK_SIZE_P` [S1, unofficial].
   - Retrieve the solid column mask: `col = axis_cols[axis][z][x]` [S1, unofficial].
   - Compute the opaque column mask: `col_opaque = col & axis_cols_opaque[axis][z][x]` [S1, unofficial].
   - Compute solid face masks using bitwise shifts to detect transitions from solid to air: `solid_descending = col & ~(col << 1)` and `solid_ascending = col & ~(col >> 1)` [S1, unofficial].
   - Compute opaque face masks: `opaque_descending = col_opaque & ~(col_opaque << 1)` and `opaque_ascending = col_opaque & ~(col_opaque >> 1)` [S1, unofficial].
   - Combine masks to allow faces where either a solid-to-air transition occurs OR an opaque-to-air transition occurs: `col_face_masks[2 * axis + 0][z][x] = solid_descending | opaque_descending` and `col_face_masks[2 * axis + 1][z][x] = solid_ascending | opaque_ascending` [S1, unofficial].
4. Iterate over the face masks to generate vertices [S1, unofficial]. For each `axis` in `0..3`, and coordinates `z`, `x` in `0..CHUNK_SIZE_P`:
   - Retrieve the mask: `col = col_face_masks[axis][z + 1][x + 1]` [S1, unofficial].
   - Remove padding bits: shift right by 1 to remove right padding, and AND with the inverse of `1 << CHUNK_SIZE` to remove left padding [S1, unofficial].
   - While `col != 0`, extract the axial coordinate using trailing zeros, clear the least significant bit, map to voxel position, and generate mesh geometry [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_face_masks(chunk, CHUNK_SIZE, CHUNK_SIZE_P):
    # Initialize arrays
    axis_cols = [[[0] * CHUNK_SIZE_P for _ in range(CHUNK_SIZE_P)] for _ in range(3)]
    axis_cols_opaque = [[[0] * CHUNK_SIZE_P for _ in range(CHUNK_SIZE_P)] for _ in range(3)]
    col_face_masks = [[[0] * CHUNK_SIZE_P for _ in range(CHUNK_SIZE_P)] for _ in range(6)]

    # Populate column masks
    for x in range(CHUNK_SIZE):
        for y in range(CHUNK_SIZE):
            for z in range(CHUNK_SIZE):
                b = chunk[x, y, z]
                if not b.is_solid():
                    continue
                # Set solid bits
                axis_cols[0][z][x] |= 1 << y
                axis_cols[1][y][z] |= 1 << x
                axis_cols[2][y][x] |= 1 << z
                # Set opaque bits
                if not b.is_transparent():
                    axis_cols_opaque[0][z][x] |= 1 << y
                    axis_cols_opaque[1][y][z] |= 1 << x
                    axis_cols_opaque[2][y][x] |= 1 << z

    # Compute face masks
    for axis in range(3):
        for z in range(CHUNK_SIZE_P):
            for x in range(CHUNK_SIZE_P):
                col = axis_cols[axis][z][x]
                col_opaque = col & axis_cols_opaque[axis][z][x]
                solid_descending = col & ~(col << 1)
                solid_ascending = col & ~(col >> 1)
                opaque_descending = col_opaque & ~(col_opaque << 1)
                opaque_ascending = col_opaque & ~(col_opaque >> 1)
                col_face_masks[2 * axis + 0][z][x] = solid_descending | opaque_descending
                col_face_masks[2 * axis + 1][z][x] = solid_ascending | opaque_ascending

    return col_face_masks

def generate_mesh_vertices(col_face_masks, CHUNK_SIZE, CHUNK_SIZE_P):
    vertices = []
    for axis in range(3):
        for z in range(CHUNK_SIZE_P):
            for x in range(CHUNK_SIZE_P):
                col = col_face_masks[axis][z + 1][x + 1]
                col >>= 1
                col &= ~(1 << CHUNK_SIZE)
                while col != 0:
                    y = (col & -col).bit_length() - 1  # [G] Python equivalent of trailing_zeros()
                    col &= col - 1
                    if axis in (0, 1):
                        voxel_pos = (x, y, z)
                    elif axis in (2, 3):
                        voxel_pos = (y, z, x)
                    else:
                        voxel_pos = (x, z, y)
                    # Generate mesh geometry for the face at voxel_pos [S1, unofficial]
                    # Block type matching and AO culling are handled externally [G]
                    vertices.append(voxel_pos)
    return vertices
```

### Parameters
- `CHUNK_SIZE_P`: The dimension of the chunk grid plus padding, used for array dimensions [S1, unofficial].
- `opaque_faces_bitset`: A `u8` bitmask in the block definition where each bit (0–5) indicates if the corresponding face (up, down, left, right, front, back) is opaque [S1, unofficial].
- `CHUNK_SIZE`: Used for padding boundary limits [S1, unofficial].

### Edge Cases and Pitfalls
- Padding bits must be removed from the column mask before processing to avoid invalid voxel positions [S1, unofficial]. Right padding is removed by shifting right by 1, and left padding by ANDing with the inverse of `1 << CHUNK_SIZE` [S1, unofficial].
- Transparency ordering must be respected in the rendering pipeline (e.g., via depth testing) to correctly render transparent faces generated by this method [S1, unofficial].
- Greedy meshing typically requires adjacent faces to have the same block type and ambient occlusion settings to be merged [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(V)$ for the population phase where $V$ is the number of voxels in the chunk [S1, unofficial]. The mask generation is $O(C_P^2)$ where $C_P$ is the padded dimension, due to the 2D iteration over axes [S1, unofficial].
- **Memory Complexity**: $O(C_P^2)$ for the bitmasks [S1, unofficial]. Specifically, $3 \times C_P^2 \times 8$ bytes for `axis_cols` and `axis_cols_opaque`, and $6 \times C_P^2 \times 8$ bytes for `col_face_masks` [S1, unofficial].
- **Strengths**: Significantly reduces over-culling in scenes with transparent blocks compared to standard binary greedy meshing [S1, unofficial]. Maintains the performance benefits of bit-parallel operations [S1, unofficial].
- **Limitations**: Requires a rendering pipeline that supports transparency sorting [S1, unofficial].
- **When to use**: When rendering voxel worlds with glass, water, or other transparent materials where standard greedy meshing would incorrectly hide visible faces behind transparent blocks [S1, unofficial].

## Background
This method was developed as an extension to binary greedy meshing to address the limitations of treating all non-air blocks as opaque for culling purposes [S1, unofficial]. It was discussed in the context of the `binary_greedy_mesher_demo` repository, aiming to support transparent voxel textures like glass and opaque blocks with gaps like doors [S1, unofficial]. The technique leverages bitwise operations to efficiently compute face masks that account for transparency, ensuring minimal face count while preserving visual correctness [S1, unofficial].

## Sources
[S1] Supporting Transparent Voxel Textures, https://github.com/TanTanDev/binary_greedy_mesher_demo/issues/5, fetched 2026-10-27 (unofficial)
