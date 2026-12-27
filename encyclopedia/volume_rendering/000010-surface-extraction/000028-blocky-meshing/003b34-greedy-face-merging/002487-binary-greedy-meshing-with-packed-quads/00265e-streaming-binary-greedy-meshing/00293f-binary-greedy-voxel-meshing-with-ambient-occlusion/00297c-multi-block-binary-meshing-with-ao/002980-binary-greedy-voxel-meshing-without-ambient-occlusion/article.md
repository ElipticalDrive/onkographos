# Binary Greedy Voxel Meshing without Ambient Occlusion

Also called: Binary Greedy Meshing, No-AO Binary Meshing

## Overview
This method generates mesh vertices for a specific face direction in a voxel chunk by iterating over block types and axes, explicitly excluding ambient occlusion (AO) data from the meshing process [S1, unofficial]. It builds on [Multi-Block Binary Meshing with AO](4534-multi-block-binary-meshing-with-ao.md) by treating all non-air blocks uniformly for culling purposes and passing `ao=0` to the vertex generator [S1, unofficial]. Unlike [Minecraft-style Voxel Meshing with AO and Flip](4825-minecraft-style-voxel-meshing-with-ao-and-flip.md), it relies solely on binary occupancy to determine face visibility [S1, unofficial].

## How it works
**Inputs:**
- A voxel chunk or LOD structure containing block types [S1, unofficial].
- A specific face direction [S1, unofficial].
- An axis of iteration [S1, unofficial].
- A list of `MESHABLE_BLOCK_TYPES` [S1, unofficial].

**Outputs:**
- A vector of mesh vertices [S1, unofficial].

**Data Structures:**
- `x_data`: A fixed-size array of 32 `u32` values (`[u32; 32]`), representing a binary bitmap of the voxel slice along the current axis [S1, unofficial]. Each bit corresponds to a voxel's occupancy (1 for solid, 0 for air) [S1, unofficial].
- `GreedyQuad`: A structure containing `x`, `y`, `w` (width), and `h` (height) of the merged quad [S1, unofficial].

**Steps:**
1. Initialize an empty `vertices` vector [S1, unofficial].
2. Create a bitmap of voxels for blocks of a specific scale [S2, unofficial].
3. Iterate over each axis from 0 to `size` [S1, unofficial].
4. Iterate over each block type in `MESHABLE_BLOCK_TYPES` [S1, unofficial].
5. Initialize `x_data` as `[0; 32]` [S1, unofficial].
6. Populate `x_data` based on the occupancy of the current block type in the voxel slice [S1, unofficial].
7. Call `greedy_mesh_binary_plane(x_data, lod.size())` to get quads [S1, unofficial].
8. For each quad, call `append_vertices` with `vertices`, `face_dir`, `axis`, `lod`, `ao=0`, and `block_type=0` [S1, unofficial].
9. Return the `vertices` vector [S1, unofficial].

**Formulas:**
- Quad mask generation: $mask = ((1 \ll h) - 1) \ll y$ for $h < 32$, else $mask = 0xFFFFFFFF$ [S1, unofficial].
- Horizontal expansion check: $next\_row\_h = (data[row + w] \gg y) \ \& \ h\_as\_mask$ [S1, unofficial].
- Bit consumption: $data[row + w] = data[row + w] \ \& \ \sim mask$ [S1, unofficial].

**Parameters:**
- `ao`: Always set to 0 [S1, unofficial].
- `block_type`: Passed as 0 to `append_vertices` in the basic loop [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Empty Slices:** If `data[row]` is 0, the loop must skip to avoid infinite iteration [S1, unofficial].
- **Precision:** The use of `u32` limits the slice size to 32 voxels per axis in the basic `x_data` array [S1, unofficial].
- **AO Ignorance:** Since AO is not calculated, vertices will not have lighting information [S1, unofficial].
- **Loop Termination:** The algorithm must advance the `y` coordinate by `h` after processing a block of ones to prevent infinite loops on consecutive solid voxels [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def binary_greedy_meshing_no_ao(lod, face_dir, axis, meshable_block_types):
    vertices = []
    for axis_idx in range(axis):
        for block_type in meshable_block_types:
            x_data = [0] * 32
            # [G] Standard voxel sampling: iterate through voxels in the slice for the given block_type,
            # setting bit i to 1 if voxel i matches block_type, else 0.
            quads = greedy_mesh_binary_plane(x_data, lod.size())
            for quad in quads:
                append_vertices(vertices, face_dir, axis_idx, lod, ao=0, block_type=0, quad=quad)
    return vertices

def greedy_mesh_binary_plane(data: list[int], lod_size: int) -> list[dict]:
    greedy_quads = []
    for row in range(min(lod_size, len(data))):
        y = 0
        while y < lod_size:
            val = data[row] >> y
            if val == 0:
                y = lod_size
                continue
            # Count trailing zeros
            tz = (val & -val).bit_length() - 1
            y += tz
            if y >= lod_size:
                continue
            # Count trailing ones
            ones_val = val >> tz
            h = 0
            while (ones_val >> h) & 1:
                h += 1
            # Create mask of h ones
            if h >= 32:
                h_as_mask = 0xFFFFFFFF
            else:
                h_as_mask = (1 << h) - 1
            mask = h_as_mask << y
            w = 1
            while row + w < lod_size:
                next_row_h = (data[row + w] >> y) & h_as_mask
                if next_row_h != h_as_mask:
                    break
                data[row + w] &= ~mask
                w += 1
            greedy_quads.append({"x": row, "y": y, "w": w, "h": h})
            y += h  # Fixed: advance y to prevent infinite loop
    return greedy_quads
```

## Subtopics

### [Binary Greedy Meshing with Transparency Support](4839-binary-greedy-meshing-with-transparency-support.md)
Binary greedy meshing with transparency support extends standard binary greedy meshing to correctly render voxel chunks containing partially transparent blocks (e.g., glass) and opaque blocks with internal gaps (e.g., doors). It solves the problem of over-culling faces that are visible through transparent voxels by generating face masks that include transparent voxels adjacent to solid ones, ensuring correct visibility while maintaining minimal face count. Unlike its sibling [Binary Greedy Voxel Meshing without Ambient Occlusion](4536-binary-greedy-voxel-meshing-without-ambient-occlusion.md), which treats all non-air blocks as opaque for culling purposes, this method distinguishes between solid and transparent states to preserve necessary geometry for rendering pipelines that respect depth testing.

### Greedy Mesh Array Generation
A higher-level function that orchestrates greedy meshing by first generating occupancy masks and then calling the greedy mesh array generator [S3, unofficial].
- **Steps:**
    1. Initialize an `OccupancyDataBuilder` [S3, unofficial].
    2. Generate occupancy masks using `mesh::generate_occupancy_masks` with the interner, builder, root ID, max depth, and zero offset [S3, unofficial].
    3. Build the occupancy data from the builder [S3, unofficial].
    4. Generate the greedy mesh arrays using `mesh::generate_greedy_mesh_arrays` with the occupancy data, mesh data, max depth, offset, and voxel size [S3, unofficial].
- **Parameters:**
    - `interner`: A reference to the voxel interner, used to resolve block IDs [S3, unofficial].
    - `max_depth`: The maximum depth of the voxel tree for the LOD [S3, unofficial].
    - `offset`: A Vec3 offset applied to the generated mesh [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Not given in the sources. [G]
- **Strengths:** Not given in the sources. [G]
- **Limitations:** Not given in the sources. [G]
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
The method originates from the "Binary Greedy Voxel Meshing Algorithm" presented in an unofficial demo repository [S1, unofficial]. It is part of a family of greedy meshing techniques adapted for voxel engines, specifically focusing on binary occupancy (solid/air) without the complexity of ambient occlusion [S1, unofficial]. The approach is similar to techniques used in Minecraft-style voxel renderers but simplified by removing the AO component [S1, unofficial].

## Sources
[S1] Binary Greedy Voxel Meshing Algorithm, https://github.com/TanTanDev/binary_greedy_mesher_demo, fetched 2026-10-26 (unofficial)
[S2] ayyPls/binary-greedy-meshing, https://github.com/ayyPls/binary-greedy-meshing, fetched 2026-10-26 (unofficial)
[S3] WildPixelGames/voxelis, https://github.com/WildPixelGames/voxelis, fetched 2026-10-26 (unofficial)
