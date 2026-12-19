# Multi-Block Binary Meshing with AO


## Overview
Multi-Block Binary Meshing with AO generates mesh vertices for a specific face direction by iterating over all block types and axes, handling ambient occlusion (AO) by packing it into the `p_index` [S1, unofficial]. It builds on [Binary Greedy Voxel Meshing with Ambient Occlusion](4465-binary-greedy-voxel-meshing-with-ambient-occlusion.md) by explicitly managing multiple block types within a single meshing pass [S1, unofficial]. Unlike [Binary Greedy Voxel Meshing without Ambient Occlusion](4536-binary-greedy-voxel-meshing-without-ambient-occlusion.md), it retains AO data in the vertex generation process [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A list of `MESHABLE_BLOCK_TYPES`, a voxel volume `lod`, and a `face_dir` (normal index).
- Output: A vector of vertex indices.

**Data Structures:**
- `p_index`: A 32-bit integer packing block type and AO [S1, unofficial].
  - Bits 0-8: Ambient Occlusion value (9 bits) [S1, unofficial].
  - Bits 9-31: Block type identifier [S1, unofficial].
- `x_data`: A HashMap or array mapping `p_index` to a 32-bit integer array `[u32; 32]` representing the binary plane data for that specific block type and AO combination [S1, unofficial].

**Steps:**
1. Initialize an empty `vertices` vector.
2. Iterate over each axis from 0 to `lod.size()` [S1, unofficial].
3. Iterate over each `block_type` in `MESHABLE_BLOCK_TYPES` [S1, unofficial].
4. Initialize `x_data` as a HashMap or array mapping `p_index` to `[u32; 32]` [S1, unofficial]. If `p_index` is not present, insert `[0u32; 32]` [S1, unofficial].
5. For each `p_index` and `data` in `x_data`:
   - Extract `ao` as `p_index & 0b111111111` [S1, unofficial].
   - Extract `block_type` as `p_index >> 9` [S1, unofficial].
   - Call `greedy_mesh_binary_plane(data, lod.size())` to get a list of quads [S1, unofficial].
6. For each `quad` in the result:
   - Call `append_vertices` with `vertices`, `face_dir`, `axis`, `lod`, `ao`, and `block_type` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_block_binary_meshing_with_ao(lod, face_dir, meshable_block_types):
    vertices = []
    for axis in range(lod.size()):
        for block_type in meshable_block_types:
            x_data = {}
            # Populate x_data from lod for the current axis and block_type
            # Implementation detail: [G]
            
            for p_index, data in x_data.items():
                ao = p_index & 0b111111111
                bt = p_index >> 9
                quads = greedy_mesh_binary_plane(data, lod.size())
                for quad in quads:
                    append_vertices(vertices, face_dir, ao, quad)
    return vertices

def greedy_mesh_binary_plane(data, lod_size):
    quads = []
    for row in range(len(data)):
        y = 0
        while y < lod_size:
            # Skip air voxels (zeros)
            while y < lod_size and ((data[row] >> y) & 1) == 0:
                y += 1
            if y >= lod_size:
                break
            # Count solid voxels (ones)
            h = 0
            while y + h < lod_size and ((data[row] >> (y + h)) & 1) == 1:
                h += 1
            # Create mask for width (h bits set)
            h_mask = (1 << h) - 1
            quads.append((row, y, h_mask))
            y += h
    return quads

def append_vertices(vertices, face_dir, ao, quad):
    v1, v2, v3, v4 = quad
    new_vertices = [v1, v2, v3, v4]
    if face_dir.reverse_order:
        new_vertices = [new_vertices[0]] + list(reversed(new_vertices[1:]))
    # Anisotropy flip: swap triangle intersection angle if AO differs at opposite corners
    if (ao > 0) ^ (ao > 0):
        new_vertices = new_vertices[1:] + [new_vertices[0]]
    vertices.extend(new_vertices)
```

**Parameters:**
- `lod_size`: The size of the voxel chunk.
- `ao`: Ambient occlusion value, packed into `p_index`.

**Edge Cases and Pitfalls:**
- Precision: AO is packed into 9 bits, limiting the range of AO values [S1, unofficial].
- Boundaries: Ensure `y` does not exceed `lod_size` when calculating trailing zeros [S1, unofficial].
- Degenerate Input: Empty `x_data` results in no vertices [S1, unofficial].

## Subtopics

### [Binary Greedy Voxel Meshing without Ambient Occlusion](4536-binary-greedy-voxel-meshing-without-ambient-occlusion.md)
This method generates mesh vertices for a specific face direction in a voxel chunk by iterating over block types and axes, explicitly excluding ambient occlusion (AO) data from the meshing process. It builds on [Multi-Block Binary Meshing with AO](4534-multi-block-binary-meshing-with-ao.md) by treating all non-air blocks uniformly for culling purposes and passing `ao=0` to the vertex generator. Unlike [Minecraft-style Voxel Meshing with AO and Flip](4825-minecraft-style-voxel-meshing-with-ao-and-flip.md), it relies solely on binary occupancy to determine face visibility.

### [Minecraft-style Voxel Meshing with AO and Flip](4825-minecraft-style-voxel-meshing-with-ao-and-flip.md)
This method generates a mesh for a voxel segment by merging adjacent blocks of the same type into larger rectangular faces, reducing draw calls and vertex count. It extends binary greedy meshing by incorporating ambient occlusion (AO) values into the vertex data and using a "flip" bit to optimize triangle winding order based on AO distribution. It builds on [Multi-Block Binary Meshing with AO](4534-multi-block-binary-meshing-with-ao.md) by adding the specific logic for AO-based flip determination and vertex packing for the final geometry generation [G].

### [Greedy Lighting (AO Reconstruction)](10571-greedy-lighting-ao-reconstruction.md)
Greedy Lighting is a post-merge lighting computation method that reconstructs per-vertex ambient occlusion (AO) and light map values for large merged quads. It solves the problem of lighting artifacts that arise when multiple small blocks are merged into a single large face, ensuring that the lighting appearance remains correct by sampling neighboring block states. It differs from [Binary Greedy Voxel Meshing without Ambient Occlusion](4536-binary-greedy-voxel-meshing-without-ambient-occlusion.md) by explicitly calculating and blending AO values for each vertex of the merged quad based on the surrounding environment.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Binary Greedy Voxel Meshing Algorithm, https://github.com/TanTanDev/binary_greedy_mesher_demo, fetched 2026-10-26 (unofficial)
