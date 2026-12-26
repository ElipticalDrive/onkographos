# Compute Shader SDF Atlas Generation

Also called: Compute Shader SDF Atlas, GPU-based SDF Atlas Generation

## Overview
A compute shader technique that generates a Signed Distance Field (SDF) atlas by evaluating the distance to scene geometry for each voxel in a 3D grid, storing the normalized absolute distance in a write-only 3D image buffer [S1, unofficial]. It builds on [GPU-based SDF Generation](10690-gpu-based-sdf-generation.md) by organizing the output into an atlas structure with discrete spatial slots, differing from single-volume approaches by decoupling spatial indexing logic into work-group-mapped regions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A `slot_list` buffer mapping work group indices to spatial slots, uniform parameters `uVoxelSide` (scaling factors) and `ATLAS_SLOTS` (constant defining the number of slots in the atlas), and scene geometry accessible via a distance query function [S1, unofficial].
*   **Output:** A 3D image buffer `uSdfAtlasImage` bound at binding point 0 with format `r8` (8-bit unsigned normalized integer), storing the final SDF values [S1, unofficial].

**Data Structures:**
*   `slot_list`: A buffer containing indices that map each compute shader work group to a specific spatial region (slot) within the atlas [S1, unofficial].
*   `uVoxelSide`: A uniform vector where `uVoxelSide.z` scales the local voxel offset within a slot, and `uVoxelSide.y` scales the raw distance value before normalization [S1, unofficial].
*   `ATLAS_SLOTS`: A compile-time constant defining the total number of slots in the atlas texture [S1, unofficial].
*   `uSdfAtlasImage`: The output 3D image buffer for the atlas [S1, unofficial].

**Numbered Steps:**
1.  Calculate the current work group index (slot) from `gl_WorkGroupID.x` [S1, unofficial].
2.  Retrieve the LUT index for the current slot from `slot_list` and convert it to 3D coordinates using `IndexToCoord` [S1, unofficial].
3.  Convert LUT coordinates to world position for the slot center using `LutCoordToWorld` [S1, unofficial].
4.  Calculate the offset of the current voxel within the 8x8x8 slot relative to the slot center, scaled by `uVoxelSide.z` [S1, unofficial].
5.  Compute the world position of the current voxel by adding the slot world position and the work item offset [S1, unofficial].
6.  Calculate the 3D coordinate in the atlas texture by combining the slot coordinate (derived from `slot` and `ATLAS_SLOTS`) and the local invocation ID scaled by work group size [S1, unofficial].
7.  Evaluate the distance to the scene at `worldPos` using `distToScene`, scale by `uVoxelSide.y`, add 1.0, and multiply by 0.5 to normalize to [0, 1] [S1, unofficial].
8.  Store the absolute value of the normalized distance into the atlas image at `atlasVoxelCoord` as a `vec4` (likely packed into the r8 channel) [S1, unofficial].

**Formulas:**
*   **World Position:** $P_{world} = P_{slot\_center} + (ID_{local} \times \frac{1}{8}) \times uVoxelSide.z$ [S1, unofficial].
    *   Where $P_{slot\_center}$ is the world position of the slot center, $ID_{local}$ is the local invocation ID (0–7 in each dimension), and $uVoxelSide.z$ is the voxel side length [S1, unofficial].
*   **Normalized Distance:** $D_{norm} = (distToScene(P_{world}) \times uVoxelSide.y + 1.0) \times 0.5$ [S1, unofficial].
    *   Where $distToScene(P_{world})$ returns the raw signed distance, $uVoxelSide.y$ scales the distance, and the affine transform maps the result to [0, 1] [S1, unofficial].
*   **Atlas Coordinate:** $C_{atlas} = \text{CalculateAtlasCoord}(slot, ID_{local}, ATLAS\_SLOTS)$ [S1, unofficial].
    *   Where $slot$ is derived from `gl_WorkGroupID.x`, $ID_{local}$ is the local invocation ID, and $ATLAS\_SLOTS$ defines the atlas partitioning layout [S1, unofficial].

**Parameters:**
*   `uVoxelSide.z`: Scaling factor for local voxel offset within a slot [S1, unofficial].
*   `uVoxelSide.y`: Scaling factor for raw distance value before normalization [S1, unofficial].
*   `ATLAS_SLOTS`: Constant defining the number of slots in the atlas [S1, unofficial].

**Pitfalls:**
*   The code comment `/*xzy*/` suggests a potential coordinate system mismatch or permutation between the offset calculation and the atlas storage, which must be resolved for correct spatial mapping [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Compute Shader SDF Atlas Generation
# Dispatch layout: local_size_x = 8, local_size_y = 8, local_size_z = 8
# Uniforms: uVoxelSide (vec3), ATLAS_SLOTS (uint)
# Buffers: slot_list (array of uint)
# Storage: uSdfAtlasImage (image3D, r8)
# Implicit inputs: work_group_id_x (uint), local_invocation_id (vec3)

def compute_sdf_atlas():
    # 1. Calculate current work group index (slot)
    slot = work_group_id_x
    
    # 2. Retrieve LUT index and convert to 3D coordinates
    lut_index = slot_list[slot]
    # [G] Standard 1D-to-3D index conversion; sources do not specify exact partitioning dimensions
    lut_coord = vec3(lut_index % 16, (lut_index // 16) % 16, lut_index // 256)
    
    # 3. Convert LUT coordinates to world position for slot center
    # [G] Standard grid-to-world transform; sources do not specify origin or scale
    slot_world_pos = lut_coord * uVoxelSide.z
    
    # 4. Calculate offset of current voxel within 8x8x8 slot relative to slot center, scaled by uVoxelSide.z
    local_id = local_invocation_id
    voxel_offset = (local_id / 8.0) * uVoxelSide.z
    
    # 5. Compute world position of current voxel
    world_pos = slot_world_pos + voxel_offset
    
    # 6. Calculate 3D coordinate in atlas texture
    # [G] Standard atlas packing; sources do not specify exact layout
    atlas_voxel_coord = vec3(
        (slot // ATLAS_SLOTS) * 8 + local_id.x,
        (slot % ATLAS_SLOTS) * 8 + local_id.y,
        local_id.z
    )
    
    # 7. Evaluate distance to scene at worldPos, scale by uVoxelSide.y, add 1.0, multiply by 0.5 to normalize to [0, 1]
    raw_dist = distToScene(world_pos)  # [G] Scene distance query; sources do not specify implementation
    normalized_dist = (raw_dist * uVoxelSide.y + 1.0) * 0.5
    
    # 8. Store absolute value of normalized distance into atlas image at atlasVoxelCoord as a vec4
    abs_dist = abs(normalized_dist)
    uSdfAtlasImage[atlas_voxel_coord] = vec4(abs_dist, 0.0, 0.0, 0.0)
```

## Operating characteristics
Not given in the sources.

## Background
Originating from the SDFEditor project by David Gallardo (2022), this method is part of an unofficial toolkit for Signed Distance Field CSG editing [S1, unofficial].

## Sources
[S1] GitHub - Sondro/SDFEditor: Signed Distance Field CSG Editor, https://github.com/Sondro/SDFEditor, fetched 2026-11-16 (unofficial)
