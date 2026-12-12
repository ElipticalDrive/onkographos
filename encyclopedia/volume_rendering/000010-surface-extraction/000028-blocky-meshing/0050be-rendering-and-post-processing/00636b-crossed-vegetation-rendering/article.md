# Crossed Vegetation Rendering

Also called: Crossed cutout planes, Crossed planes

## Overview
Crossed Vegetation Rendering renders vegetation (grass, ferns, bushes, flowers, vines) as two intersecting, double-sided alpha-cutout planes instead of solid cubes [S1, unofficial]. This approach avoids changing atlas dimensions or shader pipelines while preventing the visual artifacts caused by solid occluders [S1, unofficial]. It differs from [Block Mesh Alpha Rendering](3569-block-mesh-alpha-rendering.md) by using specific planar geometry for vegetation rather than volumetric alpha blending [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel grid containing voxel types, including a set of vegetation types defined in `CROSS_PLANT_TYPES` [S1, unofficial].
*   **Output:** A mesh containing crossed planes for vegetation voxels and standard cube faces for other voxels [S1, unofficial].

**Data Structures:**
*   `CROSS_PLANT_TYPES`: A set of integer voxel IDs representing vegetation types (e.g., grass, ferns, bushes, flowers, vines) [S1, unofficial].
*   `VoxelType`: An enumeration of voxel types, including `LEAVES`, `GLASS`, and `W` (water) [S1, unofficial].

**Steps:**
1.  **Voxel Classification:** For each voxel in the chunk, check if it belongs to the vegetation set [S1, unofficial].
2.  **Mesh Generation Routing:** If the voxel is a crossed plant, route it to the cutout mesh path where it is emitted as crossed planes with type-specific tint and selected height values, rather than generating the six faces of a cube [S1, unofficial]. Otherwise, route it to the standard cube meshing path [S1, unofficial].
3.  **Occlusion Logic Update:** Update neighbor-occlusion checks in the meshing flow to exclude voxels in `CROSS_PLANT_TYPES` from occluding adjacent cube or water faces, preserving existing occlusion rules for all other voxel types [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# CROSS_PLANT_TYPES: set of integer voxel IDs for vegetation
# VoxelType: object with attributes LEAVES, GLASS
# W: integer voxel ID for water
def is_cross_plant(voxel_id, cross_plant_types):
    return voxel_id in cross_plant_types

def update_occlusion(render_class, nb, cross_plant_types, voxel_type, water_id):
    nb_is_cross = is_cross_plant(nb, cross_plant_types)
    if render_class == 'cutout':
        return nb != 0 and nb != voxel_type.LEAVES and not nb_is_cross
    elif render_class == 'translucent':
        return nb == voxel_type.GLASS or (nb != 0 and nb != voxel_type.LEAVES and not nb_is_cross)
    else: # opaque
        return nb != 0 and nb != voxel_type.GLASS and nb != voxel_type.LEAVES and not nb_is_cross

def water_face_occ(v, voxel_type, water_id, cross_plant_types):
    return v != 0 and v != voxel_type.GLASS and v != voxel_type.LEAVES and v != water_id and not is_cross_plant(v, cross_plant_types)
```

**Formulas:**
The occlusion check determines if a neighbor `nb` blocks the current face [S1, unofficial]. The variable `nbIsCrossPlant` is defined as:
$$ \text{nbIsCrossPlant} = \text{nb} \in \text{CROSS\_PLANT\_TYPES} $$

The occlusion conditions for different render classes are:

1.  **Cutout Render Class:**
    $$ \text{occludes} = (\text{nb} \neq 0) \land (\text{nb} \neq \text{VoxelType.LEAVES}) \land (\neg \text{nbIsCrossPlant}) $$

2.  **Translucent Render Class:**
    $$ \text{occludes} = (\text{nb} = \text{VoxelType.GLASS}) \lor ((\text{nb} \neq 0) \land (\text{nb} \neq \text{VoxelType.LEAVES}) \land (\neg \text{nbIsCrossPlant})) $$

3.  **Opaque Render Class:**
    $$ \text{occludes} = (\text{nb} \neq 0) \land (\text{nb} \neq \text{VoxelType.GLASS}) \land (\text{nb} \neq \text{VoxelType.LEAVES}) \land (\neg \text{nbIsCrossPlant}) $$

The water-face occlusion helper `occ(v)` is updated to:
$$ \text{occ}(v) = (v \neq 0) \land (v \neq \text{VoxelType.GLASS}) \land (v \neq \text{VoxelType.LEAVES}) \land (v \neq W) \land (\neg (v \in \text{CROSS\_PLANT\_TYPES})) $$

**Parameters:**
*   `CROSS_PLANT_TYPES`: Set of voxel IDs for vegetation. Typical values include IDs for grass, ferns, bushes, flowers, and vines [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Visual Holes:** If crossed plants are treated as full occluders, they hide adjacent cube or water faces, creating localized visual holes because the crossed planes do not cover the removed face [S1, unofficial].
*   **Light Propagation:** Vegetation should be kept in the cutout/depth rendering path and made non-occluding for light propagation [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Performance:** The method reuses existing foliage atlas tiles and cutout materials, avoiding changes to atlas dimensions or shader pipelines [S1, unofficial].
*   **Strengths:** Prevents visual holes caused by occlusion; simple geometric representation for vegetation; no shader pipeline changes required [S1, unofficial].
*   **Limitations:** Does not support distinct per-plant resource-pack textures, multi-block flower models, or non-solid interaction/collision behavior in this implementation [S1, unofficial].
*   **When to use:** When rendering vegetation in a voxel engine that uses cutout rendering and wants to avoid the visual artifacts of solid occluders without modifying the shader pipeline [S1, unofficial].

## Background
This method was introduced in the Physicscraft project to add a wider variety of voxel blocks, including wood, plants, flowers, terrain, Nether blocks, ores, and utilities [S1, unofficial]. The implementation was part of a pull request that added voxel type IDs 15–120 and modified the meshing logic in `src/rendering/VoxelWorld.ts` and `src/types/physics.ts` [S1, unofficial].

## Sources
[S1] Add voxel block types and crossed vegetation rendering, https://github.com/Debarghyalol/Physicscraft/pull/43, fetched 2026-10-26 (unofficial)
