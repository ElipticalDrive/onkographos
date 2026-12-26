# Block LOD Instancing

Also called: LOD-based Spawning

## Overview
Block LOD Instancing is a method for spawning voxel instances based on the resolution level (LOD) of the underlying terrain chunks [S1]. It solves the problem of efficiently populating large voxel worlds by assigning instance types to specific distance ranges via chunk resolution [S1]. It differs from standard instancing by tying spawn eligibility directly to the terrain's hierarchical LOD structure rather than a fixed global radius, allowing larger items to spawn on distant, low-resolution chunks while smaller items populate high-resolution areas [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A `VoxelInstanceLibrary` containing items with a `lod_index` property; a voxel terrain with hierarchical LOD chunks [S1].
*   **Output:** A set of transformed instances (position, rotation, scale) placed on the terrain surface [S1].

**Data Structures:**
*   `VoxelInstanceLibraryItem`: Contains `lod_index` (integer) [S1].
    *   `lod_index = 0`: Spawns on LOD0 chunks (highest resolution, closest range) [S1].
    *   `lod_index > 0`: Spawns on progressively lower-resolution, larger chunks [S1].

**Steps:**
1.  **Chunk Eligibility:** Spawn items on chunks matching their configured `lod_index` [S1].
2.  **Candidate Generation:** Evaluate the item's generator conditions at candidate positions within eligible chunks [Parent](13402-procedural-and-rule-based-spawning.md).
3.  **Surface Snapping (Optional):** If `snap_to_generator_sdf_enabled` is true, query the `VoxelGenerator` for Signed Distance Field (SDF) values at the candidate position and at least two nearby samples to approximate the surface [S1].
4.  **Normal Offset:** Displace the instance position along the interpolated surface normal by `offset_along_normal` [S1].
5.  **Alignment:** If `up_mode` is 'Sphere mode', rotate instances to align with the local origin of the terrain (suitable for planets) [S1]. Otherwise, instances align with a fixed world up vector [Parent](13402-procedural-and-rule-based-spawning.md).
6.  **Instance Creation:** Instances are created as either `MultiMesh` (static, high-performance) or `Scene` (dynamic, scriptable) types [Parent](13402-procedural-and-rule-based-spawning.md).

**Parameters:**
*   `lod_index`: Determines the chunk resolution for spawning. Value 0 spawns on LOD0 chunks (closest range, fades quickly) [S1]. Higher indexes spawn on bigger chunks (larger range) [S1].
*   `offset_along_normal`: Parameter in the generator. Depends on the asset; designing assets with part of their bottom sunk into the ground provides margin of error [S1].

**Edge Cases and Pitfalls:**
*   **Placement Imprecision:** Larger `lod_index` values are less precise because they work on lower-resolution meshes, potentially causing instances to float above or sink into the ground near sharp terrain changes (ridges, crevices, caves) [S1].
*   **Fading:** Items may fade quickly at distance; custom shaders can prevent abrupt disappearance [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, scalar): return Vector3(self.x * scalar, self.y * scalar, self.z * scalar)
    def length(self): return (self.x**2 + self.y**2 + self.z**2)**0.5

class VoxelInstanceLibraryMultiMeshItem: pass
class VoxelInstanceLibrarySceneItem: pass

def align_to_sphere_normal(position):
    length = position.length()
    return Vector3(position.x / length, position.y / length, position.z / length)

def align_to_world_up():
    return Vector3(0, 1, 0)

def add_multimesh_instance(position, rotation, mesh):
    # [G] Standard batch addition: append transform and mesh index to a draw call buffer.
    pass

def process_terrain_chunks(voxel_instancer, chunks):
    library = voxel_instancer.library
    generator = voxel_instancer.generator
    up_mode = voxel_instancer.up_mode  # 'Sphere mode' or 'World Up'

    for chunk in chunks:
        for item in library.items:
            # Step 1: Chunk Eligibility
            if chunk.lod_level != item.lod_index:
                continue

            # Step 2: Candidate Generation
            candidates = item.generator.evaluate(chunk)

            for candidate in candidates:
                position = candidate.position

                # Step 3: Surface Snapping
                if item.snap_to_generator_sdf_enabled:
                    # Query SDF at candidate and neighbors, interpolate to zero-crossing
                    # [Comment: Sources do not give exact interpolation routine. Standard: sample neighbors, linearly interpolate to find t where sdf(t) = 0.]
                    normal = generator.query_sdf_gradient(position)
                    position = position + normal * item.offset_along_normal
                else:
                    # [Comment: Sources do not give default fallback behavior. Standard: use chunk surface or center.]
                    position = position + Vector3(0, item.offset_along_normal, 0)

                # Step 5: Alignment
                if up_mode == 'Sphere mode':
                    rotation = align_to_sphere_normal(position)
                else:
                    rotation = align_to_world_up()

                # Step 6: Instance Creation
                if isinstance(item, VoxelInstanceLibraryMultiMeshItem):
                    mesh = select_lod_mesh(item, chunk, position)
                    add_multimesh_instance(position, rotation, mesh)
                elif isinstance(item, VoxelInstanceLibrarySceneItem):
                    scene_instance = item.scene.instantiate()
                    scene_instance.position = position
                    scene_instance.rotation = rotation
                    voxel_instancer.add_child(scene_instance)

def select_lod_mesh(item, chunk, position):
    # [Comment: Sources do not give exact LOD selection logic. Standard approach: compare distance to camera against item.mesh_lod_settings ratios relative to chunk view distance.]
    return item.mesh
```

## Subtopics

### Offset Along Normal Placement
Adjusts instance placement by offsetting along the surface normal to correct for floating or sinking caused by low-resolution mesh imprecision [S1]. The `offset_along_normal` parameter depends on the asset; designing assets with part of their bottom sunk into the ground provides a margin of error [S1].

## Operating characteristics
*   **Time Complexity:** Generation is faster for higher `lod_index` values because they operate on lower-resolution meshes, avoiding full-precision LOD calculations [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Efficiently populates large distances by leveraging coarse terrain geometry; separates instance density by distance via LOD hierarchy [S1].
*   **Limitations:** Placement accuracy degrades significantly with higher `lod_index` values, leading to visual artifacts (floating/sinking) on complex terrain [S1].
*   **When to use:** Best for large-scale vegetation or objects where exact surface contact is less critical than performance and visibility range [S1]. Use higher `lod_index` for big items seen from far away, and lower indexes for smaller items [S1].

## Background
Not given in the sources.

## Sources
[S1] Instancing - Voxel Tools documentation, https://voxel-tools.readthedocs.io/en/latest/instancing/, fetched 2026-10-27
