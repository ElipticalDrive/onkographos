# Sparse AABB Collision Test

Also called: TestAabb, Voxel AABB Intersection

## Overview
The Sparse AABB Collision Test finds all voxels within a given Axis-Aligned Bounding Box (AABB) in world space, accounting for the voxel's local transformation and size [S2, unofficial]. It filters a set of existing voxel positions to return only those intersecting the AABB [S2, unofficial].

## How it works
The method operates in two distinct modes depending on the implementation: a static sparse lookup for arbitrary object transforms [S2, unofficial], and a terrain-aware collision sampling for game physics [S1, unofficial].

### Static Sparse Lookup (Arbitrary Transform)
This variant finds all voxels from a sparse set that intersect a transformed AABB [S2, unofficial].

**Inputs:**
- `aabb`: Axis-aligned bounding box defined by `position` (min corner) and `size` (dimensions) in world space [S2, unofficial].
- `vox_size`: The physical size (width, height, depth) of a single voxel unit [S2, unofficial].
- `positions_dict`: A dictionary mapping voxel integer coordinates (`Vector3i`) to an integer value, representing the set of all existing voxels [S2, unofficial].
- `object_global_transform`: The 3D transformation matrix (rotation, scale, translation) of the voxel object in world space [S2, unofficial].

**Outputs:**
- `voxel_count`: Number of intersecting voxels [S2, unofficial].
- `voxel_positions`: Array of local integer voxel coordinates [S2, unofficial].
- `global_voxel_positions`: Array of world-space positions of the voxel centers [S2, unofficial].

**Data Structures:**
- `HashSet<Vector3i>`: For O(1) lookup of existing voxels [S2, unofficial].
- `Vec<Vector3i>` and `Vec<Vector3>`: For output storage, pre-allocated to `min(box_volume, voxel_set.len())` [S2, unofficial].

**Steps:**
1. Define `HALF_VOXEL` as `Vector3(0.5, 0.5, 0.5)` [S2, unofficial].
2. Scale the `object_global_transform`'s basis matrix by `vox_size` to create a `scaled_basis` [S2, unofficial].
3. Construct `voxel_transform` using the `scaled_basis` and the `object_global_transform`'s origin [S2, unofficial].
4. Extract AABB corners in world space: `min = aabb.position`, `max = aabb.position + aabb.size`, and generate 8 corners using all combinations of `min.x/y/z` and `max.x/y/z` [S2, unofficial].
5. Compute the inverse of `voxel_transform` [S2, unofficial].
6. Initialize `local_min` to `(INF, INF, INF)` and `local_max` to `(-INF, -INF, -INF)` [S2, unofficial].
7. For each corner in the 8 corners: transform corner to local space via `local = inv_voxel_transform * corner`, and update `local_min` with `min(local_min, local)` and `local_max` with `max(local_max, local)` for each axis [S2, unofficial].
8. Calculate voxel index bounds: `min_voxel = floor(local_min - HALF_VOXEL)` and `max_voxel = ceil(local_max - HALF_VOXEL)` [S2, unofficial].
9. Convert `positions_dict` keys into a `HashSet<Vector3i>` named `voxel_set` [S2, unofficial].
10. Calculate `box_volume` as `(max_voxel.x - min_voxel.x + 1) * (max_voxel.y - min_voxel.y + 1) * (max_voxel.z - min_voxel.z + 1)`, clamped to minimum 0 [S2, unofficial].
11. Reserve capacity for output vectors: `reserve = min(box_volume, voxel_set.len())`, and initialize `voxel_positions` and `global_voxel_positions` with this capacity [S2, unofficial].
12. Iterate `x` from `min_voxel.x` to `max_voxel.x` inclusive [S2, unofficial].
13. Iterate `y` from `min_voxel.y` to `max_voxel.y` inclusive [S2, unofficial].
14. Iterate `z` from `min_voxel.z` to `max_voxel.z` inclusive [S2, unofficial].
15. Create `voxel_pos_i` as `Vector3i(x, y, z)` [S2, unofficial].
16. If `voxel_pos_i` is not in `voxel_set`, continue to next iteration [S2, unofficial].
17. Cast `voxel_pos_i` to float (`voxel_pos`) [S2, unofficial].
18. Calculate `local_voxel_centered` as `voxel_pos + HALF_VOXEL` [S2, unofficial].
19. Calculate `voxel_global_pos` by transforming `local_voxel_centered` with `voxel_transform` [S2, unofficial].
20. Push `voxel_pos_i` to `voxel_positions` and `voxel_global_pos` to `global_voxel_positions` [S2, unofficial].
21. Return `voxel_count`, `voxel_positions`, and `global_voxel_positions` [S2, unofficial].

### Terrain-Aware Collision Sampling
This variant samples a voxel grid to determine collision status, often used in voxel terrain engines [S1, unofficial].

**Inputs:**
- `aabb`: SparseCollisionAabb defining the test volume [S1, unofficial].
- `liquidsBlock`: Boolean flag determining if liquid voxels count as blocking [S1, unofficial].
- `kMaxCollisionVolumeSamples`: Constant `uint64_t = 32768`, maximum allowed voxel count before early exit [S1, unofficial].

**Outputs:**
- `result`: A structure containing `blocked`, `solidVoxels`, `liquidVoxels`, `unknownVoxels`, `sampledVoxels`, `hasLiquid`, `hasUnknown`, `firstBlockingSample`, and `firstBlockingX/Y/Z` [S1, unofficial].

**Steps:**
1. Check if AABB bounds are finite; if not, return `UnknownBlockedVolume` [S1, unofficial].
2. Convert AABB min/max coordinates to voxel indices using `TryBuildVoxelRange`, which uses `nextafter` for `maxExclusive` to handle float precision at boundaries [S1, unofficial].
3. Check if total voxel count exceeds `kMaxCollisionVolumeSamples` (32768); if so, return `UnknownBlockedVolume` [S1, unofficial].
4. Precompute per-column terrain height and relief for the XZ footprint to cache noise evaluation, collapsing terrain-noise evaluation cost from O(voxels) to O(columns) [S1, unofficial].
5. Iterate `Y` from `minY` to `maxY`, `Z` from `minZ` to `maxZ`, `X` from `minX` to `maxX` [S1, unofficial].
6. For each voxel, sample using `SampleWithColumn` with cached height/relief [S1, unofficial].
7. Classify sample status (`KnownAir`, `KnownSolid`, `KnownLiquid`, `UnknownBlocked`) [S1, unofficial].
8. Track counts (`solidVoxels`, `liquidVoxels`, `unknownVoxels`, `sampledVoxels`) [S1, unofficial].
9. If `sampleBlocks` is true and `!result.blocked`, mark `blocked` and record first blocking sample coordinates [S1, unofficial].
10. Return `result` [S1, unofficial].

**Pseudocode for Terrain Sampling Loop:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Assume minZ, maxZ, minY, maxY, minX, maxX are computed from AABB
# Assume colHeight and colRelief are precomputed arrays indexed by (x, z)
# Assume SampleWithColumn(x, y, z, height, relief) returns CollisionSample
spanX = maxX - minX + 1

for z in range(minZ, maxZ + 1):
    for y in range(minY, maxY + 1):
        for x in range(minX, maxX + 1):
            idx = (x - minX) + (z - minZ) * spanX
            sample = SampleWithColumn(x, y, z, colHeight[idx], colRelief[idx])
            result.sampledVoxels += 1
            
            sample_blocks = False
            if sample.status == CollisionSampleStatus.KnownAir:
                pass
            elif sample.status == CollisionSampleStatus.KnownSolid:
                result.solidVoxels += 1
                sample_blocks = True
            elif sample.status == CollisionSampleStatus.KnownLiquid:
                result.liquidVoxels += 1
                result.hasLiquid = True
                sample_blocks = liquidsBlock
            else:  # UnknownBlocked or default
                result.unknownVoxels += 1
                result.hasUnknown = True
                sample_blocks = True
            
            if sample_blocks and not result.blocked:
                result.blocked = True
                result.firstBlockingSample = sample
                result.firstBlockingX = x
                result.firstBlockingY = y
                result.firstBlockingZ = z
```

## Subtopics

### [Sparse AABB Sweep Test](5413-sparse-aabb-sweep-test.md)
The Sparse AABB Sweep Test is a voxel occupancy test that determines whether an axis-aligned bounding box (AABB) moving along a displacement vector intersects any occupied voxels in a sparse voxel grid. It solves the problem of detecting collisions during continuous motion by sampling the path at discrete intervals, serving as a bridge between static point queries and full continuous collision detection [G]. It differs from its sibling [Support Below Search](5414-support-below-search.md) by testing the entire swept volume path rather than only checking for support below a specific point, and from its parent [Sparse AABB Collision Test](3047-sparse-aabb-collision-test.md) by adding temporal interpolation to the static spatial query [G].

### [Support Below Search](5414-support-below-search.md)
Support Below Search determines if a voxel position has structural support directly beneath it within a specified vertical drop distance. It solves the problem of identifying valid standing positions for entities or objects in a voxel world by finding the first non-empty voxel (solid, liquid, or blocked unknown) below a given footprint. It differs from [Sparse AABB Sweep Test](5413-sparse-aabb-sweep-test.md) by iterating through a defined volume to find the *first* support rather than sweeping for *any* collision along a path, and builds on [Sparse AABB Collision Test](3047-sparse-aabb-collision-test.md) by utilizing its collision sample semantics [G].

### Voxel-Primitive Intersection Culling
A technique to cull unwanted voxels generated by conservative rasterization edge expansion [S3, unofficial]. It checks for intersections between the primitive's plane and the voxels in the depth direction within a single pixel [S3, unofficial].
**Steps:**
1. Calculate the depth gradient in the Geometry Shader and pass it to the Pixel Shader, or compute it in the Pixel Shader using `ddx` and `ddy` functions [S3, unofficial].
2. Retrieve the depth value at the center of the pixel in the Pixel Shader [S3, unofficial].
3. Perform an AABB test: Calculate the primitive's AABB in the GS (from min/max X, Y, Z of vertices) [S3, unofficial]. In the PS, check if the voxel's AABB intersects the primitive's AABB [S3, unofficial].
4. Perform Edge-Voxel Condition Test: For each of the three axis-aligned planes (XY, YZ, ZX), calculate the signed distance from each edge of the primitive to the voxel's vertices [S3, unofficial]. Use the maximum signed distance value across all voxel vertices for each edge [S3, unofficial]. If all calculated signed distances are positive, the test passes [S3, unofficial].
**Parameters:**
- Intersection Target: The entire box of a voxel is used as the intersection target shape [S3, unofficial].

### VoxelBoxMover Collision System
A Minecraft-like collision system provided by VoxelBoxMover class, used as an alternative to mesh-based collisions (Trimesh) which are slow to build and process [S4]. It is faster, not affected by tunnelling, but more limited [S4].
**Steps:**
1. Initialize VoxelBoxMover, define character bounding box (AABB), and get terrain node [S4].
2. In physics process, calculate motion vector from velocity and delta [S4].
3. Call `box_mover.get_motion()` with current translation, motion vector, character box, and terrain to apply terrain collision [S4].
4. Update global translation and velocity based on the returned motion [S4].
5. If using VoxelMesherBlocky, collision is determined by the list of AABBs in VoxelBlockyModel resources [S4]. If the list is empty, the voxel has no collisions [S4]. Filter collisions using VoxelBoxMover.collision_mask matched against VoxelBlockyModel.collision_mask [S4].
**Pitfalls:**
- This technique mainly works with VoxelMesherBlocky, which gets collidable block info from VoxelBlockyLibrary [S4]. It may have limited support in other meshers [S4].

## Operating characteristics
- **Time Complexity:** O(columns) for cache initialization + O(voxels) for sampling in the terrain variant [S1, unofficial]. The static sparse variant is O(voxels_in_aabb) where voxels are iterated and checked against a hash set [S2, unofficial].
- **Memory Complexity:** O(columns) for caching terrain height/relief in the terrain variant [S1, unofficial]. O(voxels_in_aabb) for output storage in the static variant [S2, unofficial].
- **Measured Performance:** The terrain variant collapses terrain-noise evaluation cost from O(voxels) to O(columns) by caching per-column height/relief [S1, unofficial].
- **Strengths:** Handles arbitrary object transformations [S2, unofficial]; efficient for sparse data via hash sets [S2, unofficial]; optimized for terrain noise via column caching [S1, unofficial]; fast and tunneling-resistant for game physics [S4].
- **Limitations:** Early exit if AABB bounds are non-finite or voxel count exceeds 32768 samples [S1, unofficial]; limited support for non-blocky meshers in VoxelBoxMover variant [S4].
- **When to use:** When querying sparse voxel sets for collision or rendering within a transformed bounding box [G].
- **When not to use:** When the AABB is extremely large (exceeding sample limits) [S1, unofficial] or when continuous collision detection is required (use Sparse AABB Sweep Test instead) [G].

## Background
The static sparse lookup implementation is found in Godot voxel plugins like Terabase-Studios/Godot-Voxel-Destruction [S2, unofficial]. The terrain-aware sampling variant is used in high-performance voxel physics engines like VENPOD [S1, unofficial]. The VoxelBoxMover class provides a Minecraft-like collision system for Godot voxel terrain [S4]. The voxel-primitive intersection culling technique is described in NVIDIA's documentation on GPU voxelization [S3, unofficial].

## Sources
[S1] asajid2-cell/voxelrender, https://github.com/asajid2-cell/voxelrender, fetched 2026-10-27 (unofficial)
[S2] GitHub - Terabase-Studios/Godot-Voxel-Destruction: Allows dynamic voxel ..., https://github.com/Terabase-Studios/Godot-Voxel-Destruction, fetched 2026-10-30 (unofficial)
[S3] https://developer.nvidia.com/content/basics-gpu-voxelization, fetched 2026-10-28 (unofficial)
[S4] Blocky terrains - Voxel Tools documentation, https://voxel-tools.readthedocs.io/en/latest/blocky_terrain/, fetched 2026-10-27
