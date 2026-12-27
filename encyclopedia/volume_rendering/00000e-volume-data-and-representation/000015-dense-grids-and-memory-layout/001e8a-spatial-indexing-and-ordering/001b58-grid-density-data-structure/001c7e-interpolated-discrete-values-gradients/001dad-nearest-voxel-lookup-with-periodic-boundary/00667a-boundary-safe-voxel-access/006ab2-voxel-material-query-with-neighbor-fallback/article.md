# Voxel Material Query with Neighbor Fallback

Also called: GetMaterialFromPoint

## Overview
Retrieves the material byte at a world point, falling back to checking 6 neighboring voxels if the target is air [S1, unofficial].

## How it works
**Inputs:** World position $P_{world}$, voxel grid metadata (chunk size, voxel size, material buffer) [S1, unofficial].
**Outputs:** Material byte or properties [S1, unofficial].

**Data Structures:**
- **Chunk Grid:** Spatial partitioning of the voxel grid into chunks for efficient lookup [S1, unofficial].
- **Local Vertex Coordinates:** Position of the voxel relative to its containing chunk [S1, unofficial].
- **Material Buffer:** Storage for material properties per voxel [S1, unofficial].

**Steps:**
1. Convert $P_{world}$ to voxel coordinates $(x, y, z)$ by dividing each component by the voxel size and flooring to integers [S1, unofficial].
2. Determine the containing chunk ID and local vertex coordinates within that chunk by dividing and modulo by the chunk size [S1, unofficial].
3. Query the material buffer at the chunk and local coordinates. If the result is non-zero (not air), return it [S1, unofficial].
4. If the primary voxel is air, define 6 neighbor offsets: $(0,-1,0), (0,1,0), (1,0,0), (-1,0,0), (0,0,1), (0,0,-1)$ [S1, unofficial]. (The source lists $(0,0,1)$ twice; the standard 6-neighbor set is used here.)
5. Loop through the 6 neighbors. For each neighbor, calculate its chunk and local coordinates, query the material buffer, and return if a non-air material is found [S1, unofficial].
6. If all neighbors are also air, return a default null/air material [S1, unofficial].

**Parameters:**
- **Neighbor Count:** 6 [S1, unofficial].
- **Air Threshold:** Not given in the sources.

**Edge Cases:**
- **Precision:** Floating-point to integer conversion for voxel coordinates must handle negative values correctly using floor division rather than truncation [G].
- **Boundaries:** Neighbor coordinates may be out-of-bounds; boundary-safe access must be applied before querying the material buffer [G].
- **Degenerate Input:** All neighbors are air; returns null material [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_material_from_point(world_pos, voxel_size, chunk_size, material_buffer):
    # 1. Convert world point to voxel coordinates
    voxel_pos = [int(p // voxel_size) for p in world_pos]
    # 2. Find containing chunk and local vertex coordinates
    chunk_id = [v // chunk_size for v in voxel_pos]
    local_pos = [v % chunk_size for v in voxel_pos]
    # 3. Primary query
    material = material_buffer.get(chunk_id, local_pos)
    if material != 0:
        return material
    # 4. Define 6 neighbor offsets
    offsets = [(0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]
    # 5. Loop through neighbors
    for dx, dy, dz in offsets:
        n_voxel = [voxel_pos[0] + dx, voxel_pos[1] + dy, voxel_pos[2] + dz]
        n_chunk = [v // chunk_size for v in n_voxel]
        n_local = [v % chunk_size for v in n_voxel]
        n_material = material_buffer.get(n_chunk, n_local)
        if n_material != 0:
            return n_material
    # 6. Fallback
    return 0
```

## Subtopics

### Voxel Material Fetching
Retrieves material properties (albedo, metallic, roughness, transmission, IOR, emission) for a voxel `v` from multiple texture buffers, combining cached irradiance and base color data [S2, unofficial].

**Steps:**
1. Fetch albedo components: `texel0` from `u_materials` at `ivec2(0, row)`, `texel1` at `ivec2(1, row)`, `texel2` at `ivec2(2, row)`, `texel3` at `ivec2(3, row)` [S2, unofficial].
2. Compute albedo: if `texel0.a > 0.5`, multiply `voxelColor` by `to_linear(texel0.rgb)`; otherwise use `to_linear(texel0.rgb)` directly [S2, unofficial].
3. Set metallic from `texel1.x` [S2, unofficial].
4. Set roughness from `texel1.y`, clamped to `[0.02, 1.0]` [S2, unofficial].
5. Set transmission from `texel1.z` [S2, unofficial].
6. Set IOR from `texel1.w`, clamped to `max(texel1.w, 1.0)` [S2, unofficial].
7. Compute emission: if `texel3.x > 0.5`, multiply `voxelColor` by `texel2.w`; otherwise multiply `to_linear(texel2.rgb)` by `texel2.w` [S2, unofficial].

## Operating characteristics
Time and memory complexity are not given in the sources. Measured performance, scaling, strengths, limitations, and usage conditions are not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Javier-Garzo/Marching-cubes-on-Unity-3D, https://github.com/Javier-Garzo/Marching-cubes-on-Unity-3D, fetched 2026-10-26 (unofficial)
[S2] HollaFoil/Voxmat, https://github.com/HollaFoil/Voxmat, fetched 2026-10-28 (unofficial)
