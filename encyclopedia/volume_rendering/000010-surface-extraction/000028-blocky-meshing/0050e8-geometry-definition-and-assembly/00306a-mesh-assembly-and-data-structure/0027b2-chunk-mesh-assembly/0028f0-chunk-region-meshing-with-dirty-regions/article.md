# Chunk Region Meshing with Dirty Regions

Also called: Dirty Cell Meshing, Local Region Update (Incremental Meshing), meshChunkRegion

## Overview
Chunk Region Meshing with Dirty Regions is an incremental surface extraction method that generates geometry for a voxel chunk by processing only a specified subset of "dirty" cells, while consulting the complete chunk and neighbor data for visibility, ambient occlusion, and fluid interactions [S1, unofficial]. It solves the performance bottleneck of full-chunk remeshing by decoupling geometry updates from frame rendering, ensuring that only modified regions trigger expensive mesh assembly [S2, unofficial].

## How it works
The method implements the `meshChunkRegion` API, which accepts a chunk-local half-open `dirtyRegion` to perform incremental meshing updates [S1, unofficial]. It returns an `ownedRegion` containing the new geometry, which the caller replaces in the previous buffer for that region [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   `chunk`: The voxel data structure for the current chunk.
*   `neighbors`: Adjacent chunk voxel data, required for boundary visibility and ambient occlusion (AO) calculations [S1, unofficial].
*   `dirtyRegion`: A chunk-local half-open axis-aligned bounding box defined by `min` and `max` coordinates.
    *   X and Z ranges: `[FIRST_INDEX, CHUNK_SIZE)` [S1, unofficial].
    *   Y range: `[FIRST_INDEX, height)` [S1, unofficial].
*   `lookupTables`: Pre-computed tables for special blocks, layers, fluids, and cross-plants [S1, unofficial].
*   `push`: A callback function to collect mesh layers [S1, unofficial].

**Outputs:**
*   `result`: An object containing:
    *   `dirtyRegion`: The input `MeshRegion`.
    *   `ownedRegion`: A `MeshRegion` representing the output scope. This region includes a 1-cell halo around the `dirtyRegion` for face culling, AO, and fluid corner reads, clamped at chunk boundaries [S1, unofficial].
    *   `layers`: An object with keys `crossPlants`, `fluids`, `opaque`, `specialBlocks`, `transparentSolid`, and `water`, each containing an array of mesh data [S1, unofficial].

### Data Structures
*   **Chunk Data**: Typically a 3D array or flattened buffer of block IDs/types. `CHUNK_SIZE` is a constant defining width/depth (implied 16 in Minecraft-like contexts) [S1, unofficial].
*   **MeshRegion**: Defines a 3D bounding box. The `ownedRegion` expands the `dirtyRegion` by 1 cell in all directions, intersected with chunk bounds [S1, unofficial].
*   **Greedy Mesh Mask**: A `Uint32Array` used to track processed cells during greedy meshing to prevent duplicate quad generation [S1, unofficial].
*   **Light Mask**: A data structure storing light levels for cells, used to determine face visibility and AO [S1, unofficial].

### Steps
1.  **Validate Inputs**: Check that chunk views and neighbor data are valid [S1, unofficial].
2.  **Normalize Dirty Region**: Clamp `dirtyRegion.min` and `dirtyRegion.max` to valid bounds:
    *   $x, z \in [\text{FIRST\_INDEX}, \text{CHUNK\_SIZE})$ [S1, unofficial].
    *   $y \in [\text{FIRST\_INDEX}, \text{height})$ [S1, unofficial].
3.  **Check Empty Region**: If `dirtyRegion.min[axis] >= dirtyRegion.max[axis]` for any axis, return an empty mesh result with empty layers [S1, unofficial].
4.  **Retrieve Lookup Tables**: Load data for special blocks, layers, fluids, and cross-plants [S1, unofficial].
5.  **Mesh Special Blocks**: Process special block types within the `dirtyRegion` using the lookup tables and push results to the sink [S1, unofficial].
6.  **Mesh Fluid Surfaces**: Process fluid blocks within the `dirtyRegion`, handling variable-height geometry, and push results to the sink [S1, unofficial].
7.  **Create Sink**: Initialize a sink for collecting mesh layers [S1, unofficial].
8.  **Generate Light Masks**: Compute light masks for the required cells in the `ownedRegion` (including halo) [S1, unofficial].
9.  **Initialize Greedy Meshing**: Create a `Uint32Array` mask for greedy meshing, initialized to zero [S1, unofficial].
10. **Mesh Faces**: Iterate through the `dirtyRegion` to generate opaque and transparent solid faces, using the chunk data, fluid data, light mask, lookup tables, greedy mask, neighbors, plants data, and Y limit to determine face visibility and merge quads [S1, unofficial]. Push generated faces to the `layers` sink [S1, unofficial].
11. **Return Result**: Construct and return the `result` object containing the `dirtyRegion`, `ownedRegion`, and populated `layers` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def meshChunkRegion(chunk, neighbors, dirtyRegion, lookupTables, push):
    FIRST_INDEX = 0
    CHUNK_SIZE = 16
    height = 256

    # 1. Validate inputs
    if not (0 <= dirtyRegion.min.x < dirtyRegion.max.x <= CHUNK_SIZE):
        raise ValueError("Invalid chunk views or neighbor data")

    # 2. Normalize dirty region
    min_x = max(dirtyRegion.min.x, FIRST_INDEX)
    max_x = min(dirtyRegion.max.x, CHUNK_SIZE)
    min_y = max(dirtyRegion.min.y, FIRST_INDEX)
    max_y = min(dirtyRegion.max.y, height)
    min_z = max(dirtyRegion.min.z, FIRST_INDEX)
    max_z = min(dirtyRegion.max.z, CHUNK_SIZE)

    # 3. Check empty region
    if min_x >= max_x or min_y >= max_y or min_z >= max_z:
        return {
            "dirtyRegion": dirtyRegion,
            "layers": {"crossPlants": [], "fluids": [], "opaque": [], "specialBlocks": [], "transparentSolid": [], "water": []},
            "ownedRegion": {"min": (FIRST_INDEX, FIRST_INDEX, FIRST_INDEX), "max": (FIRST_INDEX, FIRST_INDEX, FIRST_INDEX)}
        }

    # 4. Retrieve lookup tables
    special_lookup = lookupTables.specialBlocks
    fluid_lookup = lookupTables.fluids
    plant_lookup = lookupTables.plants

    # 5. Mesh special blocks
    for x in range(min_x, max_x):
        for y in range(min_y, max_y):
            for z in range(min_z, max_z):
                block = chunk[x][y][z]
                if block in special_lookup:
                    push("specialBlocks", _mesh_special_block(x, y, z, block, special_lookup))

    # 6. Mesh fluid surfaces
    for x in range(min_x, max_x):
        for y in range(min_y, max_y):
            for z in range(min_z, max_z):
                block = chunk[x][y][z]
                if block in fluid_lookup:
                    push("fluids", _mesh_fluid_surface(x, y, z, block, fluid_lookup, neighbors))

    # 7. Create sink for collecting mesh layers (managed by push callback)

    # 8. Generate light masks for required cells
    light_mask = {}
    for x in range(min_x, max_x):
        for y in range(min_y, max_y):
            for z in range(min_z, max_z):
                light_mask[(x, y, z)] = _compute_light(chunk, neighbors, x, y, z)

    # 9. Initialize Uint32Array mask for greedy meshing
    greedy_mask = {}
    for x in range(min_x, max_x):
        for y in range(min_y, max_y):
            for z in range(min_z, max_z):
                greedy_mask[(x, y, z)] = 0

    # 10. Mesh all faces
    for x in range(min_x, max_x):
        for y in range(min_y, max_y):
            for z in range(min_z, max_z):
                block = chunk[x][y][z]
                if greedy_mask[(x, y, z)]:
                    continue
                _generate_greedy_quads(x, y, z, block, chunk, neighbors, light_mask, greedy_mask, plant_lookup, fluid_lookup, push)

    # 11. Return result
    owned_min_x = max(min_x - 1, FIRST_INDEX)
    owned_max_x = min(max_x + 1, CHUNK_SIZE)
    owned_min_y = max(min_y - 1, FIRST_INDEX)
    owned_max_y = min(max_y + 1, height)
    owned_min_z = max(min_z - 1, FIRST_INDEX)
    owned_max_z = min(max_z + 1, CHUNK_SIZE)

    return {
        "dirtyRegion": dirtyRegion,
        "layers": push.get_layers(),
        "ownedRegion": {"min": (owned_min_x, owned_min_y, owned_min_z), "max": (owned_max_x, owned_max_y, owned_max_z)}
    }

def _mesh_special_block(x, y, z, block, lookup):
    # Sources do not specify exact special block meshing logic [G]
    return []

def _mesh_fluid_surface(x, y, z, block, lookup, neighbors):
    # Sources do not specify exact fluid surface meshing logic [G]
    return []

def _compute_light(chunk, neighbors, x, y, z):
    # Standard light propagation from chunk and neighbor data [G]
    return 15

def _generate_greedy_quads(x, y, z, block, chunk, neighbors, light_mask, greedy_mask, plant_lookup, fluid_lookup, push):
    # Greedy meshing merges planar faces into quads, using halo for reads but only outputting dirty region cells [S1, unofficial]
    # Sources do not specify exact greedy algorithm implementation [G]
    pass
```

### Parameters
*   `CHUNK_SIZE`: Constant defining the width/depth of the chunk. Typically 16 in Minecraft-like implementations [S1, unofficial].
*   `FIRST_INDEX`: The starting index of the chunk, typically 0 [G].
*   `height`: The vertical extent of the chunk, typically 256 or 64 depending on the world configuration [G].

### Edge Cases and Pitfalls
*   **Empty Region**: If the `dirtyRegion` is empty (min >= max in any axis), the function must return an empty mesh result with empty layers to maintain API consistency with `meshChunk` [S1, unofficial].
*   **Halo Influence**: The 1-cell halo in the `ownedRegion` influences reads for visibility and AO but never owns or contributes output cells [S1, unofficial].
*   **Greedy Meshing Integrity**: Do not splice greedy full-chunk mesh quads mid-process [S1, unofficial].
*   **Precision**: Ensure that coordinate normalization and halo clamping are handled correctly to avoid out-of-bounds memory access in neighbor lookups [S1, unofficial].

## Subtopics

### [Mesh Generation & Entity Spawning Pipeline](4407-mesh-generation-entity-spawning-pipeline.md)
This pipeline orchestrates the asynchronous generation of triangle-list meshes from voxel data and their subsequent instantiation as renderable entities in a game engine. It solves the problem of decoupling expensive geometry computation from the main render loop, ensuring frame-rate stability by batching mesh creation and controlling entity spawn rates. Unlike synchronous meshing, this method manages dependencies on neighbor chunks to ensure face consistency, deferring requests until all required context is available.

## Operating characteristics
*   **Time Complexity**: Proportional to the volume of the `dirtyRegion` plus the cost of neighbor lookups for the halo. Significantly faster than full-chunk meshing when the dirty region is small [S1, unofficial][S2, unofficial].
*   **Memory Complexity**: Proportional to the size of the `ownedRegion` for the greedy mask and light mask, plus the output mesh data [S1, unofficial].
*   **Performance**: Meshing only dirty chunks reduces triangle count by approximately 100x compared to rendering individual blocks, as meshing merges planar vertices into planes and removes internal walls [S2, unofficial].
*   **Strengths**: Efficient for dynamic worlds with frequent small changes. Maintains visual consistency by consulting neighbors for boundary faces [S1, unofficial].
*   **Limitations**: Requires careful management of dirty regions and neighbor dependencies. Not suitable for static worlds where full-chunk meshing might be more efficient due to lower overhead [S2, unofficial].
*   **When to Use**: Use when the world is dynamic and only small portions change frequently. Avoid when changes are global or when the overhead of managing dirty regions outweighs the benefits [S2, unofficial].

## Background
Chunk-based meshing originated as a solution to the performance limitations of rendering individual block objects in voxel-based games like Minecraft [S2, unofficial]. Early implementations rendered each block as a separate 3D object, resulting in excessive triangle counts and draw calls [S2, unofficial]. The technique evolved to divide the world into chunks and generate 3D geometries only for modified (dirty) chunks, significantly reducing rendering overhead [S2, unofficial]. The `meshChunkRegion` API is a specific implementation detail found in modern Minecraft-like meshing libraries, such as those used in the `nerima-games/mc-meshing` project [S1, unofficial].

## Sources
[S1] nerima-games/mc-meshing, https://github.com/nerima-games/mc-meshing, fetched 2026-10-28 (unofficial)
[S2] How to optimize my minecraft clone #3 - Questions - three.js forum, https://discourse.threejs.org/t/how-to-optimize-my-minecraft-clone-3/82557, fetched 2026-10-30 (unofficial)
