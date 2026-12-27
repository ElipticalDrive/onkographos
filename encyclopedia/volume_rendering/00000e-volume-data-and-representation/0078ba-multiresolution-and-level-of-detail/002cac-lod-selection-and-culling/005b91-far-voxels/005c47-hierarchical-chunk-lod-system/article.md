# Hierarchical Chunk LOD System

Also called: Octree-based Chunk LOD, Recursive Chunk LOD

## Overview
A recursive Level of Detail (LOD) system using octree-like chunk subdivision for terrain visualization, where chunks split into 8 children when close to the viewer and merge when far away, maintaining a consistent surface approximation across different distances [S1, unofficial]. It differs from [Flat blocking multi-resolution volume rendering](6428-flat-blocking-multi-resolution-volume-rendering.md) by using a strict recursive parent-child hierarchy with dynamic mesh regeneration on split/merge events, rather than flat precomputed blocks [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: viewer position, terrain density data, and configuration parameters [S1, unofficial].
*   Output: a set of active `Chunk` objects, each containing a generated mesh and renderer [S1, unofficial].

**Data Structures:**
*   `Chunk`:
    *   `position`: `Vector3Int` (grid coordinates) [S1, unofficial].
    *   `mesh`: `Mesh` (generated geometry) [S1, unofficial].
    *   `dirty`: `bool` (flag indicating mesh needs regeneration) [S1, unofficial].
    *   `densities`: `float[]` (raw voxel data for this chunk) [S1, unofficial].
    *   `lod`: `int` (current level of detail, 0 is finest) [S1, unofficial].
    *   `size`: `int` (world units per chunk side at current LOD) [S1, unofficial].
    *   `children`: `Chunk[8]` (array of child chunks, null if leaf) [S1, unofficial].
    *   `meshRenderer`, `meshCollider`: Graphics components [S1, unofficial].

**Parameters:**
*   `levelsOfDetail`: Maximum depth of the LOD hierarchy. Range: $[0, 9]$. Typical value: 4 [S1, unofficial].
*   `viewDistance`: Radius within which chunks are considered for splitting. Typical value: 500 [S1, unofficial].
*   `chunkSize`: Base resolution at highest detail (LOD 0). Range: $[2, 64]$. Typical value: 2 [S1, unofficial].

**Steps:**

1.  **Initialize Root Chunks:** Create root chunks at grid positions $(x, y, z) \times (chunkSize \ll levelsOfDetail)$ [S1, unofficial]. Set $size = chunkSize \ll levelsOfDetail$, $lod = levelsOfDetail$, and $dirty = true$ [S1, unofficial]. Assign material and collider settings [S1, unofficial].

2.  **Recursive Update:** For each active chunk, determine if it should split or merge based on viewer distance [S1, unofficial]. If $dirty$ is true, generate mesh on `densities` and set $dirty = false$ [S1, unofficial]. If chunk has children, recursively call `RequestUpdateChunk` on all children [S1, unofficial].

3.  **Split:** Create 8 children [S1, unofficial]. Each child has $size = parent.size / 2$ and $lod = parent.lod - 1$ [S1, unofficial]. Positions are offset by $childHalfLength$ in each axis direction to form an octant [S1, unofficial]. Initialize each child with the same material and collider settings [S1, unofficial].

4.  **Merge:** Recursively merge all children, destroy them, set children to null, and mark the chunk as dirty [S1, unofficial].

**Pitfalls:**
*   **Dirty Flag:** A chunk is only processed for mesh generation if $chunk.dirty$ is true [S1, unofficial]. Splitting or merging sets dirty to true [S1, unofficial]. Initial creation sets dirty to true [S1, unofficial].
*   **Recursion Depth:** The system is described as "very recursive-based," which may lead to inefficiency or complexity compared to iterative approaches [S1, unofficial].
*   **CPU Load:** The current implementation is CPU-based and may take too much CPU time for rendering [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Chunk:
    def __init__(self, position, size, lod, material, collider):
        self.position = position
        self.size = size
        self.lod = lod
        self.dirty = True
        self.children = None
        self.material = material
        self.collider = collider
        self.densities = []
        self.mesh = None

def request_update_chunk(chunk, viewer_pos, view_distance):
    close = is_close_to_viewer(chunk, viewer_pos, view_distance)
    if chunk.lod > 0 and close:
        if chunk.children is None:
            split_chunk(chunk)
        for child in chunk.children:
            request_update_chunk(child, viewer_pos, view_distance)
    else:
        if chunk.children is not None and not close:
            merge_chunk(chunk)
    if chunk.dirty:
        generate_mesh(chunk)
        chunk.dirty = False

def split_chunk(chunk):
    chunk.children = [None] * 8
    child_size = chunk.size // 2
    child_half_length = child_size / 2.0
    for i in range(8):
        child = Chunk(
            position=get_octant_position(chunk.position, i, child_half_length),
            size=child_size,
            lod=chunk.lod - 1,
            material=chunk.material,
            collider=chunk.collider
        )
        chunk.children[i] = child

def merge_chunk(chunk):
    if chunk.children is not None:
        for child in chunk.children:
            if child is not None:
                destroy_chunk(child)
    chunk.children = None
    chunk.dirty = True

def is_close_to_viewer(chunk, viewer_pos, view_distance):
    half_length = chunk.size / 2.0
    min_x, max_x = chunk.position[0] - half_length, chunk.position[0] + half_length
    min_y, max_y = chunk.position[1] - half_length, chunk.position[1] + half_length
    min_z, max_z = chunk.position[2] - half_length, chunk.position[2] + half_length
    return not (viewer_pos[0] - view_distance > max_x or viewer_pos[0] + view_distance < min_x or
                viewer_pos[1] - view_distance > max_y or viewer_pos[1] + view_distance < min_y or
                viewer_pos[2] - view_distance > max_z or viewer_pos[2] + view_distance < min_z)

def get_octant_position(parent_pos, octant_index, half_length):
    offsets = [
        (-half_length, -half_length, -half_length), (half_length, -half_length, -half_length),
        (-half_length, half_length, -half_length), (half_length, half_length, -half_length),
        (-half_length, -half_length, half_length), (half_length, -half_length, half_length),
        (-half_length, half_length, half_length), (half_length, half_length, half_length)
    ]
    ox, oy, oz = offsets[octant_index]
    return (parent_pos[0] + ox, parent_pos[1] + oy, parent_pos[2] + oz)

def generate_mesh(chunk):
    pass # Mesh generation algorithm not provided in sources [G]

def destroy_chunk(child):
    pass # Destroy child game object and components [G]
```

## Subtopics

### Chunked LOD
A method where terrain is divided into preprocessed blocks, each independently triangulated in a view-dependent manner, designed to allow geomorphing, higher GPU utilization, and paging chunks to disk [S2, unofficial]. Mismatches between adjacent meshes rendered at different levels of detail are handled by rendering skirts along the boundaries [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** The current implementation is CPU-based and may take too much CPU time for rendering [S1, unofficial].
*   **Strengths:** Simple recursive structure, view-dependent detail [S1, unofficial].
*   **Limitations:** CPU-intensive, potential for recursion depth issues, lack of texture support (suggests triplanar shader as workaround) [S1, unofficial].
*   **When to Use:** Use when interactive rates are needed for massive terrain with view-dependent detail [S1, unofficial].
*   **When Not to Use:** Avoid when CPU load is prohibitive or GPU-driven coarse LOD is preferred, as the current implementation is CPU-based and lacks texture support [S1, unofficial].

## Background
The Hierarchical Chunk LOD System is described in a terrain generator written in Unity 2019.2.15f1 [S1, unofficial]. The author notes that the recursive approach may not be the most elegant solution, suggesting potential for optimization [S1, unofficial]. The system is part of a larger terrain generation pipeline that includes player movement and density-based mesh generation [S1, unofficial].

## Sources
[S1] tcgj/terrain-generator, https://github.com/tcgj/terrain-generator, fetched 2026-10-27 (unofficial)
[S2] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
