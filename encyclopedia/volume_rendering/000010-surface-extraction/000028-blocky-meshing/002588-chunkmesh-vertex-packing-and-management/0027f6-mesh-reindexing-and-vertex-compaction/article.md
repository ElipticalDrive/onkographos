# Mesh Reindexing and Vertex Compaction

Also called: Mesh Simplification via Vertex Deduplication, Shared Vertex Mesh Construction, Vertex Compaction, compactVertices

## Overview
Mesh Reindexing and Vertex Compaction is a mesh construction technique that ensures vertices are reused across adjacent faces to prevent rasterization gaps [S1, unofficial]. It solves the problem where duplicating vertices per face causes the GPU rasterizer to treat adjacent faces as discrete objects, leading to floating-point precision failures that leave gaps visible as the clear color [S1, unofficial]. Unlike [Voxel Face Meshing with Packed Attributes](4153-voxel-face-meshing-with-packed-attributes.md), which focuses on attribute layout, or [Chunk Mesh Data Structure & Buffer Update](4182-chunk-mesh-data-structure-buffer-update.md), which handles buffer management, this method specifically remaps indices to enforce vertex sharing [S1, S2, unofficial]. It differs from [Alpha/Translucent Block Rendering](4860-alpha-translucent-block-rendering.md) by addressing geometric continuity rather than transparency sorting [S1, unofficial].

## How it works
**Inputs:** A mesh object containing a position buffer, an index collection, and optional attribute buffers (normals, texcoords, custom attributes) [S2, unofficial]. The mesh may use implicit or explicit indices [S2, unofficial].
**Outputs:** The same mesh object with compacted position and attribute buffers and remapped indices [S2, unofficial].

**Data Structures:**
- `mPositions`: Array of vertex positions. Size $N_{old}$ [S2, unofficial].
- `mIndexCollection`: Collection of indices referencing `mPositions` [S2, unofficial].
- `mNormals`, `mTexCoords`, `mMesh->getAttributes()`: Optional attribute arrays [S2, unofficial].
- `used`: Boolean vector of size $N_{old}$ [S2, unofficial].
- `remap`: Integer vector of size $N_{old}$, mapping old indices to new compacted indices [S2, unofficial].
- `newPositions`, `newNormals`, etc.: Temporary arrays for compacted data [S2, unofficial].

**Steps:**
1. **Check Implicit Indices:** If the mesh uses implicit indices, return immediately [S2, unofficial].
2. **Mark Used Vertices:** Iterate over `mIndexCollection`. For each index, extract its vertex component and mark `used[vi] = true` if within bounds [S2, unofficial].
3. **Build Remap Table:** Initialize `remap` with a sentinel value (`-1`). Iterate $j$ from 0 to $N_{old}-1$. If `used[j]` is true, assign `remap[j] = new_index_count` and increment `new_index_count` [S2, unofficial].
4. **Compact Positions:** Create `newPositions` of size `new_index_count`. Iterate $j$ from 0 to $N_{old}-1$. If `remap[j]` is not the sentinel, copy `mPositions[j]` to `newPositions[remap[j]]`. Update `mPositions` with `newPositions` [S2, unofficial].
5. **Compact Attributes:** For each attribute buffer (normals, texcoords, custom attributes): Check if the attribute size equals $N_{old}$. If not, skip it. Create a new attribute array of size `new_index_count`, preserving component count and format. Iterate $j$ from 0 to $N_{old}-1$. If `remap[j]` is not the sentinel, copy `attribute[j]` to `newAttribute[remap[j]]`. Update the mesh attribute with the new array [S2, unofficial].
6. **Remap Indices:** Iterate over `mIndexCollection`. For each index, update its vertex component to `remap[i]` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compact_vertices(mesh):
    # Step 1: Check implicit indices
    if mesh.has_implicit_indices():
        return

    # Step 2: Mark referenced vertices
    num_old_vertices = mesh.positions.size()
    used = [False] * num_old_vertices
    for idx in mesh.index_collection:
        vi = idx[0]
        if vi < num_old_vertices:
            used[vi] = True

    # Step 3: Build remap table
    remap = [-1] * num_old_vertices
    new_index_count = 0
    for old_index in range(num_old_vertices):
        if used[old_index]:
            remap[old_index] = new_index_count
            new_index_count += 1

    # Step 4: Compact positions
    new_positions = [None] * new_index_count
    for old_index in range(num_old_vertices):
        if remap[old_index] != -1:
            new_positions[remap[old_index]] = mesh.positions[old_index]
    mesh.set_values(new_positions)

    # Step 5: Compact attributes
    # Normals
    if mesh.normals.size() == num_old_vertices:
        new_normals = [None] * new_index_count
        for old_index in range(num_old_vertices):
            if remap[old_index] != -1:
                new_normals[remap[old_index]] = mesh.normals[old_index]
        mesh.normals.set_values(new_normals)

    # TexCoords
    if mesh.tex_coords.size() == num_old_vertices:
        new_tex_coords = [None] * new_index_count
        for old_index in range(num_old_vertices):
            if remap[old_index] != -1:
                new_tex_coords[remap[old_index]] = mesh.tex_coords[old_index]
        mesh.tex_coords.set_values(new_tex_coords)

    # Custom Attributes
    for ia, attr in enumerate(mesh.get_attributes()):
        if attr.size() == num_old_vertices:
            new_attr = [None] * new_index_count
            for old_index in range(num_old_vertices):
                if remap[old_index] != -1:
                    new_attr[remap[old_index]] = attr[old_index]
            mesh.attributes[ia] = new_attr

    # Step 6: Remap indices
    for idx in mesh.index_collection:
        idx[0] = remap[idx[0]]
```

**Parameters:**
- Sentinel Value: `-1` or `std::size_t(-1)` [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Implicit Indices:** The method returns early if indices are implicit to avoid undefined behavior [S2, unofficial].
- **Misaligned Attributes:** Attributes not aligned with the position buffer size are skipped to prevent data corruption [S2, unofficial].
- **Floating-Point Gaps:** Duplicating vertices per face causes rasterization gaps due to floating-point limitations [S1, unofficial].

## Subtopics

### Dynamic Mesh Buffer Sizing / Unused Vertex Removal
A mesh optimization technique that eliminates pre-allocated empty vertex/triangle arrays by removing unused vertices and assigning a tightly packed array to the mesh [S3, unofficial]. It is chosen when chunk meshes are created programmatically with sparse geometry, such as in voxel terrain generation [S3, unofficial]. It differs from standard compaction by focusing on removing entirely unused vertices from a pre-allocated buffer rather than just deduplicating shared ones [S3, unofficial]. Pitfall: Pre-allocating fixed-size arrays leaves most space empty, causing severe memory and rendering overhead [S3, unofficial]. In a Minecraft-like project, reducing vertices from 780K to ~20K decreased frame time from 50ms to 0.1ms and RAM from ~10GB to 120MB [S3, unofficial].

## Operating characteristics
**Time Complexity:** Not given in the sources. The method iterates through indices to mark used vertices, then through vertices to build the remap table and compact data, and finally through indices to remap them [S2, unofficial].
**Memory Complexity:** Not given in the sources. The method uses temporary arrays (`used`, `remap`, `newPositions`, etc.) proportional to the vertex count [S2, unofficial].
**Measured Performance:** In a voxel terrain project, compacting vertices from 780K to ~20K reduced frame time from 50ms to 0.1ms and RAM from ~10GB to 120MB [S3, unofficial].
**Strengths:** Eliminates rasterization gaps by ensuring shared geometry uses single vertices [S1, unofficial]. Reduces memory usage and rendering overhead by removing unused vertices [S3, unofficial].
**Limitations:** Does not operate on implicit indices [S2, unofficial]. Attributes must be aligned with position buffer size [S2, unofficial].
**When to Use:** When mesh artifacts due to floating-point precision are visible, or when memory usage is high due to sparse geometry [S1, S3, unofficial].
**When Not to Use:** When using implicit indices [S2, unofficial].

## Background
The technique addresses artifacts visible in voxel engines where sky pixels shine through gaps between faces [S1, unofficial]. Minecraft uses RLE-based columnar meshes to reduce these artifacts, but they still occur at column boundaries [S1, unofficial]. The specific implementation details are derived from scientific visualization code [S2, unofficial] and community discussions on voxel rendering performance [S3, unofficial].

## Sources
[S1] Voxel engine artifacts, https://gamedev.stackexchange.com/questions/51173/voxel-engine-artifacts, fetched 2026-10-26 (unofficial)
[S2] naeemsharif-ai/scientific-visualization, https://github.com/naeemsharif-ai/scientific-visualization, fetched 2026-10-26 (unofficial)
[S3] Unity: Help needed with rendering voxels and performance, https://stackoverflow.com/questions/62335702/unity-help-needed-with-rendering-voxels-and-performance, fetched 2026-10-26 (unofficial)
