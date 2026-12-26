# Voxel Face Mesh Generation

Also called: CreateTopBottomFace, Exposed Face Mesh Generation, Visible Block Faces Meshing, Voxel Face Generation, Voxel Side Face Generation

## Overview
Voxel Face Mesh Generation is a surface extraction method that converts a 3D voxel grid into a triangle mesh by emitting one quad (two triangles) for every face of a solid voxel that is exposed to empty space or a chunk boundary [S1, S3, S8, unofficial]. It solves the problem of rendering large voxel worlds efficiently by culling internal faces between adjacent solid voxels, thereby reducing vertex and index counts compared to rendering full cubes [S1, S3, S11, unofficial]. Unlike smooth surface extraction methods like Marching Cubes, it produces a blocky, axis-aligned aesthetic [S1, unofficial][S15, unofficial]. It differs from [Block Face Mesh Generation](10913-block-face-mesh-generation.md) by handling the high-level iteration and neighbor-checking logic to determine face visibility, whereas the sibling method handles the low-level geometric assembly and attribute packing for a single face [S2, S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D occupancy grid or density field. This is typically stored as a 1D array of block IDs or densities, indexed by $x + W \times (y + H \times z)$, where $W, H, D$ are chunk dimensions [S11, unofficial], though some implementations use 3D arrays [S17, unofficial].
*   **Output:** A mesh data structure containing lists of vertices (positions, normals, UVs) and indices (triangle connectivity) [S1, S2, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D array or flattened 1D array [S11, S17, unofficial]. For boundary safety, the grid is often conceptually or physically padded with a constant empty boundary (e.g., 1 voxel) on all sides [G].
*   **Face Definitions:** A constant array defining the 6 face directions [S15, unofficial]. Each entry contains: `normal` (outward-facing unit vector), `verts` (four 3D coordinates relative to the voxel's local origin), and `indices` (two sets of three indices forming triangles with consistent counter-clockwise winding) [G].
*   **MeshData:** Dynamic arrays for `vertices`, `indices`, `normals`, and `uvs` [S1, S2, unofficial].

**Numbered Steps:**
1.  **Initialization:** Create empty lists for vertices and indices [G].
2.  **Iteration:** Loop through every voxel $(x, y, z)$ in the chunk [S8, unofficial]. If the voxel is empty (Air, density below threshold, or `visible=false`), skip to the next voxel [S8, S11, unofficial].
3.  **Neighbor Check:** For each solid voxel, check its 6 immediate neighbors $(x \pm 1, y, z), (x, y \pm 1, z), (x, y, z \pm 1)$ [G].
    *   If a neighbor is out of chunk bounds, treat it as empty/visible [G].
    *   If a neighbor is empty, the face is exposed [G].
    *   *Translucency Rule:* For translucent voxels, a face is generated if the neighbor is empty; if the neighbor is opaque, the face is hidden [G].
    *   *Visibility Formula:* `face_needs_mesh(voxel, neighbor)` returns true if: `(voxel is Opaque AND neighbor is not Empty) OR (voxel is Translucent AND neighbor is Empty)` [S3, unofficial].
4.  **Face Culling:** Internal faces between two adjacent solid voxels are discarded [S1, unofficial]. This is the primary optimization.
5.  **Vertex/Quad Emission:** For each exposed face:
    *   Calculate the world position offset: $P = (x \cdot S, y \cdot S, z \cdot S)$, where $S$ is `BlockSize` [S2, unofficial].
    *   For each of the 4 vertices of the face definition:
        *   Compute world position: $V_{world} = P + v_{local}$ [S13, unofficial].
        *   Append $V_{world}$ to the vertex list [G].
        *   Append the face's normal vector to the normal list (repeated 4 times) [S2, unofficial].
        *   Compute UVs based on block type and face direction (see [Texture Atlas UV Mapping](4238-texture-atlas-uv-mapping.md)) [S2, S6, unofficial].
    *   Append 6 indices to the index list: `(base, base+1, base+2)` and `(base, base+2, base+3)`, where `base` is the current vertex count before adding the 4 new vertices [S2, S13, unofficial].
    *   Increment vertex count by 4 [S2, unofficial].
6.  **Finalization:** Upload the accumulated vertices and indices to the GPU buffer [S17, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_voxel_face_mesh(chunk_data, chunk_width, chunk_height, chunk_depth, block_size, air_block_id=0):
    """
    Generates a mesh from a voxel chunk by emitting quads for exposed faces.
    
    Args:
        chunk_data: 1D array of block IDs or densities.
        chunk_width, chunk_height, chunk_depth: Dimensions of the chunk.
        block_size: World unit size of a single voxel.
        air_block_id: Block ID representing empty space (default 0).
        
    Returns:
        vertices: List of (x, y, z) positions.
        indices: List of triangle indices.
    """
    vertices = []
    indices = []
    vertex_count = 0

    # Face definitions: (normal, vertex_offsets, winding_indices)
    # Offsets are relative to voxel corner (0,0,0). Winding ensures CCW.
    FACES = [
        {"normal": (0, 1, 0), "verts": [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)], "indices": [0, 1, 2, 0, 2, 3]}, # Up
        {"normal": (0, -1, 0), "verts": [(0, 0, 1), (0, 0, 0), (1, 0, 0), (1, 0, 1)], "indices": [0, 1, 2, 0, 2, 3]}, # Down
        {"normal": (0, 0, 1), "verts": [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], "indices": [0, 1, 2, 0, 2, 3]}, # North
        {"normal": (0, 0, -1), "verts": [(1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)], "indices": [0, 1, 2, 0, 2, 3]}, # South
        {"normal": (1, 0, 0), "verts": [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], "indices": [0, 1, 2, 0, 2, 3]}, # East
        {"normal": (-1, 0, 0), "verts": [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)], "indices": [0, 1, 2, 0, 2, 3]}  # West
    ]

    def get_block(x, y, z):
        if not (0 <= x < chunk_width and 0 <= y < chunk_height and 0 <= z < chunk_depth):
            return air_block_id
        return chunk_data[x + chunk_width * (y + chunk_height * z)]

    for z in range(chunk_depth):
        for y in range(chunk_height):
            for x in range(chunk_width):
                block_id = get_block(x, y, z)
                if block_id == air_block_id:
                    continue

                for face in FACES:
                    nx, ny, nz = face["normal"]
                    neighbor_x, neighbor_y, neighbor_z = x + nx, y + ny, z + nz
                    neighbor_block = get_block(neighbor_x, neighbor_y, neighbor_z)

                    if neighbor_block == air_block_id:
                        base_x, base_y, base_z = x * block_size, y * block_size, z * block_size
                        for vx, vy, vz in face["verts"]:
                            vertices.append((base_x + vx, base_y + vy, base_z + vz))
                        for idx in face["indices"]:
                            indices.append(vertex_count + idx)
                        vertex_count += 4

    return vertices, indices
```

**Parameters:**
*   `BlockSize`: World unit size of a single voxel. Typical value: 1.0 [S2, unofficial].
*   `AIR_BLOCK`: Magic value representing empty space. Typical value: 0 or 255 [S17, unofficial].
*   `CHUNK_SIZE`: Fixed width/depth dimension. Typical value: 16 [S17, unofficial].
*   `CHUNK_HEIGHT`: Fixed vertical dimension. Typical value: 64 [S17, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Checks:** If padding is not used, explicit checks for $x=0, x=W-1$, etc., are required to prevent out-of-bounds array access [S5, S17, unofficial].
*   **Winding Order:** Triangle winding must be consistent (CCW) to ensure correct back-face culling [S2, unofficial]. The second triangle of a quad often uses indices `(3,2,1)` relative to the base [S2, S13, unofficial].
*   **Chunk Boundaries:** Faces at chunk edges must be generated even if the neighbor chunk is not yet loaded or checked, to prevent holes [S17, unofficial].
*   **Memory Leaks:** In editor environments, modifying shared meshes can create duplicate assets [S1, unofficial]. Ensure proper disposal of old mesh objects when rebuilding chunks [S12, unofficial].

## Subtopics

### [Texture Atlas UV Mapping](4238-texture-atlas-uv-mapping.md)
This method maps block types to sub-regions of a shared texture atlas using a per-face lookup table, with correct per-direction UV inversion for winding order. A single material instance is applied to all 16 sections of a chunk.

### [Face Direction and Quad Geometry](4881-face-direction-and-quad-geometry.md)
This method defines the geometric primitives for the six axis-aligned faces of a voxel cube, generating the vertex positions, indices, normals, and UV coordinates required to render an exposed voxel face as a single quad. It solves the problem of translating discrete voxel grid coordinates and face orientations into continuous 3D mesh data suitable for standard graphics pipelines. It differs from [Block Face Mesh Generation](10913-block-face-mesh-generation.md) by focusing on the low-level geometric assembly of individual quads rather than higher-level block-type optimizations, and from [Voxel Face Mesh Generation](4212-voxel-face-mesh-generation.md) by explicitly handling the orientation logic (winding, axis permutation) for each of the six face directions.

### [Block Face Mesh Generation](10913-block-face-mesh-generation.md)
Block Face Mesh Generation generates vertex and index data for a single exposed face of a voxel block, applying block-specific geometric adjustments and packing vertex attributes for GPU consumption. It differs from its sibling [Face Direction and Quad Geometry](4881-face-direction-and-quad-geometry.md) by handling block-specific geometry modifications (like cactus insets) and attribute packing, rather than just providing generic face normals and UVs. It serves as the concrete implementation step within [Voxel Face Mesh Generation](4212-voxel-face-mesh-generation.md) that populates the mesh buffer with the final vertex and index data for a specific block instance.

### [Voxel Meshing with Smooth Lighting](10951-voxel-meshing-with-smooth-lighting.md)
Voxel Meshing with Smooth Lighting is a surface extraction algorithm that generates a single quad mesh for exposed voxel faces, populating a vertex and index buffer with positions, normals, UVs, and vertex colors for sun and block light based on face direction and block type. It distinguishes itself from flat-shaded siblings by sampling 8 neighboring voxels per face to calculate smooth lighting transitions, effectively baking ambient occlusion and gradient lighting into the vertex colors. This method handles both opaque and alpha (transparent) voxels, separating them into distinct index buffers for correct rendering order.

### [Chunk Mesh Creation](14967-chunk-mesh-creation.md)
Chunk Mesh Creation generates a surface mesh for a 3D voxel chunk by iterating over every voxel and emitting geometry only for faces adjacent to empty space or non-solid blocks. It solves the problem of rendering large voxel worlds efficiently by culling internal faces that are never visible, thereby reducing vertex and index counts. Unlike [Voxel Face Mesh Generation](4212-voxel-face-mesh-generation.md), which produces a single quad mesh for an exposed face, this method assembles these individual face meshes into a combined chunk mesh, handling inter-chunk boundaries by checking for the existence of neighboring chunks.

### [GPU Geometry Assembly and Coordinate Conversion](19349-gpu-geometry-assembly-and-coordinate-conversion.md)
This method converts raw voxel face data into typed arrays (position, normal, UV, index, color) suitable for direct upload to a GPU buffer (e.g., WebGL or WebGPU `BufferGeometry`). It solves the problem of transforming engine-internal voxel coordinates into a target graphics API coordinate system while ensuring correct triangle winding order. It differs from [Voxel Face Mesh Generation](4212-voxel-face-mesh-generation.md) by handling the coordinate system conversion and winding correction logic explicitly, whereas the parent method focuses on populating a generic `MeshData` buffer based on face direction.

### [Voxel Face Generation with Ambient Occlusion](21976-voxel-face-generation-with-ambient-occlusion.md)
This method generates a single quad mesh for an exposed voxel face, populating a `MeshData` buffer with vertices, indices, normals, UVs, tangents, and vertex colors based on face direction and block type. It distinguishes itself from sibling methods by computing diagonal ambient occlusion (AO) values from neighboring block occupancy to determine mesh topology (vertex ordering) and shading intensity, rather than relying on fixed geometry or smooth lighting approximations. It builds on [Voxel Face Mesh Generation](4212-voxel-face-mesh-generation.md) by providing the specific AO-aware logic for vertex and index generation.

## Operating characteristics
*   **Time Complexity:** $O(C^3)$ per chunk, where $C$ is the chunk dimension (e.g., 16), with exactly 6 neighbor checks and up to 6 quad emissions per voxel [S12, unofficial].
*   **Memory Complexity:** $O(C^3)$ for the voxel grid plus $O(V)$ for mesh vertices, where $V$ is proportional to the exposed surface area [S12, unofficial].
*   **Performance:** Faster than greedy quads but produces many more quads [S15, unofficial].
*   **Strengths:** Simple to implement, low memory overhead for sparse data, efficient culling of internal faces [S1, unofficial][S15, unofficial].
*   **Limitations:** Produces a blocky aesthetic, not suitable for smooth surfaces [S1, unofficial][S15, unofficial]. High vertex count for dense scenes compared to optimized meshing techniques [S15, unofficial].
*   **When to use:** Blocky voxel games, voxel art styles, simple terrain [G].
*   **When not to use:** Smooth terrain, high-fidelity graphics requiring smooth normals [S1, unofficial][S15, unofficial].

## Background
Originating from early voxel games and sandbox titles, this method is a staple in voxel engine development [G]. It is implemented in games like VoxelReach [S12, unofficial]. It is often contrasted with Marching Cubes, which generates smooth surfaces but is computationally more expensive [S1, unofficial].

## Sources
[S1] Voxels #5 - A Procedural Mesh of Voxels, https://www.youtube.com/watch?v=014EbVkuHSM, fetched 2026-10-27 (unofficial)
[S2] gera310/Godot4.6-voxel-with-Csharp-and-GDScript, https://github.com/gera310/Godot4.6-voxel-with-Csharp-and-GDScript, fetched 2026-10-26 (unofficial)
[S3] Manolo94/UE5MinecraftClone, https://github.com/Manolo94/UE5MinecraftClone, fetched 2026-10-26 (unofficial)
[S4] jameshiew/infinigen, https://github.com/jameshiew/infinigen, fetched 2026-10-27 (unofficial)
[S5] mwbryant/logic_voxels, https://github.com/mwbryant/logic_voxels, fetched 2026-10-27 (unofficial)
[S6] generatives/Wrecker, https://github.com/generatives/Wrecker, fetched 2026-10-27 (unofficial)
[S7] afonsolage/projekto, https://github.com/afonsolage/projekto, fetched 2026-10-27 (unofficial)
[S8] Unity C# Generating custom mesh for voxel terrain not loading properly, https://stackoverflow.com/questions/72852301/unity-c-generating-custom-mesh-for-voxel-terrain-not-loading-properly, fetched 2026-10-27 (unofficial)
[S9] Lensimax/VoxelEngine: Voxel Engine is game ..., https://github.com/Lensimax/VoxelEngine, fetched 2026-10-27 (unofficial)
[S10] lijiemark/floating-islands-generator, https://github.com/lijiemark/floating-islands-generator, fetched 2026-10-27 (unofficial)
[S11] Shilghter/VoxelTerrain, https://github.com/Shilghter/VoxelTerrain, fetched 2026-10-27 (unofficial)
[S12] philip2012/voxel-forge, https://github.com/philip2012/voxel-forge, fetched 2026-10-27 (unofficial)
[S13] azetheon/voxelreach-rewrite, https://github.com/azetheon/voxelreach-rewrite, fetched 2026-10-27 (unofficial)
[S14] Hunternif/VoxelArchitecture, https://github.com/Hunternif/VoxelArchitecture, fetched 2026-10-27 (unofficial)
[S15] tmenant/7D2D-Procedural-Caves, https://github.com/tmenant/7D2D-Procedural-Caves, fetched 2026-10-27 (unofficial)
[S16] visible_block_faces fn block_mesh::visible_block_faces, https://docs.rs/block-mesh/latest/block_mesh/fn.visible_block_faces.html, fetched 2026-10-27
[S17] MuffinTastic/kv6view-rs, https://github.com/MuffinTastic/kv6view-rs, fetched 2026-10-28 (unofficial)
