# Voxels Grid to Mesh Conversion (Uncolored/Expanded)

Also called: Per-Voxel Mesh Generation, Raw Mesh Generation (Per-Voxel), Naive Voxel Meshing (with culling)

## Overview
This method converts a voxel grid into an expanded triangle mesh where each occupied voxel is represented as a full cube with 8 vertices and 12 triangles (6 sides, 2 triangles per side) [S2, unofficial]. Unlike [Naive Voxel Mesh Generation (All Faces)](21928-naive-voxel-mesh-generation-all-faces.md) which renders every face regardless of occlusion, this method includes boundary detection to cull faces that are internal to solid structures, rendering only those exposed to air or transparent blocks [S3, S4, unofficial]. It does not share vertices between adjacent voxels, resulting in a non-indexed or per-voxel indexed structure with significant vertex duplication [S2, unofficial].

## How it works
**Inputs:** A 3D voxel grid (array or sparse map) where each cell contains a voxel identifier (or SDF value) and potentially a color/material index. Grid dimensions $W \times H \times D$. Voxel size $s$.
**Outputs:** A mesh containing position, normal, UV, and index buffers.

**Data Structures:**
*   **Voxel Grid:** Indexed by $(x, y, z)$. Each entry has `Exists` (boolean), `BlockType` (int), `ColorIndex` (int), and optionally `SDF` (float).
*   **Vertex Buffer:** List of `VertexPositionTextureNormal` structs. Each struct contains:
    *   `Position`: `Vector3` (3 floats)
    *   `TexCoord`: `Vector2` (2 floats)
    *   `Normal`: `Vector3` (3 floats)
*   **Index Buffer:** List of integers (typically `ushort`/16-bit) [S3, unofficial].
*   **Face Definition:** 6 faces per voxel, each defined by 2 triangles.
    *   `Faces[6][4]` (Quad vertices indices relative to voxel local space):
        *   Up: `{5, 4, 7, 6}`
        *   Down: `{0, 1, 2, 3}`
        *   Forward: `{5, 6, 2, 1}`
        *   Backward: `{7, 4, 0, 3}`
        *   Right: `{6, 7, 3, 2}`
        *   Left: `{4, 5, 1, 0}`
    *   `Polygons[2][3]` (Triangles per quad): `{0, 1, 2}`, `{2, 3, 0}`
    *   `TextureCoord[2][3]`:
        *   Tri0: `{(1,1), (1,0), (0,0)}`
        *   Tri1: `{(0,0), (0,1), (1,1)}`
    *   `Vertexes[8]` (Local offsets): `(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1)` [S1, unofficial].
    *   `Normals[6]`: `(0,0,1), (0,1,0), (1,0,0), (0,0,-1), (0,-1,0), (-1,0,0)` corresponding to Back, Top, Right, Front, Bottom, Left [S2, unofficial].

**Algorithm:**

1.  **Initialization:**
    *   Create empty lists for `Vertices`, `Normals`, `UVs`, and `Indices`.
    *   Pre-allocate capacity if possible: `max_vertices = GridSize * 8`, `max_faces = GridSize * 12` (triangles) or `GridSize * 6` (quads) [S2, S3, unofficial].
    *   Define world origin offset if required (e.g., centering) [S1, unofficial].

2.  **Iteration:**
    *   Loop $x$ from $0$ to $W-1$.
    *   Loop $y$ from $0$ to $H-1$.
    *   Loop $z$ from $0$ to $D-1$.

3.  **Voxel Check:**
    *   Retrieve voxel $V$ at $(x, y, z)$.
    *   If $V$ does not exist or is empty (e.g., `Air` or SDF is infinity), skip to next voxel [S3, S4, unofficial].

4.  **Face Culling (ShouldRenderSide):**
    *   For each of the 6 faces (directions: $\pm X, \pm Y, \pm Z$):
        *   Determine neighbor coordinates $(nx, ny, nz)$.
        *   Check if neighbor is out of bounds. If so, the face is exposed (render) [S3, unofficial].
        *   If neighbor is in bounds, retrieve neighbor voxel $N$.
        *   Determine if face should render based on:
            $$ \text{Render} = !N.\text{Exists} \lor (N.\text{Transparent} \land N.\text{BlockType} \neq V.\text{BlockType}) $$
            [S3, unofficial].
            *   Note: Some implementations simplify this to "Render if neighbor is Air" [S4, unofficial].

5.  **Geometry Generation (if Render is true):**
    *   **Calculate World Position:**
        $$ P_{base} = (x \cdot s, y \cdot s, z \cdot s) $$
        [S4, unofficial].
    *   **Add Vertices:**
        *   For each of the 8 local vertices $v_i$ in `Vertexes`:
            *   $P_{world} = P_{base} + (v_i \cdot s)$
            *   If centering is enabled, subtract offset $(W \cdot s / 2, H \cdot s / 2, 0)$ [S1, unofficial].
            *   Add $P_{world}$ to `Vertices`.
            *   Add Normal $N_{face}$ (from `Normals` array based on face index) to `Normals`.
            *   Add UV. If using a texture atlas, calculate UV based on face index and color/material index. A common approach adds an offset (e.g., $(0, 128)$) and divides by atlas dimensions (e.g., $(1024, 2048)$) [S3, unofficial].
    *   **Add Indices:**
        *   Let $V_{start}$ be the index of the first vertex added for this voxel (or quad, depending on implementation granularity).
        *   For each of the 2 triangles in the face:
            *   Get 3 local vertex indices from `Polygons`.
            *   Add $V_{start} + \text{local\_idx}$ to `Indices` for each vertex.
            *   *Note:* Some implementations add 36 indices per voxel (6 faces * 2 tris * 3 verts) if all faces are rendered, or fewer if culling is applied [S4, unofficial].

6.  **Finalization:**
    *   Shrink containers to fit.
    *   Create Mesh object with Position, Normal, TexCoord, and Index buffers [S4, unofficial].
    *   Compact material indices if necessary [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxels_grid_to_mesh(grid, voxel_size, center_mesh=False):
    vertices = []
    normals = []
    uvs = []
    indices = []
    
    # Pre-calculate base offsets for the 8 corners of a voxel
    # Vertexes[8]: (0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1)
    corner_offsets = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)
    ]
    
    # Face definitions: (Normal, QuadVertexIndices, UVs_for_2_tris)
    # Normals: Back(0,0,1), Top(0,1,0), Right(1,0,0), Front(0,0,-1), Bottom(0,-1,0), Left(-1,0,0)
    # Indices correspond to corner_offsets array
    faces = [
        # Back (Z+)
        ((0, 0, 1), [5, 4, 7, 6], [((1,1),(1,0),(0,0)), ((0,0),(0,1),(1,1))]),
        # Top (Y+)
        ((0, 1, 0), [5, 4, 7, 6], [((1,1),(1,0),(0,0)), ((0,0),(0,1),(1,1))]), # Simplified UVs
        # Right (X+)
        ((1, 0, 0), [6, 7, 3, 2], [((1,1),(1,0),(0,0)), ((0,0),(0,1),(1,1))]),
        # Front (Z-)
        ((0, 0, -1), [7, 4, 0, 3], [((1,1),(1,0),(0,0)), ((0,0),(0,1),(1,1))]),
        # Bottom (Y-)
        ((0, -1, 0), [0, 1, 2, 3], [((1,1),(1,0),(0,0)), ((0,0),(0,1),(1,1))]),
        # Left (X-)
        ((-1, 0, 0), [4, 5, 1, 0], [((1,1),(1,0),(0,0)), ((0,0),(0,1),(1,1))])
    ]
    
    # Note: UVs and specific face geometry details may vary by implementation [S1, S3, unofficial]
    # The above UVs are placeholders; real implementation uses atlas offsets [S3, unofficial]

    width, height, depth = grid.dimensions()
    
    for x in range(width):
        for y in range(height):
            for z in range(depth):
                voxel = grid.get(x, y, z)
                if not voxel.exists or voxel.is_air():
                    continue
                
                base_pos = (x * voxel_size, y * voxel_size, z * voxel_size)
                
                # Centering offset
                if center_mesh:
                    base_pos = (
                        base_pos[0] - (width * voxel_size) / 2,
                        base_pos[1] - (height * voxel_size) / 2,
                        base_pos[2]
                    )
                
                for face_normal, quad_indices, tri_uvs in faces:
                    # Check neighbor
                    nx, ny, nz = x + face_normal[0], y + face_normal[1], z + face_normal[2]
                    
                    if not grid.contains(nx, ny, nz):
                        is_exposed = True
                    else:
                        neighbor = grid.get(nx, ny, nz)
                        # Render if neighbor is empty or transparent and different type
                        is_exposed = (
                            not neighbor.exists or 
                            (neighbor.transparent and neighbor.block_type != voxel.block_type)
                        )
                    
                    if is_exposed:
                        # Add 4 vertices for the quad (or 8 if generating full cube per voxel regardless of face culling logic in loop)
                        # This method generates geometry per exposed face.
                        # However, the "Expanded" definition often implies generating the full cube structure 
                        # but only adding indices for visible faces, or generating 8 vertices per voxel 
                        # and 36 indices if all faces, or fewer if culling.
                        # Based on [S2, S4, unofficial]: "generates 8 vertices... add 36 indices" (Naive) vs "exposed faces" (This method).
                        # Implementation detail: Add vertices for the 4 corners of the face.
                        
                        v_start = len(vertices)
                        
                        for i in range(4):
                            local_idx = quad_indices[i]
                            dx, dy, dz = corner_offsets[local_idx]
                            vx = base_pos[0] + dx * voxel_size
                            vy = base_pos[1] + dy * voxel_size
                            vz = base_pos[2] + dz * voxel_size
                            
                            vertices.append((vx, vy, vz))
                            normals.append(face_normal)
                            # UV calculation placeholder [S3, unofficial]
                            uvs.append((0.0, 0.0)) 
                        
                        # Add 2 triangles (6 indices)
                        # Tri 0: 0, 1, 2
                        # Tri 1: 2, 3, 0
                        indices.extend([v_start, v_start + 1, v_start + 2])
                        indices.extend([v_start + 2, v_start + 3, v_start])

    return Mesh(vertices, normals, uvs, indices)
```

## Subtopics

### [RealityKit Voxel Mesh Generation](8784-realitykit-voxel-mesh-generation.md)
Generates a single `MeshResource` from an array of voxel positions and colors to render ~1M voxels in real time, avoiding the per-entity overhead of instantiating individual `ModelEntity` objects. Unlike [Naive Voxel Mesh Generation (All Faces)](21928-naive-voxel-mesh-generation-all-faces.md) which may imply separate entity management or simpler buffer structures, this method explicitly constructs a unified `MeshDescriptor` with contiguous buffers for positions, normals, UVs, and indices, managed via `RenderMeshPool` for efficient GPU upload and lifecycle management.

### [Naive Voxel Mesh Generation (All Faces)](21928-naive-voxel-mesh-generation-all-faces.md)
This method generates a mesh representation of a voxel grid by iterating through every voxel and explicitly constructing geometry for all six faces, regardless of whether the face is exposed to empty space or occluded by a neighbor. It serves as the baseline implementation for converting a voxel grid into an expanded mesh, contrasting with optimized approaches that cull internal faces.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels in the grid. Each voxel is visited once, and up to 6 faces are processed.
*   **Memory Complexity:** $O(N)$ for the output mesh. Since vertices are not shared, the vertex count is $8 \times N_{occupied}$ and index count is $36 \times N_{occupied}$ (if all faces) or less with culling. This results in high memory usage compared to shared-vertex approaches.
*   **Performance:** Rendering full cubes for every exposed voxel causes visual artifacts at chunk edges if boundary detection is incorrect [S4, unofficial]. Using linked lists for vertices and indices causes poor locality of reference and significant Garbage Collection stress [S4, unofficial].
*   **Strengths:** Simple to implement; handles non-uniform voxel types and transparency logic easily; no vertex sharing complexity.
*   **Limitations:** High vertex count leads to large mesh sizes and potential GPU memory pressure; poor cache locality if not using contiguous arrays; overdraw if transparent faces are rendered without depth sorting.
*   **When to use:** Small voxel counts, prototyping, or when per-voxel material variation is critical and shared-vertex color blending is undesirable.
*   **When not to use:** Large-scale voxel worlds (e.g., Minecraft-scale) where vertex count and draw calls become prohibitive.

## Background
This method is a fundamental technique in voxel-based game engines and 3D modeling tools. It is often the first step in converting voxel data (e.g., from a sculpting tool or procedural generator) into a renderable mesh. Variations exist in how "exposed" is defined (simple air check vs. complex transparency/material checks) and how the mesh buffers are managed (linked lists vs. pre-allocated arrays) [S1, S3, S4, unofficial]. The approach is closely related to the "Marching Cubes" algorithm but operates on a discrete grid rather than an implicit surface, resulting in a blocky aesthetic.

## Sources
[S1] mik14a/VOX4U, https://github.com/mik14a/VOX4U, fetched 2026-10-26 (unofficial)
[S2] bigmat18/cuda-mesh-voxelization, https://github.com/bigmat18/cuda-mesh-voxelization, fetched 2026-10-26 (unofficial)
[S3] generatives/Wrecker, https://github.com/generatives/Wrecker, fetched 2026-10-27 (unofficial)
[S4] Voxel Engine optimization, https://codereview.stackexchange.com/questions/90243, fetched 2026-10-30 (unofficial)
