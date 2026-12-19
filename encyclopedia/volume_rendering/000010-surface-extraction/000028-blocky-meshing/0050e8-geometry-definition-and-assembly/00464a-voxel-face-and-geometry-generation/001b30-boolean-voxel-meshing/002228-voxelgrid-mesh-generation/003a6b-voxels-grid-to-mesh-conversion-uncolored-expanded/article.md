# Voxels Grid to Mesh Conversion (Uncolored/Expanded)

Also called: Per-Voxel Mesh Generation, Raw Mesh Generation (Per-Voxel), Naive Voxel Meshing (with culling)

## Overview
This method converts a voxel grid into an expanded triangle mesh where each occupied voxel that has at least one exposed face is represented as a full cube with 8 vertices and 12 triangles (6 sides, 2 triangles per side) [S1, S2, S4, unofficial]. Unlike [Naive Voxel Mesh Generation (All Faces)](21928-naive-voxel-mesh-generation-all-faces.md) which renders every face regardless of occlusion, this method skips fully internal voxels entirely, generating a complete cube mesh only for voxels adjacent to air or transparent blocks [S3, S4, unofficial]. It does not share vertices between adjacent voxels, resulting in a non-indexed or per-voxel indexed structure with significant vertex duplication [S2, unofficial].

## How it works
**Inputs:** A 3D voxel grid indexed by $(x, y, z)$ where each cell contains an `Exists` flag, `BlockType`, `Transparent` flag, and optionally an SDF value or color index [S2, S3, S4, unofficial]. Grid dimensions are $W \times H \times D$ and voxel size is $s$ [S1, S4, unofficial].
**Outputs:** A mesh containing contiguous buffers for Position (3 floats), Normal (3 floats), TexCoord (2 floats), and Index (3 ints, typically `ushort`) [S3, S4, unofficial].

**Data Structures:**
*   **Voxel Grid:** Indexed by $(x, y, z)$. Each entry has `Exists` (boolean), `BlockType` (int), `Transparent` (boolean), and optionally `SDF` (float) [S2, S3, unofficial].
*   **Vertex Buffer:** List of `VertexPositionTextureNormal` structs containing `Position` (Vector3), `TexCoord` (Vector2), and `Normal` (Vector3) [S3, unofficial].
*   **Index Buffer:** List of `ushort` integers [S3, unofficial].
*   **Face Definition:** 6 faces per voxel, each defined by 2 triangles [S1, S2, unofficial].
    *   `Vertexes[8]` (Local offsets): `(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1)` [S1, unofficial].
    *   `Faces[6][4]` (Quad vertex indices relative to `Vertexes`): Up=`{5,4,7,6}`, Down=`{0,1,2,3}`, Forward=`{5,6,2,1}`, Backward=`{7,4,0,3}`, Right=`{6,7,3,2}`, Left=`{4,5,1,0}` [S1, unofficial].
    *   `Polygons[2][3]` (Triangles per quad): `{0,1,2}`, `{2,3,0}` [S1, unofficial].
    *   `TextureCoord[2][3]`: Tri0=`{(1,1),(1,0),(0,0)}`, Tri1=`{(0,0),(0,1),(1,1)}` [S1, unofficial].
    *   `Normals[6]`: `(0,0,1), (0,1,0), (1,0,0), (0,0,-1), (0,-1,0), (-1,0,0)` corresponding to Back, Top, Right, Front, Bottom, Left [S2, unofficial].

**Algorithm:**

1.  **Initialization:**
    *   Create empty lists for `Vertices`, `Normals`, `UVs`, and `Indices` [S4, unofficial].
    *   Pre-allocate capacity: `max_vertices = GridSize * 8`, `max_faces = GridSize * 6` (reserving space for 6 faces per voxel, where each face comprises 2 triangles) [S2, S3, unofficial].
    *   Define world origin offset if centering is enabled [S1, unofficial].

2.  **Iteration:**
    *   Loop $x$ from $0$ to $W-1$.
    *   Loop $y$ from $0$ to $H-1$.
    *   Loop $z$ from $0$ to $D-1$.

3.  **Voxel Check:**
    *   Retrieve voxel $V$ at $(x, y, z)$ [S3, unofficial].
    *   If $V$ does not exist (`voxel.Exists is false`) or its SDF value is infinity, skip to the next voxel [S2, S3, unofficial].

4.  **Face Culling (ShouldRenderSide):**
    *   For each of the 6 faces (directions: $\pm X, \pm Y, \pm Z$):
        *   Determine neighbor coordinates $(nx, ny, nz)$ [S3, unofficial].
        *   Check if neighbor is out of bounds. If so, the side is considered exposed (render) [S3, unofficial].
        *   If neighbor is in bounds, retrieve neighbor voxel $N$ [S3, unofficial].
        *   Determine if face should render based on:
            $$ \text{Render} = !N.\text{Exists} \lor (N.\text{Transparent} \land N.\text{BlockType} \neq V.\text{BlockType}) $$
            [S3, unofficial].
            *   Some implementations simplify this to "Render if neighbor is Air" [S4, unofficial].

5.  **Geometry Generation (if exposed):**
    *   If at least one face is exposed, generate a full cube mesh for the voxel [S1, S4, unofficial].
    *   **Calculate World Position:**
        $$ P_{base} = (x \cdot s, y \cdot s, z \cdot s) $$
        [S4, unofficial].
    *   **Add Vertices:**
        *   For each of the 8 local vertices $v_i$ in `Vertexes`:
            *   $P_{world} = P_{base} + (v_i \cdot s)$
            *   If centering is enabled, subtract offset $(W \cdot s / 2, H \cdot s / 2, 0)$ [S1, unofficial].
            *   Add $P_{world}$ to `Vertices`.
            *   Add Normal $N_{face}$ (from `Normals` array based on face index) to `Normals` [S2, unofficial].
            *   Add UV. If using a texture atlas, calculate UV by adding an offset of $(0, 128)$ to the side-specific texcoords, then dividing by the atlas dimensions $(1024, 2048)$ [S3, unofficial].
    *   **Add Indices:**
        *   Let $V_{start}$ be the index of the first vertex added for this voxel [S4, unofficial].
        *   For each of the 6 faces:
            *   For each of the 2 triangles in the face:
                *   Get 3 local vertex indices from `Polygons` [S1, unofficial].
                *   Add $V_{start} + \text{local\_idx}$ to `Indices` for each vertex [S4, unofficial].
                *   This adds 36 indices per exposed voxel (6 faces $\times$ 2 tris $\times$ 3 verts) [S4, unofficial].

6.  **Finalization:**
    *   Shrink containers to fit [S2, unofficial].
    *   Create Mesh object with Position, Normal, TexCoord, and Index buffers [S4, unofficial].
    *   Compact material indices if necessary [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Mesh:
    def __init__(self, vertices, normals, uvs, indices):
        self.vertices = vertices
        self.normals = normals
        self.uvs = uvs
        self.indices = indices

def voxels_grid_to_mesh(grid, voxel_size, width, height, depth, center_mesh=False):
    vertices = []
    normals = []
    uvs = []
    indices = []

    # Pre-allocate capacity based on grid dimensions [S2, S3, unofficial]
    max_vertices = width * height * depth * 8
    max_faces = width * height * depth * 6
    vertices.reserve(max_vertices)
    normals.reserve(max_vertices)
    uvs.reserve(max_vertices)
    indices.reserve(max_faces * 6)

    # Local vertex offsets for a unit cube [S1, unofficial]
    corner_offsets = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)
    ]

    # Face definitions: (Normal, QuadVertexIndices, TriIndices) [S1, unofficial]
    # Normals: Back(0,0,1), Top(0,1,0), Right(1,0,0), Front(0,0,-1), Bottom(0,-1,0), Left(-1,0,0) [S2, unofficial]
    faces = [
        ((0, 0, 1), [5, 4, 7, 6], [[0, 1, 2], [2, 3, 0]]),
        ((0, 1, 0), [5, 4, 7, 6], [[0, 1, 2], [2, 3, 0]]),
        ((1, 0, 0), [6, 7, 3, 2], [[0, 1, 2], [2, 3, 0]]),
        ((0, 0, -1), [7, 4, 0, 3], [[0, 1, 2], [2, 3, 0]]),
        ((0, -1, 0), [0, 1, 2, 3], [[0, 1, 2], [2, 3, 0]]),
        ((-1, 0, 0), [4, 5, 1, 0], [[0, 1, 2], [2, 3, 0]])
    ]

    # UV texture coordinates for the two triangles per face [S1, unofficial]
    tri_uvs = [
        ((1, 1), (1, 0), (0, 0)),
        ((0, 0), (0, 1), (1, 1))
    ]

    for x in range(width):
        for y in range(height):
            for z in range(depth):
                voxel = grid[x, y, z]
                if not voxel.exists or voxel.is_air():
                    continue

                # Check if at least one face is exposed [S3, S4, unofficial]
                is_exposed = False
                for dx, dy, dz in [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]:
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if not (0 <= nx < width and 0 <= ny < height and 0 <= nz < depth):
                        is_exposed = True
                        break
                    neighbor = grid[nx, ny, nz]
                    if not neighbor.exists or (neighbor.transparent and neighbor.block_type != voxel.block_type):
                        is_exposed = True
                        break

                if not is_exposed:
                    continue

                # Generate full cube for this exposed voxel [S1, S2, S4, unofficial]
                v_start = len(vertices)
                for i in range(8):
                    ox, oy, oz = corner_offsets[i]
                    vx = x * voxel_size + ox * voxel_size
                    vy = y * voxel_size + oy * voxel_size
                    vz = z * voxel_size + oz * voxel_size
                    if center_mesh:
                        vx -= (width * voxel_size) * 0.5
                        vy -= (height * voxel_size) * 0.5
                    vertices.append((vx, vy, vz))
                    uvs.append((0.0, 0.0))

                # Add 12 triangles (6 sides, 2 triangles per side) [S2, S4, unofficial]
                for face_normal, quad_indices, tri_indices in faces:
                    normals.append(face_normal)
                    normals.append(face_normal)
                    for tri in tri_indices:
                        for local_idx in tri:
                            indices.append(v_start + local_idx)

    # Shrink containers to fit [S2, unofficial]
    vertices.shrink_to_fit()
    normals.shrink_to_fit()
    uvs.shrink_to_fit()
    indices.shrink_to_fit()

    return Mesh(vertices, normals, uvs, indices)
```

## Subtopics

### [RealityKit Voxel Mesh Generation](8784-realitykit-voxel-mesh-generation.md)
Generates a single `MeshResource` from an array of voxel positions and colors to render ~1M voxels in real time, avoiding the per-entity overhead of instantiating individual `ModelEntity` objects. Unlike [Naive Voxel Mesh Generation (All Faces)](21928-naive-voxel-mesh-generation-all-faces.md) which may imply separate entity management or simpler buffer structures, this method explicitly constructs a unified `MeshDescriptor` with contiguous buffers for positions, normals, UVs, and indices, managed via `RenderMeshPool` for efficient GPU upload and lifecycle management.

### [Naive Voxel Mesh Generation (All Faces)](21928-naive-voxel-mesh-generation-all-faces.md)
This method generates a mesh representation of a voxel grid by iterating through every voxel and explicitly constructing geometry for all six faces, regardless of whether the face is exposed to empty space or occluded by a neighbor. It serves as the baseline implementation for converting a voxel grid into an expanded mesh, contrasting with optimized approaches that cull internal faces.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels in the grid, as each voxel is visited once and up to 6 faces are processed [S3, S4, unofficial].
*   **Memory Complexity:** $O(N)$ for the output mesh, since vertices are not shared and the vertex count is $8 \times N_{occupied}$ with an index count of $36 \times N_{occupied}$ when all faces are rendered [S2, S4, unofficial].
*   **Performance:** Rendering full cubes for every exposed voxel causes visual artifacts at chunk edges if boundary detection is incorrect [S4, unofficial]. Using linked lists for vertices and indices causes poor locality of reference and significant Garbage Collection stress [S4, unofficial].
*   **Strengths:** Simple to implement; handles non-uniform voxel types and transparency logic easily; no vertex sharing complexity [S1, S3, unofficial].
*   **Limitations:** High vertex count leads to large mesh sizes and potential GPU memory pressure; poor cache locality if not using contiguous arrays; overdraw if transparent faces are rendered without depth sorting [S4, unofficial].
*   **When to use:** Small voxel counts, prototyping, or when per-voxel material variation is critical and shared-vertex color blending is undesirable [S1, S4, unofficial].
*   **When not to use:** Large-scale voxel worlds (e.g., Minecraft-scale) where vertex count and draw calls become prohibitive [S4, unofficial].

## Background
This method is a fundamental technique in voxel-based game engines and 3D modeling tools, often serving as the first step in converting voxel data (e.g., from a sculpting tool or procedural generator) into a renderable mesh [S1, S3, S4, unofficial]. Variations exist in how "exposed" is defined (simple air check vs. complex transparency/material checks) and how the mesh buffers are managed (linked lists vs. pre-allocated arrays) [S1, S3, S4, unofficial]. The approach is closely related to the "Marching Cubes" algorithm but operates on a discrete grid rather than an implicit surface, resulting in a blocky aesthetic [S3, S4, unofficial].

## Sources
[S1] mik14a/VOX4U, https://github.com/mik14a/VOX4U, fetched 2026-10-26 (unofficial)
[S2] bigmat18/cuda-mesh-voxelization, https://github.com/bigmat18/cuda-mesh-voxelization, fetched 2026-10-26 (unofficial)
[S3] generatives/Wrecker, https://github.com/generatives/Wrecker, fetched 2026-10-27 (unofficial)
[S4] Voxel Engine optimization, https://codereview.stackexchange.com/questions/90243, fetched 2026-10-30 (unofficial)
