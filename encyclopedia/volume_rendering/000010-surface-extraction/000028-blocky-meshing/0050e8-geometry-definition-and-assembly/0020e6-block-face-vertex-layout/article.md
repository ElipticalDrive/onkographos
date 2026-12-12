# Block face vertex layout

Also called: Base Voxel Geometry Definition, Block.h block_faces, Cube Geometry Definition, Cube face vertices, InitVolume, Unit Cube Mesh Generation, baseBoxCorners, baseFaceVertices

## Overview
Block face vertex layout defines the static geometric primitives (vertices, indices, and attributes) for a single unit cube [S2, unofficial][S3, unofficial]. It solves the problem of representing a voxel's surface geometry in a format ready for GPU rendering by decomposing the cube into six axis-aligned faces [S2, unofficial]. It differs from optimized meshing methods by typically generating non-shared vertices for each face, resulting in a dense but simple mesh that avoids complex UV mapping or vertex sharing logic [S5, unofficial].

## How it works
The method generates a static mesh representation of a unit cube [S1, unofficial]. The implementation varies in coordinate space between `[0, 1]` [S1, unofficial][S2, unofficial] and `[-0.5, 0.5]` [S3, unofficial][S4, unofficial], and in attribute requirements between position/UV [S1, unofficial][S2, unofficial] and position/color/UV [S3, unofficial]. The core structure remains consistent: 8 unique corner vertices and 6 faces, each composed of 2 triangles (6 vertices per face, 36 indices total) [S1, unofficial][S3, unofficial].

### Inputs and Outputs
*   **Input:** None (static definition).
*   **Output:** A vertex buffer and index buffer representing a single unit cube.

### Data Structures

#### Variant A: Position and Texture Coordinates (0–1 Space)
Defines a vertex structure with position and texture coordinate fields [S1, unofficial].

**Vertex Layout (`stVERTEX`):**
*   `pos`: `D3DXVECTOR3` (float3)
*   `texCoord`: `D3DXVECTOR3` (float3, used as UV)

**Vertices (8 corners):**
| Index | Position (x, y, z) | TexCoord (u, v, w) |
| :--- | :--- | :--- |
| 0 | (0, 0, 0) | (1, 0, 0) |
| 1 | (1, 0, 0) | (1, 1, 0) |
| 2 | (1, 1, 0) | (1, 0, 0) |
| 3 | (0, 1, 0) | (0, 0, 0) |
| 4 | (0, 1, 1) | (0, 0, 1) |
| 5 | (1, 1, 1) | (1, 0, 1) |
| 6 | (1, 0, 1) | (1, 1, 1) |
| 7 | (0, 0, 1) | (0, 1, 1) |

**Indices (36 integers, 6 faces × 2 triangles × 3 vertices):**
*   Face 0 (Front): `0, 1, 2, 2, 3, 0`
*   Face 1 (Left): `7, 0, 3, 3, 4, 7`
*   Face 2 (Right): `1, 6, 5, 5, 2, 1`
*   Face 3 (Back): `6, 7, 4, 4, 5, 6`
*   Face 4 (Top): `3, 2, 5, 5, 4, 3`
*   Face 5 (Bottom): `1, 0, 7, 7, 6, 1`

#### Variant B: Position, Color, and UVs (-0.5 to 0.5 Space)
Defines vertex data for the six faces of a unit cube, where each face consists of 6 vertices forming two triangles [S3, unofficial].

**Vertex Layout:**
*   `Position`: `vec3`
*   `Color`: `vec3`
*   `Texture Coordinate`: `vec2`

**Face Definitions:**
Each face is defined by 6 vertices (forming 2 triangles).

1.  **Back (Z-):**
    *   Vertices: `(-0.5,-0.5,-0.5), (0.5,0.5,-0.5), (0.5,-0.5,-0.5), (0.5,0.5,-0.5), (-0.5,-0.5,-0.5), (-0.5,0.5,-0.5)`
    *   Color: `(0.9, 0.9, 0.9)`
    *   UVs: `(0,0), (1,1), (1,0), (1,1), (0,0), (0,1)`
2.  **Front (Z+):**
    *   Vertices: `(-0.5,-0.5,0.5), (0.5,-0.5,0.5), (0.5,0.5,0.5), (0.5,0.5,0.5), (-0.5,0.5,0.5), (-0.5,-0.5,0.5)`
    *   Color: `(0.9, 0.9, 0.9)`
    *   UVs: `(0,0), (1,0), (1,1), (1,1), (0,1), (0,0)`
3.  **Left (X-):**
    *   Vertices: `(-0.5,0.5,0.5), (-0.5,0.5,-0.5), (-0.5,-0.5,-0.5), (-0.5,-0.5,-0.5), (-0.5,-0.5,0.5), (-0.5,0.5,0.5)`
    *   Color: `(0.8, 0.8, 0.8)`
    *   UVs: `(1,0), (1,1), (0,1), (0,1), (0,0), (1,0)`
4.  **Right (X+):**
    *   Vertices: `(0.5,0.5,0.5), (0.5,-0.5,-0.5), (0.5,0.5,-0.5), (0.5,-0.5,-0.5), (0.5,0.5,0.5), (0.5,-0.5,0.5)`
    *   Color: `(0.8, 0.8, 0.8)`
    *   UVs: `(1,0), (0,1), (1,1), (0,1), (0,0), (1,0)`
5.  **Bottom (Y-):**
    *   Vertices: `(-0.5,-0.5,-0.5), (0.5,-0.5,-0.5), (0.5,-0.5,0.5), (0.5,-0.5,0.5), (-0.5,-0.5,0.5), (-0.5,-0.5,-0.5)`
    *   Color: `(1.0, 1.0, 1.0)`
    *   UVs: `(0,1), (1,1), (1,0), (1,0), (0,0), (0,1)`
6.  **Top (Y+):**
    *   Vertices: `(-0.5,0.5,-0.5), (0.5,0.5,0.5), (0.5,0.5,-0.5), (0.5,0.5,-0.5), (-0.5,0.5,-0.5), (-0.5,0.5,0.5)`
    *   Color: `(1.0, 1.0, 1.0)`
    *   UVs: `(0,1), (1,0), (1,1), (1,0), (0,1), (0,0)`

#### Variant C: Index-Based Corner Mapping (-0.5 to 0.5 Space)
Defines base box corners and maps faces via index arrays [S4, unofficial].

**Base Box Corners (`baseBoxCorners`):**
Array of 8 `Vector3f` points, scaled by `0.5f` to fit in `[-0.5, 0.5]` [S4, unofficial].
*   Coordinates before scaling: `[1,-1,1], [1,-1,-1], [-1,-1,-1], [-1,-1,1], [1,1,1], [1,1,-1], [-1,1,-1], [-1,1,1]` [S4, unofficial].

**Face Vertex Index Maps (`baseFaceVertices`):**
Maps 6 directions to 4 corner indices (forming a quad, which is split into 2 triangles) [S4, unofficial]:
*   UP: `[5, 6, 7, 4]`
*   DOWN: `[2, 1, 0, 3]`
*   EAST: `[5, 4, 0, 1]`
*   SOUTH: `[4, 7, 3, 0]`
*   WEST: `[7, 6, 2, 3]`
*   NORTH: `[6, 5, 1, 2]`

#### Variant D: Flattened Quad/UV Arrays (0–1 Space)
Uses separate arrays for vertices, UV offsets, and quad indices [S2, unofficial].

**Vertices (`Cube.vertices`):**
8 `Vector3`s: `(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1)` [S2, unofficial].

**UV Offsets (`Cube.uvOffsets`):**
4 `Vector2`s: `(0,0), (0,1), (1,0), (1,1)` [S2, unofficial].

**Quad Indices (`Cube.quads`):**
Flattened array of 24 ints, representing 6 quads (4 indices each): `[0, 3, 1, 2, 5, 6, 4, 7, 3, 7, 2, 6, 1, 5, 0, 4, 4, 7, 0, 3, 1, 2, 5, 6]` [S2, unofficial].

**Triangle Offset Mapping (`Cube.quadsOffsetForTris`):**
Array of 6 ints: `[0, 1, 2, 2, 1, 3]` [S2, unofficial]. Used to convert a quad index to two triangle indices [S2, unofficial].

### Numbered Steps for Mesh Generation
1.  Initialize a vertex buffer with space for 36 vertices (6 faces × 6 vertices) for the non-shared layout [S3, unofficial].
2.  Populate vertices with position, color, and UV attributes per face according to the chosen variant [S1, unofficial][S3, unofficial].
3.  Initialize an index buffer with 36 indices (6 faces × 6 indices) [S1, unofficial].
4.  Set triangle winding order to counter-clockwise to ensure correct back-face culling [G].
5.  Apply world transformations by adding the voxel's world position (scaled by `BlockSize`) to the base unit cube coordinates [G].

### Pseudocode (Variant B: Non-Shared, Explicit)

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_block_face_mesh():
    """
    Generates a non-shared vertex mesh for a unit cube centered at (0,0,0) with size 1.
    Returns vertices and indices.
    """
    vertices = []
    indices = []
    base_color = (0.9, 0.9, 0.9)
    
    # Face definitions: list of 6 (position, uv) tuples per face
    faces = [
        # Back (Z-)
        [((-0.5, -0.5, -0.5), (0, 0)), ((0.5, 0.5, -0.5), (1, 1)), ((0.5, -0.5, -0.5), (1, 0)),
         ((0.5, 0.5, -0.5), (1, 1)), ((-0.5, -0.5, -0.5), (0, 0)), ((-0.5, 0.5, -0.5), (0, 1))],
        # Front (Z+)
        [((-0.5, -0.5, 0.5), (0, 0)), ((0.5, -0.5, 0.5), (1, 0)), ((0.5, 0.5, 0.5), (1, 1)),
         ((0.5, 0.5, 0.5), (1, 1)), ((-0.5, 0.5, 0.5), (0, 1)), ((-0.5, -0.5, 0.5), (0, 0))],
        # Left (X-)
        [((-0.5, 0.5, 0.5), (1, 0)), ((-0.5, 0.5, -0.5), (1, 1)), ((-0.5, -0.5, -0.5), (0, 1)),
         ((-0.5, -0.5, -0.5), (0, 1)), ((-0.5, -0.5, 0.5), (0, 0)), ((-0.5, 0.5, 0.5), (1, 0))],
        # Right (X+)
        [((0.5, 0.5, 0.5), (1, 0)), ((0.5, -0.5, -0.5), (0, 1)), ((0.5, 0.5, -0.5), (1, 1)),
         ((0.5, -0.5, -0.5), (0, 1)), ((0.5, 0.5, 0.5), (0, 0)), ((0.5, -0.5, 0.5), (1, 0))],
        # Bottom (Y-)
        [((-0.5, -0.5, -0.5), (0, 1)), ((0.5, -0.5, -0.5), (1, 1)), ((0.5, -0.5, 0.5), (1, 0)),
         ((0.5, -0.5, 0.5), (1, 0)), ((-0.5, -0.5, 0.5), (0, 0)), ((-0.5, -0.5, -0.5), (0, 1))],
        # Top (Y+)
        [((-0.5, 0.5, -0.5), (0, 1)), ((0.5, 0.5, 0.5), (1, 0)), ((0.5, 0.5, -0.5), (1, 1)),
         ((0.5, 0.5, -0.5), (1, 0)), ((-0.5, 0.5, -0.5), (0, 1)), ((-0.5, 0.5, 0.5), (0, 0))]
    ]
    
    for face_verts in faces:
        for pos, uv in face_verts:
            vertices.append((pos[0], pos[1], pos[2], uv[0], uv[1], base_color[0], base_color[1], base_color[2]))
        start_v = len(vertices) - 6
        # The source lists 6 vertices per face in triangle order, so indices map directly to the 6 slots
        indices.extend([start_v, start_v+1, start_v+2, start_v+3, start_v+4, start_v+5])
        
    return vertices, indices
```

### Parameters and Edge Cases
*   **Coordinate Space:** Sources specify either `[0, 1]` [S1, unofficial][S2, unofficial] or `[-0.5, 0.5]` [S3, unofficial][S4, unofficial].
*   **Vertex Sharing:** Standard block face layout does not share vertices between faces [S5, unofficial]. This increases the vertex count to 48 per cube (if using 8 vertices per face) or 36 (if using 6 vertices per face as in Variant B), compared to 8 shared corners [S5, unofficial].
*   **Winding Order:** Inconsistent winding causes back-face culling failures; all triangles must follow a consistent counter-clockwise or clockwise order [G].
*   **Precision:** Standard floating-point precision is sufficient for unit cube coordinates [G].

## Subtopics

### [Voxel Mesh Generation (Cube Construction)](11001-voxel-mesh-generation-cube-construction.md)
Voxel Mesh Generation (Cube Construction) is a surface extraction method that constructs a static cube mesh for a single voxel block by explicitly defining 24 vertices, 6 axis-aligned face normals, and 6 quad indices, with per-vertex colors determined by block type. It differs from optimized blocky meshing methods by failing to cull internal faces or share vertices between adjacent blocks, resulting in a dense, redundant mesh.

### [NMC Tessellation Design Principles](23953-nmc-tessellation-design-principles.md)
NMC Tessellation Design Principles define the topological and geometric rules for constructing triangle meshes within a unit cube for Neural Marching Cubes (NMC). The method ensures that the resulting mesh correctly separates vertices of different signs while adhering to a specific set of available vertices (edge, face, and interior). It distinguishes itself from standard Marching Cubes by utilizing a richer vertex set and a reduced set of 37 unique topological cases derived from symmetry reduction. A variant, NMC-lite, employs a simpler tessellation scheme with fewer vertices and triangles.

### Per-Face Non-Shared Vertex UV Mapping
This approach keeps each cube face as its own set of non-shared vertices [S5, unofficial]. It allows UV mapping a single cube-face texture at a time [S5, unofficial]. This approach is simpler than complex UV mapping for merged meshes and avoids the complexity of referencing mesh locations to forming data [S5, unofficial]. It is recommended when dealing with frequently-changed terrain or when vertex colors are used instead of textures [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** O(1) for static mesh generation [G]. O(N) for rendering N voxels without instancing [G].
*   **Memory Complexity:** O(1) for the base mesh definition [G]. O(N) for the final vertex/index buffers when non-shared vertices are used for N voxels [G].
*   **Performance:** High vertex count due to non-shared vertices increases memory bandwidth usage, but generation speed is fast due to simplicity [G]. Instancing is required to mitigate draw call overhead [G].
*   **Strengths:** Simple implementation, trivial per-face UV mapping, no complex topology logic required [G].
*   **Limitations:** High vertex count, redundant geometry, and lack of internal face culling unless handled by the parent assembly step [G].
*   **When to use:** Simple voxel engines, debugging, or when per-face texturing is required without complex UV atlasing [G].
*   **When not to use:** Large-scale voxel worlds where memory and bandwidth are critical; optimized meshing with vertex sharing and face culling is preferred [G].

## Background
The concept of defining a unit cube mesh for voxel rendering is foundational in computer graphics [G]. The specific layouts described here are derived from open-source implementations [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial]. The trade-off between shared and non-shared vertices for UV mapping is discussed in community development resources [S5, unofficial].

## Sources
[S1] TanveerAsif/VisualizationEngine-DirectX11, https://github.com/TanveerAsif/VisualizationEngine-DirectX11, fetched 2026-10-26 (unofficial)
[S2] rarefushion/Cubic-Grid_Voxel_Renderer, https://github.com/rarefushion/Cubic-Grid_Voxel_Renderer, fetched 2026-10-27 (unofficial)
[S3] Kaefaell/VoxelDemo, https://github.com/Kaefaell/VoxelDemo, fetched 2026-10-27 (unofficial)
[S4] Hunternif/VoxelArchitecture, https://github.com/Hunternif/VoxelArchitecture, fetched 2026-10-27 (unofficial)
[S5] Texturing different block types on an optimized voxel mesh, https://gamedev.stackexchange.com/questions/185036, fetched 2026-10-30 (unofficial)
