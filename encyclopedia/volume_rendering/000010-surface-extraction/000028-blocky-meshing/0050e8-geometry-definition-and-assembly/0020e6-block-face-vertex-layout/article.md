# Block face vertex layout

Also called: Base Voxel Geometry Definition, Block.h block_faces, Cube Geometry Definition, Cube face vertices, InitVolume, Unit Cube Mesh Generation, baseBoxCorners, baseFaceVertices

## Overview
Block face vertex layout defines the static geometric primitive (a unit cube) used as the building block for voxel-based surface extraction methods [S1, S2, S3, unofficial]. It specifies the exact positions, attributes, and connectivity of the vertices and triangles that constitute a single voxel's bounding volume [S1, S2, S3, unofficial]. It differs from topology-based methods by using a fixed, axis-aligned geometry rather than interpolating vertices on cell edges [G], and from shared-vertex optimizations by often duplicating vertices per face to simplify attribute mapping [S5, unofficial].

## How it works
The method constructs a static mesh for a single unit cube [S1, S2, S3, unofficial]. Implementations vary in coordinate space (centered at origin vs. `[0,1]` corner) and attribute richness (position-only vs. position/UV/color) [S1, S2, S3, S4, unofficial].

### Inputs and Outputs
*   **Input:** None (static definition) [G].
*   **Output:** Vertex and index data representing one unit cube [S1, S2, S3, unofficial].

### Data Structures and Layout
There are two primary layout conventions found in implementations:
1.  **Corner-Index Layout (Shared Corners):** Uses 8 unique vertices for the 8 corners of the cube, referenced by a 36-element index array defining 6 faces (2 triangles each) [S1, S2, unofficial].
2.  **Per-Face Non-Shared Layout:** Uses 24 unique vertices (6 vertices per face, with corners duplicated for each adjacent face) to allow explicit per-vertex attributes [S3, S5, unofficial].

#### Coordinate Spaces
*   **`[0, 1]` Space:** Vertices range from `(0,0,0)` to `(1,1,1)` [S1, S2, unofficial]. Transformations use a model matrix multiplication rather than simple coordinate addition [S4, unofficial].
*   **`[-0.5, 0.5]` Space:** Vertices range from `(-0.5,-0.5,-0.5)` to `(0.5,0.5,0.5)` [S3, S4, unofficial]. Coordinates are often derived from a base set scaled by `0.5` [S4, unofficial].

#### Vertex Attributes
*   **Position:** `vec3` (float32) [S1, S2, S3, unofficial].
*   **Texture Coordinate (UV):** `vec2` (float32) [S1, S2, S3, unofficial].
*   **Color:** `vec3` (float32) [S3, unofficial].

### Numbered Steps to Define the Primitive

1.  **Define Corner Vertices:** Create an array of 8 vertices representing the corners of the unit cube [S1, S2, S4, unofficial].
    *   *`[0,1]` space positions [S1, S2, unofficial]:* `(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1)`.
    *   *`[-0.5, 0.5]` space positions [S4, unofficial]:* Base coordinates `[1,-1,1], [1,-1,-1], [-1,-1,-1], [-1,-1,1], [1,1,1], [1,1,-1], [-1,1,-1], [-1,1,1]` multiplied by `0.5f`.
2.  **Define Face Indices (Triangles):** Create an index array defining 6 faces, each composed of 2 triangles [S1, unofficial].
    *   *Standard Winding (Counter-Clockwise) [S1, unofficial]:*
        *   Face 0 (Front, Z+): `0, 1, 2, 2, 3, 0` [S1, unofficial].
        *   Face 1 (Left, X-): `7, 0, 3, 3, 4, 7` [S1, unofficial].
        *   Face 2 (Right, X+): `1, 6, 5, 5, 2, 1` [S1, unofficial].
        *   Face 3 (Back, Z-): `6, 7, 4, 4, 5, 6` [S1, unofficial].
        *   Face 4 (Top, Y+): `3, 2, 5, 5, 4, 3` [S1, unofficial].
        *   Face 5 (Bottom, Y-): `1, 0, 7, 7, 6, 1` [S1, unofficial].
3.  **Define UV Offsets (if using `[0,1]` space) [S2, unofficial]:**
    *   Create a mapping for UVs corresponding to the 4 corners of a quad: `(0,0), (0,1), (1,0), (1,1)` [S2, unofficial].
    *   Map these to triangle vertices using a quad-to-triangle offset array `[0, 1, 2, 2, 1, 3]` [S2, unofficial].
4.  **Define Per-Face Attributes (if using `[-0.5, 0.5]` space with per-face colors/UVs) [S3, unofficial]:**
    *   Create a 2D array `block_faces[6][6]` where each face has 6 vertices [S3, unofficial].
    *   Assign specific positions, colors, and UVs to each vertex of each face [S3, unofficial].

### Pseudocode: Generating `[0,1]` Space Cube with Shared Corners

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_unit_cube_shared():
    # [S1, unofficial] 8 vertices with position and texture coordinate
    vertices = [
        (0.0, 0.0, 0.0, 1.0, 0.0), # 0
        (1.0, 0.0, 0.0, 1.0, 1.0), # 1
        (1.0, 1.0, 0.0, 1.0, 0.0), # 2
        (0.0, 1.0, 0.0, 0.0, 0.0), # 3
        (0.0, 1.0, 1.0, 0.0, 1.0), # 4
        (1.0, 1.0, 1.0, 1.0, 1.0), # 5
        (1.0, 0.0, 1.0, 1.0, 1.0), # 6
        (0.0, 0.0, 1.0, 0.0, 1.0)  # 7
    ]
    # [S1, unofficial] 36 indices forming 6 faces (2 triangles each)
    indices = [
        0, 1, 2, 2, 3, 0, # Front (Z+)
        7, 0, 3, 3, 4, 7, # Left (X-)
        1, 6, 5, 5, 2, 1, # Right (X+)
        6, 7, 4, 4, 5, 6, # Back (Z-)
        3, 2, 5, 5, 4, 3, # Top (Y+)
        1, 0, 7, 7, 6, 1  # Bottom (Y-)
    ]
    return vertices, indices
```

### Pseudocode: Generating `[-0.5, 0.5]` Space Cube with Per-Face Attributes

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_unit_cube_per_face():
    # [S3, unofficial] block_faces[6][6] array: 6 faces, 6 vertices each
    # Each vertex: (pos_x, pos_y, pos_z, color_r, color_g, color_b, uv_x, uv_y)
    faces = [
        # Back (Z-)
        [(-0.5,-0.5,-0.5, 0.9,0.9,0.9, 0.0,0.0), (0.5,0.5,-0.5, 0.9,0.9,0.9, 1.0,1.0), (0.5,-0.5,-0.5, 0.9,0.9,0.9, 1.0,0.0), (0.5,0.5,-0.5, 0.9,0.9,0.9, 1.0,1.0), (-0.5,-0.5,-0.5, 0.9,0.9,0.9, 0.0,0.0), (-0.5,0.5,-0.5, 0.9,0.9,0.9, 0.0,1.0)],
        # Front (Z+)
        [(-0.5,-0.5,0.5, 0.9,0.9,0.9, 0.0,0.0), (0.5,-0.5,0.5, 0.9,0.9,0.9, 1.0,0.0), (0.5,0.5,0.5, 0.9,0.9,0.9, 1.0,1.0), (0.5,0.5,0.5, 0.9,0.9,0.9, 1.0,1.0), (-0.5,0.5,0.5, 0.9,0.9,0.9, 0.0,1.0), (-0.5,-0.5,0.5, 0.9,0.9,0.9, 0.0,0.0)],
        # Left (X-)
        [(-0.5,0.5,0.5, 0.8,0.8,0.8, 1.0,0.0), (-0.5,0.5,-0.5, 0.8,0.8,0.8, 1.0,1.0), (-0.5,-0.5,-0.5, 0.8,0.8,0.8, 0.0,1.0), (-0.5,-0.5,-0.5, 0.8,0.8,0.8, 0.0,1.0), (-0.5,-0.5,0.5, 0.8,0.8,0.8, 0.0,0.0), (-0.5,0.5,0.5, 0.8,0.8,0.8, 1.0,0.0)],
        # Right (X+)
        [(0.5,0.5,0.5, 0.8,0.8,0.8, 1.0,0.0), (0.5,-0.5,-0.5, 0.8,0.8,0.8, 0.0,1.0), (0.5,0.5,-0.5, 0.8,0.8,0.8, 1.0,1.0), (0.5,-0.5,-0.5, 0.8,0.8,0.8, 0.0,1.0), (0.5,0.5,0.5, 0.8,0.8,0.8, 0.0,0.0), (0.5,-0.5,0.5, 0.8,0.8,0.8, 1.0,0.0)],
        # Bottom (Y-)
        [(-0.5,-0.5,-0.5, 1.0,1.0,1.0, 0.0,1.0), (0.5,-0.5,-0.5, 1.0,1.0,1.0, 1.0,1.0), (0.5,-0.5,0.5, 1.0,1.0,1.0, 1.0,0.0), (0.5,-0.5,0.5, 1.0,1.0,1.0, 1.0,0.0), (-0.5,-0.5,0.5, 1.0,1.0,1.0, 0.0,0.0), (-0.5,-0.5,-0.5, 1.0,1.0,1.0, 0.0,1.0)],
        # Top (Y+)
        [(-0.5,0.5,-0.5, 1.0,1.0,1.0, 0.0,1.0), (0.5,0.5,0.5, 1.0,1.0,1.0, 1.0,0.0), (0.5,0.5,-0.5, 1.0,1.0,1.0, 1.0,1.0), (0.5,0.5,0.5, 1.0,1.0,1.0, 1.0,0.0), (-0.5,0.5,-0.5, 1.0,1.0,1.0, 0.0,1.0), (-0.5,0.5,0.5, 1.0,1.0,1.0, 0.0,0.0)]
    ]
    return faces
```

### Parameters and Edge Cases
*   **Winding Order:** Must be consistent (CCW or CW) to ensure correct back-face culling [G].
*   **Boundary Checks:** When assembling, neighbors outside the voxel grid bounds are treated as empty/visible, requiring geometry emission for the exposed face [G].
*   **Precision:** Using floating-point coordinates for positions is standard [G]. UV coordinates should be normalized `[0,1]` for texture sampling [S1, S3, unofficial].
*   **Degenerate Input:** Not applicable as this is a static primitive definition [G].

## Subtopics

### [Voxel Mesh Generation (Cube Construction)](11001-voxel-mesh-generation-cube-construction.md)
Constructs a static cube mesh for a single voxel block by explicitly defining 24 vertices, 6 axis-aligned face normals, and 6 quad indices, with per-vertex colors determined by block type. It renders a cube with specific textures on its sides using a simple vertex-per-face layout. This variant emphasizes per-face attribute assignment (color/UV) over shared corner optimization, simplifying texture mapping for heterogeneous voxel types.

### [NMC Tessellation Design Principles](23953-nmc-tessellation-design-principles.md)
Defines topological and geometric rules for constructing triangle meshes within a unit cube for Neural Marching Cubes (NMC). It ensures the mesh correctly separates vertices of different signs while adhering to a specific set of available vertices (edge, face, and interior). It distinguishes itself from standard Marching Cubes by utilizing a richer vertex set and a reduced set of 37 unique topological cases derived from symmetry reduction. A variant, NMC-lite, employs a simpler tessellation scheme with fewer vertices and triangles. This is a topological variant rather than a simple block face layout, but it operates within the same unit cube framework.

### Per-Face Non-Shared Vertex UV Mapping
Keeps each cube face as its own set of non-shared vertices, allowing UV mapping of a single cube-face texture at a time [S5, unofficial]. This approach is simpler than complex UV mapping for merged meshes and avoids the complexity of referencing mesh locations to forming data [S5, unofficial]. It is recommended for frequently-changed terrain or when per-voxel texture variation is needed, as it avoids the overhead of complex UV atlasing for merged meshes [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** O(1) for generating the primitive [G]. O(N) for assembly, where N is the number of exposed faces [G].
*   **Memory Complexity:** O(1) for the primitive definition [G]. O(F) for the final mesh, where F is the number of exposed faces [G].
    *   Shared corner layout: 8 vertices, 36 indices per cube [S1, S2, unofficial].
    *   Per-face layout: 24 vertices, 36 indices per cube [S3, unofficial].
*   **Measured Performance:** High vertex counts (100Ks to millions) are manageable on modern GPUs [S5, unofficial].
*   **Strengths:** Simple to implement; deterministic geometry; easy to apply per-voxel colors or textures; efficient for culling-based assembly [G].
*   **Limitations:** "Blocky" appearance; cannot represent smooth surfaces; higher vertex count than shared-vertex optimizations if UVs/colors differ per face; requires careful winding order management [G].
*   **When to Use:** Voxel-based games, terrain rendering, ray casting bounding volumes, when blocky aesthetic is acceptable or desired [G].
*   **When Not to Use:** When smooth, organic surfaces are required (use Marching Cubes or NMC); when memory bandwidth is extremely constrained and shared-vertex optimization is critical [G].

## Background
The method originates from early voxel rendering techniques where a unit cube was used as the fundamental building block for 3D terrain and objects [G]. It is implemented in various open-source voxel engines and demos [S1, S2, S3, S4, unofficial]. The concept of using a static unit cube primitive is foundational to blocky meshing techniques in volume rendering and voxel graphics [G].

## Sources
[S1] TanveerAsif/VisualizationEngine-DirectX11, https://github.com/TanveerAsif/VisualizationEngine-DirectX11, fetched 2026-10-26 (unofficial)
[S2] rarefushion/Cubic-Grid_Voxel_Renderer, https://github.com/rarefushion/Cubic-Grid_Voxel_Renderer, fetched 2026-10-27 (unofficial)
[S3] Kaefaell/VoxelDemo, https://github.com/Kaefaell/VoxelDemo, fetched 2026-10-27 (unofficial)
[S4] Hunternif/VoxelArchitecture, https://github.com/Hunternif/VoxelArchitecture, fetched 2026-10-27 (unofficial)
[S5] Texturing different block types on an optimized voxel mesh, https://gamedev.stackexchange.com/questions/185036, fetched 2026-10-30 (unofficial)
