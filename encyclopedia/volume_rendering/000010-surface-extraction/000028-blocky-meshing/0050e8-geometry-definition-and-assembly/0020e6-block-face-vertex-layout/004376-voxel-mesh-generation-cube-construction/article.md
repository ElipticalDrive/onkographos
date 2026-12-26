# Voxel Mesh Generation (Cube Construction)

Also called: CreateQuadSmoothVoxel, CreateQuadVoxel, Cube model, FVox::CreateMesh, Single Cube Mesh Generation, VoxelBlockyModelCube

## Overview
Voxel Mesh Generation (Cube Construction) constructs a static cube mesh for a single voxel block by explicitly defining 24 vertices, 6 axis-aligned face normals, and 6 quad indices, with per-vertex colors determined by block type [S2, unofficial]. It renders a cube with specific textures on its sides using a simple vertex-per-face layout [S3].

## How it works
**Inputs:**
- `relativePosition`: The 3D world coordinates of the voxel block's center or origin [S2, unofficial].
- `BLOCK_SIZE`: The half-extent of the voxel cube (distance from center to face) [S2, unofficial].
- `blockType`: An integer or enum identifying the voxel material (e.g., grass, dirt, stone) [S2, unofficial].
- `textureAtlas`: A square texture containing up to $16 \times 16$ tiles, used for UV mapping [S3].
- `atlas_size_in_tiles`: The number of tiles along one axis of the atlas (typically 16) [S3].

**Outputs:**
- A mesh buffer containing 24 vertices per voxel (4 vertices per face $\times$ 6 faces) [S2, unofficial].
- 24 normal vectors (one per vertex, axis-aligned per face) [S2, unofficial].
- 24 color values (per-vertex, derived from `blockType`) [S2, unofficial].
- 6 quad indices (24 indices total) [S2, unofficial].

**Data Structures:**
The mesh stores data in a flat array or interleaved vertex buffer [S2, unofficial]. For a single voxel:
- **Positions:** 24 `vec3` values [S2, unofficial].
- **Normals:** 24 `vec3` values (one per vertex, axis-aligned per face) [S2, unofficial].
- **Colors:** 24 `vec4` values (RGBA) [S2, unofficial].
- **TexCoords:** 24 `vec2` values (derived from tile indices) [S3].

**Steps:**
1. Calculate the 8 corner points of the cube relative to `relativePosition` using `BLOCK_SIZE` [S2, unofficial].
2. Define 6 faces, each a quad defined by 4 vertices [S2, unofficial].
3. Assign the corresponding axis-aligned normal to each vertex of its face [S2, unofficial].
4. Set the per-vertex color based on `blockType` [S2, unofficial].
5. Compute texture coordinates from tile indices and `atlas_size_in_tiles` [S3].
6. Append the 24 vertices (position, normal, color, texcoord) to the mesh buffer with a stride of `24 * voxelCounter` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_cube_mesh(relative_position, block_size, block_type, atlas_size=16, tile_u=0, tile_v=0):
    """
    Generates a non-indexed cube mesh for a single voxel.
    Returns lists of positions, normals, colors, and texcoords.
    """
    x, y, z = relative_position
    B = block_size
    
    # 1. Calculate 8 corners relative to relativePosition using BLOCK_SIZE [S2, unofficial]
    points = [
        (x-B, y-B, z+B), (x+B, y-B, z+B), (x+B, y+B, z+B), (x-B, y+B, z+B),
        (x-B, y-B, z-B), (x+B, y-B, z-B), (x+B, y+B, z-B), (x-B, y+B, z-B)
    ]
    
    # 2. Define faces as indices into points array [S2, unofficial]
    faces = [
        [0, 1, 2, 3], [4, 5, 6, 7], [1, 5, 6, 2],
        [0, 3, 7, 4], [3, 2, 6, 7], [0, 4, 5, 1]
    ]
    
    # 3. Axis-aligned normals per face [S2, unofficial]
    face_normals = [
        (0, 0, 1), (0, 0, -1), (1, 0, 0),
        (-1, 0, 0), (0, 1, 0), (0, -1, 0)
    ]
    
    # 4. Color mapping based on blockType [S2, unofficial]
    colors_map = {
        'GRASS': (0.0, 1.0, 0.0, 1.0),
        'DIRT': (0.435, 0.305, 0.215, 1.0),
        'STONE': (0.45, 0.45, 0.45, 1.0)
    }
    color = colors_map.get(block_type, (1.0, 1.0, 1.0, 1.0))
    
    # 5. Texture coordinates from tile indices and atlas size [S3]
    u_min, u_max = tile_u / atlas_size, (tile_u + 1) / atlas_size
    v_min, v_max = tile_v / atlas_size, (tile_v + 1) / atlas_size
    uv_corners = [(u_min, v_min), (u_max, v_min), (u_max, v_max), (u_min, v_max)]

    positions, normals_out, colors_out, texcoords = [], [], [], []
    
    # 6. Append vertices and assign attributes [S2, unofficial]
    for i, face in enumerate(faces):
        n = face_normals[i]
        for j, vert_idx in enumerate(face):
            positions.append(points[vert_idx])
            normals_out.append(n)
            colors_out.append(color)
            texcoords.append(uv_corners[j])

    return positions, normals_out, colors_out, texcoords
```

**Parameters:**
- `BLOCK_SIZE`: Half-extent of the voxel cube [S2, unofficial].
- `atlas_size_in_tiles`: Must be set to the number of tiles in the texture atlas (e.g., 16) to generate correct texture coordinates [S3].

**Edge Cases and Pitfalls:**
- Texture coordinates are specified in tiles, not pixels [S3].
- `VoxelBlockyModel` can be instanced for legacy conversion, but users should not create instances; they should use derived classes [S3].

## Subtopics

### [Cube Strip Geometry Generation](16045-cube-strip-geometry-generation.md)
Generates a triangle strip representing a 3D box (cube) defined by minimum and maximum coordinates in the x, y, and z dimensions. It builds on [Voxel Mesh Generation (Cube Construction)](11001-voxel-mesh-generation-cube-construction.md) [G].

### [Naive Voxel Mesh Generation](18007-naive-voxel-mesh-generation.md)
Naive Voxel Mesh Generation is a brute-force surface extraction algorithm that iterates through every voxel in a chunk, checks its six immediate neighbors, and generates geometry for any exposed faces. Unlike optimized methods that cull internal geometry or merge adjacent faces, this approach explicitly constructs full cube meshes for every solid block, regardless of occlusion. It is primarily used for debugging voxel data structures and SDF correctness, producing "big blocky terrain" that is easy to verify visually. It differs from [Cube Strip Geometry Generation](16045-cube-strip-geometry-generation.md) by emitting individual quads per face rather than optimized strip-based geometry, and from [Voxel Mesh Generation with Adjacency Culling](19348-voxel-mesh-generation-with-adjacency-culling.md) by failing to prevent triangles from connecting across voxel boundaries where neighbors are solid.

### isocubesGrob
Creates a grob of isometric cubes representing voxels at given coordinates [S4, unofficial]. Parameters include `coords` (x,y,z data frame), `fill` colors, `intensity` shading, and `xyplane` orientation [S4, unofficial]. Returns a grid grob object [S4, unofficial].

### Legolizer Polygonization
A procedure that converts the voxel representation into a "LEGOr" brick mesh, generating uniform cubes with cylinders on top and disks covering them [S5]. It emits a triangle strip containing 6 cube faces with normal and texture coordinates, plus 1 cylinder and 1 disk to cover the cylinder [S5].

### Skybox Mesh Construction
Allocates a MeshBuffer named "skybox" with 12 triangles and 24 vertices [S6, unofficial]. It uses reversed winding order for indices and fixed normal/color attributes, optimized for rendering the environment rather than game objects [S6, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per voxel [G].
- **Memory Complexity:** $O(V)$ where $V$ is the number of voxels, consuming 24 vertices per voxel [S2, unofficial].
- **Strengths:** Simple implementation with explicit vertex-per-face layout, suitable for debugging and small-scale voxel rendering [S2, unofficial][S3].
- **Limitations:** Dense, redundant mesh with significant overdraw between adjacent voxels due to lack of internal face culling [S2, unofficial].

## Background
The method originates from early voxel game implementations and educational graphics tutorials where simplicity was prioritized [S2, unofficial]. The `VoxelBlockyModelCube` class in the Voxel Tools documentation represents a specific model type that renders a cube with specific textures on its sides [S3]. It is used in blocky terrain rendering pipelines [S3].

## Sources
[S1] mik14a/VOX4U, https://github.com/mik14a/VOX4U, fetched 2026-10-26 (unofficial)
[S2] Shilghter/VoxelTerrain, https://github.com/Shilghter/VoxelTerrain, fetched 2026-10-27 (unofficial)
[S3] Blocky terrains - Voxel Tools documentation, https://voxel-tools.readthedocs.io/en/latest/blocky_terrain/, fetched 2026-10-27
[S4] isocubes: Voxel Data Visualization with Isometric Cubes, https://doi.org/10.32614/cran.package.isocubes, fetched 2026-10-26 (unofficial)
[S5] Legolizer: A Real-Time System for Modeling and Rendering LEGO Representations of Boundary Models, https://doi.org/10.1109/sibgrapi.2009.18, fetched 2026-11-02
[S6] nickgildea/leven, https://github.com/nickgildea/leven, fetched 2026-10-26 (unofficial)
