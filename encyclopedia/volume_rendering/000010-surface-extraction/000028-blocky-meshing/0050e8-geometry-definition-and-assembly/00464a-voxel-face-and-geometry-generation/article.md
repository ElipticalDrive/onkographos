# Voxel Face and Geometry Generation
## Overview
Voxel Face and Geometry Generation is a family of surface extraction methods that convert a 3D occupancy grid or density field into a triangular mesh by emitting geometry only for voxel faces exposed to empty space or chunk boundaries [G]. It solves the problem of efficiently rendering large voxel worlds by culling internal faces between adjacent solid voxels, thereby reducing vertex and index counts compared to rendering full cubes [G].

## Shared principles
The family operates on a 3D occupancy grid or density field [G]. The core mechanism involves iterating through voxels and determining which faces are "exposed" to empty space or a chunk boundary [G].

1. **Neighbor Check**: For each solid voxel, the algorithm checks its 6 immediate neighbors (±X, ±Y, ±Z) [G].
   - If a neighbor is empty (Air, density below threshold, or `visible=false`), the face is exposed [G].
   - If a neighbor is out of chunk bounds, it is treated as empty/visible [G].
   - *Translucency Rule*: For translucent voxels, a face is generated if the neighbor is empty; if the neighbor is opaque, the face is hidden [G].
2. **Face Culling**: Internal faces between two adjacent solid voxels are discarded. This is the primary optimization that reduces geometry count [G].
3. **Vertex/Quad Emission**: For each exposed face, a quad (two triangles) is generated. The vertices are calculated by adding the voxel's world position (scaled by `BlockSize`) to base quad vertices defined for the face direction [G].
4. **Winding Order**: Triangle winding must be consistent (e.g., counter-clockwise) to ensure correct back-face culling [G]. A common pattern is `(0,1,2)` and `(3,2,1)` relative to the current vertex count [G].
5. **Padding**: To simplify boundary checks, the voxel grid is often conceptually or physically padded with a constant empty boundary on all sides [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_voxel_face_mesh(chunk_data, chunk_width, chunk_height, chunk_depth, block_size):
    """
    Generates a mesh from a voxel chunk by emitting quads for exposed faces.
    
    Args:
        chunk_data: 1D array of block IDs or densities.
        chunk_width, chunk_height, chunk_depth: Dimensions of the chunk.
        block_size: World unit size of a single voxel.
        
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
        {"normal": (0, 1, 0), "verts": [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)], "indices": [0, 1, 2, 0, 2, 3]}, # Up
        {"normal": (0, -1, 0), "verts": [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], "indices": [0, 2, 1, 0, 3, 2]}, # Down
        {"normal": (0, 0, 1), "verts": [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], "indices": [0, 1, 2, 0, 2, 3]}, # North
        {"normal": (0, 0, -1), "verts": [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], "indices": [0, 2, 1, 0, 3, 2]}, # South
        {"normal": (1, 0, 0), "verts": [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], "indices": [0, 1, 2, 0, 2, 3]}, # East
        {"normal": (-1, 0, 0), "verts": [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)], "indices": [0, 2, 1, 0, 3, 2]}  # West
    ]

    def get_block(x, y, z):
        if not (0 <= x < chunk_width and 0 <= y < chunk_height and 0 <= z < chunk_depth):
            return 0
        return chunk_data[x + chunk_width * (y + chunk_height * z)]

    AIR_BLOCK = 0

    for z in range(chunk_depth):
        for y in range(chunk_height):
            for x in range(chunk_width):
                block_id = get_block(x, y, z)
                if block_id == AIR_BLOCK:
                    continue

                for face in FACES:
                    nx, ny, nz = face["normal"]
                    neighbor_x, neighbor_y, neighbor_z = x + nx, y + ny, z + nz
                    neighbor_block = get_block(neighbor_x, neighbor_y, neighbor_z)

                    if neighbor_block == AIR_BLOCK:
                        base_x, base_y, base_z = x * block_size, y * block_size, z * block_size
                        for vx, vy, vz in face["verts"]:
                            vertices.append((base_x + vx * block_size, base_y + vy * block_size, base_z + vz * block_size))
                        for idx in face["indices"]:
                            indices.append(vertex_count + idx)
                        vertex_count += 4

    return vertices, indices
```

## Subtopics

### [Boolean Voxel Meshing](971-boolean-voxel-meshing.md)
Boolean Voxel Meshing converts a 3D boolean occupancy grid into a triangular mesh by generating geometry for every occupied voxel. It solves the problem of creating a blocky, voxel-based representation of binary data, producing a "Minecraft-like" appearance. Unlike interpolation-based methods like Marching Cubes, it outputs axis-aligned cube meshes directly, preserving the discrete nature of the input. The naive implementation generates all 12 triangles for every occupied voxel without culling internal faces, resulting in redundant geometry.

### [Voxel Face Mesh Generation](4212-voxel-face-mesh-generation.md)
Voxel Face Mesh Generation is a surface extraction method that converts a 3D voxel grid into a triangle mesh by emitting one quad (two triangles) for every face of a solid voxel that is exposed to empty space or a chunk boundary. It solves the problem of rendering large voxel worlds efficiently by culling internal faces between adjacent solid voxels, thereby reducing vertex and index counts compared to rendering full cubes. Unlike smooth surface extraction methods like Marching Cubes, it produces a blocky, axis-aligned aesthetic. It differs from [Block Face Mesh Generation](10913-block-face-mesh-generation.md) by handling the high-level iteration and neighbor-checking logic to determine face visibility, whereas the sibling method handles the low-level geometric assembly and attribute packing for a single face.

### [Voxel Outline Generation](13639-voxel-outline-generation.md)
Voxel Outline Generation renders voxel joints as line primitives to emphasize the blocky structure of a model. It solves the visual need for clear geometric definition by drawing lines around the perimeter and holes of rectangular faces in 2D color planes. It differs from [Voxel Face Mesh Generation](4212-voxel-face-mesh-generation.md) by emitting line segments instead of quads [G].

### [Voxel Shapes](22165-voxel-shapes.md)
Voxel Shapes define the geometric primitive used to represent individual solid voxels, supporting Cubic, Lego, Marching Cubes, Sphere, Cylinder, and Clay shapes.

### Classic Meshing
#### definition
- [S1, unofficial] A mesh generation technique where each voxel face is generated individually, resulting in higher vertex and index counts than greedy meshing.
#### layout
- [S1, unofficial] Functions `addBackFace`, `addFrontFace`, `addLeftFace`, `addRightFace`, `addTopFace`, `addBottomFace` take a single voxel coordinate `x, y, z` and append vertices to `std::vector<PackedVertex>& vertices` and indices to `std::vector<GLuint>& indices`.

### Self-bootstrap Geometry Generation
#### step
- [S2] Generate initial geometry purely from the model itself using 8 coarse tri-vectors.
- [S2] Do not use existing modules from previous work for geometry generation.
#### number
- [S2] Maintains high PSNR even with a much worse early-stopped RGBA reconstruction (Fig. 6).
#### comparison
- [S2] Achieves robust high PSNR across various initial geometry choices, proving quality stems from the Strivec representation rather than the initial geometry.

### Geometry Shader Brick Generation
#### definition
- [S3] A geometry shader step that converts voxel data (stored in a VBO) into LEGOr brick geometries (cubes and cylinders) by generating triangles for each voxel.
#### step
- [S3] Convert the alpha channel value (spatial coordinate) to the center of the cube.
- [S3] Compute each face of the cube, including normal and texture coordinates, given the cube edge length `r`.
- [S3] Discard vertices with illegal values in the alpha channel (previously set to NULL for out-of-bounds vertices).
- [S3] Let the graphics pipeline handle duplicate cubes (generated when multiple vertices map to the same voxel) via culling, clipping, and z-tests.
#### pitfall
- [S3] The method does not guarantee a single cube per voxel, potentially generating duplicates. However, z-fighting was not experienced in tests [S3].

### GPU-side Voxel Mesh Generation via Vertex Shader Decoding
#### definition
- [S4, unofficial] Generates voxel mesh geometry entirely in the vertex shader by decoding packed vertex attributes, eliminating CPU-side mesh generation and draw call overhead.
#### step
- [S4, unofficial] 1. Receive packed vertex attributes `aData` and `aData2` as `uint` [S4, unofficial].
2. Decode position components X, Y, Z from `aData` using `vertexData1Encoder.positionX/Y/Z.glslDecode()` [S4, unofficial].
3. Construct `modelPosition = vec3(uvec3(decodedX, decodedY, decodedZ))` [S4, unofficial].
4. Transform to clip space: `gl_Position = projectionMatrix * modelViewMatrix * vec4(modelPosition, 1.0)` [S4, unofficial].
#### parameter
- [S4, unofficial] data1AttributeName: string constant set to 'aData'. Stores packed position, face ID, edge roundness, and AO data [S4, unofficial].
- [S4, unofficial] data2AttributeName: string constant set to 'aData2'. Stores packed normal ID, UV right vector ID, checkerboard cell ID, and voxel material ID [S4, unofficial].
#### layout
- [S4, unofficial] Vertex attributes are `uint` types. Packed by `VertexData1Encoder` and `VertexData2Encoder` (implementation details abstracted in TypeScript, but decoded via `.glslDecode()` methods in GLSL) [S4, unofficial].

## Background
Voxel mesh generation techniques have evolved from naive full-cube approaches to optimized face-emission methods [G]. Early implementations generated individual voxel faces per coordinate, appending to vertex and index buffers, which resulted in higher counts than greedy meshing [S1, unofficial]. Modern approaches often offload geometry creation to the GPU, decoding packed `uint` vertex attributes in the vertex shader to reconstruct positions and transform them to clip space, eliminating CPU-side draw call overhead [S4, unofficial]. Geometry shaders have also been used to convert voxel data into specific brick geometries by mapping alpha channel values to cube centers, computing faces, and discarding out-of-bounds vertices, relying on the graphics pipeline to handle duplicates via culling and z-tests [S3]. In neural voxel representations, self-bootstrap geometry generation prunes empty space using coarse initial tri-vectors without relying on external modules, maintaining high reconstruction quality [S2].

## Sources
[S1] Justinj68/OM3D_PROJECT, https://github.com/Justinj68/OM3D_PROJECT, fetched 2026-10-27 (unofficial)
[S2] Strivec: Sparse Tri-Vector Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01611, fetched 2026-10-26
[S3] Legolizer: A Real-Time System for Modeling and Rendering LEGO Representations of Boundary Models, https://doi.org/10.1109/sibgrapi.2009.18, fetched 2026-11-02
[S4] aresrpg/aresrpg-engine, https://github.com/aresrpg/aresrpg-engine, fetched 2026-10-27 (unofficial)
