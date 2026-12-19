# Chunk Mesh Assembly

Also called: Mesh Assembly, Mesh Buffer Packing, PackedMeshBuffers, Procedural Voxel Mesh Generation, Section-based Mesh Building, Unity Mesh Configuration

## Overview
Chunk Mesh Assembly aggregates mesh data from multiple voxel layers (e.g., opaque, water, transparentSolid, fluids, specialBlocks) into contiguous typed arrays for GPU submission [S2, unofficial]. It builds on the neighbor-checking and face-culling principles defined in [Mesh Assembly and Data Structure](6268-mesh-assembly-and-data-structure.md) [G].

## How it works
The method operates on a prepared chunk data structure containing pre-computed mesh sections for various block types [S3, unofficial]. It iterates through these sections, allocates contiguous memory buffers for vertices and indices, and populates them by layer [S2, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `PreparedChunkMesh`: A structure containing the chunk coordinate, dimensions, and a map of block types to mesh sections (`FChunkMeshSection` or equivalent) [S3, unofficial].
    *   `BlockMaterials`: A map of block types to material references [S3, unofficial].
    *   `ChunkCoordinate`: The 3D or 2D index of the chunk in the world [S1, unofficial][S3, unofficial].
*   **Outputs**:
    *   A finalized `Mesh` object (e.g., Unity `Mesh`, Godot `ArrayMesh`) assigned to the chunk's renderer and collider [S1, unofficial][S3, unofficial].
    *   Metadata indicating collision status and shadow casting [S3, unofficial].

### Data Structures
The implementation relies on specific layouts for intermediate and final data:

1.  **MeshBufferGroup**: Tracks the offset and count for each layer within the final buffers [S2, unofficial].
    ```text
    MeshBufferGroup {
        layer: MeshBufferLayer,
        vertexOffset: number,
        vertexCount: number,
        indexOffset: number,
        indexCount: number
    }
    ```
2.  **PackedMeshBuffers**: The contiguous typed arrays used for GPU submission [S2, unofficial].
    ```text
    PackedMeshBuffers {
        positions: Float32Array,   // 3 floats per vertex (x, y, z)
        normals: Int8Array,        // 3 signed bytes per vertex (nx, ny, nz)
        blockIds: Uint16Array,     // 1 uint16 per vertex
        ambientOcclusion: Uint8Array, // 1 uint8 per vertex
        blockLight: Uint8Array,    // 1 uint8 per vertex
        skyLight: Uint8Array,      // 1 uint8 per vertex
        indices: Uint32Array,      // 6 indices per quad
        groups: MeshBufferGroup[]
    }
    ```
3.  **FChunkMeshSection**: Stores mesh data per block type [S3, unofficial].
    ```text
    FChunkMeshSection {
        Vertices: TArray<FVector>,
        Triangles: TArray<int32>,
        Normals: TArray<FVector>,
        UVs: TArray<FVector2D>
    }
    ```
4.  **FActiveChunk**: Tracks runtime state for the assembled chunk [S3, unofficial].
    ```text
    FActiveChunk {
        MeshComp: UProceduralMeshComponent*,
        PendingCollision: FChunkMeshSection,
        CollisionSectionIndex: int32,
        bHasCollision: bool,
        bCastsShadow: bool
    }
    ```

### Parameters
*   `BlockSize`: World units per voxel edge. Default is `100.f` [S3, unofficial].
*   `NO_AMBIENT_OCCLUSION`: Constant value `0` used when AO is not provided [S2, unofficial].
*   `NO_LIGHT`: Constant value `0` used when light data is not provided [S2, unofficial].
*   `FallbackMat`: The first non-null material found in `BlockMaterials` during initialization, used if a specific block type is missing [S3, unofficial].
*   `IndexFormat`: `UInt16` is used for index buffers [S1, unofficial].

### Steps
1.  **Change Detection**: Check if the chunk has changes (`chunkProperties.HasChanges`). If true, proceed to generate the mesh immediately [S1, unofficial].
2.  **Clear Existing**: Clear existing mesh sections on the component to prepare for rebuilding [S3, unofficial].
3.  **Calculate Quad Count**: Iterate over all layers in `MESH_BUFFER_LAYERS` to calculate the total number of quads (`totalQuadCount`) [S2, unofficial].
4.  **Allocate Buffers**: Allocate output arrays in `PackedMeshBuffers` based on `totalQuadCount`:
    *   `positions`: size `totalQuadCount * 4 * 3` (4 vertices per quad, 3 floats per vertex) [S2, unofficial].
    *   `normals`: size `totalQuadCount * 4 * 3` (3 signed bytes per vertex) [S2, unofficial].
    *   `indices`: size `totalQuadCount * 6` (6 indices per quad) [S2, unofficial].
    *   Other attributes (`blockIds`, `ao`, etc.): size `totalQuadCount * 4` [S2, unofficial].
5.  **Initialize Writer**: Create a writer with initial offsets (`indexOffset: 0`, `vertexOffset: 0`) and the allocated arrays [S2, unofficial].
6.  **Iterate Sections**: Loop through `Prepared.Sections` [S3, unofficial].
7.  **Process Layers**: For each layer in `MESH_BUFFER_LAYERS`:
    *   Record current offsets.
    *   Append quads for that layer to the buffers [S2, unofficial].
    *   Record new offsets in `MeshBufferGroup` [S2, unofficial].
    *   **Vertex Writing**: For opaque/water/transparentSolid layers, iterate quads, compute vertices from quad bounds, and write vertex data (position, normal, blockId, ao, lights) [S2, unofficial].
    *   **Index Writing**: Write 6 indices per quad using a triangle fan pattern (e.g., `0-1-2, 0-2-3` relative to the quad's local vertex indices) [S2, unofficial].
    *   **Material Lookup**: Look up the material for the block type [S3, unofficial].
8.  **Configure Mesh**:
    *   Set vertex buffer parameters with `vertexCount` and `MeshingVertexData.VertexBufferMemoryLayout` [S1, unofficial].
    *   Set index buffer parameters with `vertexCount` and `IndexFormat.UInt16` [S1, unofficial].
    *   Set submesh count to 1. Create a `SubMeshDescriptor` with index count `vertexCount` and set it as submesh 0 [S1, unofficial].
    *   Recalculate bounds [S1, unofficial].
9.  **Finalize**:
    *   Assign the mesh to the chunk's `MeshFilter` and `MeshCollider` [S1, unofficial].
    *   Enable the collider and renderer [S1, unofficial].
    *   Reset `HasChanges` to false and set `IsMeshGenerated` to true [S1, unofficial].
    *   Assign component and metadata to `OutChunk`: `MeshComp`, `CollisionSectionIndex` (points to next available section), `PendingCollision`, `bHasCollision=false`, `bCastsShadow=false` [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def assemble_chunk_mesh(prepared_chunk, block_materials, chunk_properties):
    # Step 1: Change Detection
    if not chunk_properties.has_changes:
        return None

    # Step 2: Clear Existing
    chunk_properties.sections.clear()

    # Step 3: Calculate Quad Count
    total_quad_count = 0
    for layer in MESH_BUFFER_LAYERS:
        for section in prepared_chunk.sections.values():
            total_quad_count += len(section.quads)

    # Step 4: Allocate Buffers
    positions = [0.0] * (total_quad_count * 4 * 3)
    normals = [0] * (total_quad_count * 4 * 3)
    indices = [0] * (total_quad_count * 6)
    block_ids = [0] * (total_quad_count * 4)
    ao_data = [0] * (total_quad_count * 4)
    block_light = [0] * (total_quad_count * 4)
    sky_light = [0] * (total_quad_count * 4)

    # Step 5: Initialize Writer
    vertex_offset = 0
    index_offset = 0
    section_index = 0
    mesh_buffer_groups = []

    # Step 6: Iterate Sections
    for block_type, section in prepared_chunk.sections.items():
        if len(section.vertices) == 0:
            continue

        layer = get_layer_for_block_type(block_type)
        start_vertex_offset = vertex_offset
        start_index_offset = index_offset

        # Step 7: Process Layers
        for quad in section.quads:
            base_vertex = vertex_offset
            for i in range(4):
                v = quad.vertices[i]
                positions[vertex_offset + i * 3] = v.x
                positions[vertex_offset + i * 3 + 1] = v.y
                positions[vertex_offset + i * 3 + 2] = v.z
                normals[vertex_offset + i * 3] = int(v.nx)
                normals[vertex_offset + i * 3 + 1] = int(v.ny)
                normals[vertex_offset + i * 3 + 2] = int(v.nz)
                block_ids[vertex_offset + i] = block_type
                ao_data[vertex_offset + i] = NO_AMBIENT_OCCLUSION
                block_light[vertex_offset + i] = NO_LIGHT
                sky_light[vertex_offset + i] = NO_LIGHT

            indices[index_offset] = base_vertex
            indices[index_offset + 1] = base_vertex + 1
            indices[index_offset + 2] = base_vertex + 2
            indices[index_offset + 3] = base_vertex
            indices[index_offset + 4] = base_vertex + 2
            indices[index_offset + 5] = base_vertex + 3

            vertex_offset += 12
            index_offset += 6

        mesh_buffer_groups.append(MeshBufferGroup(
            layer=layer,
            vertex_offset=start_vertex_offset,
            vertex_count=vertex_offset - start_vertex_offset,
            index_offset=start_index_offset,
            index_count=index_offset - start_index_offset
        ))
        section_index += 1

    # Step 8: Configure Mesh
    vertex_count = vertex_offset // 3
    index_count = index_offset

    vertex_buffer = positions[:vertex_count * 3]
    index_buffer = indices[:index_count]
    submesh = SubMeshDescriptor(start_index=0, index_count=index_count)
    mesh = create_mesh(vertex_buffer, index_buffer, submesh)
    assign_mesh_to_renderer(mesh)
    assign_mesh_to_collider(mesh)
    enable_collider()
    enable_renderer()

    # Step 9: Finalize
    chunk_properties.has_changes = False
    chunk_properties.is_mesh_generated = True

    return {
        'mesh_comp': mesh,
        'collision_section_index': section_index,
        'pending_collision': None,
        'b_has_collision': False,
        'b_casts_shadow': False
    }

# Constants and helpers
MESH_BUFFER_LAYERS = ['opaque', 'water', 'transparentSolid', 'fluids', 'specialBlocks']
NO_AMBIENT_OCCLUSION = 0
NO_LIGHT = 0
FallbackMat = None

def get_layer_for_block_type(block_type):
    return 'opaque'

class MeshBufferGroup:
    def __init__(self, layer, vertex_offset, vertex_count, index_offset, index_count):
        self.layer = layer
        self.vertex_offset = vertex_offset
        self.vertex_count = vertex_count
        self.index_offset = index_offset
        self.index_count = index_count

class SubMeshDescriptor:
    def __init__(self, start_index, index_count):
        self.start_index = start_index
        self.index_count = index_count

def create_mesh(vertex_buffer, index_buffer, submesh):
    return {'vertices': vertex_buffer, 'indices': index_buffer, 'submesh': submesh}

def assign_mesh_to_renderer(mesh): pass
def assign_mesh_to_collider(mesh): pass
def enable_collider(): pass
def enable_renderer(): pass
```

### Edge Cases and Pitfalls
*   **Empty Sections**: If `Prepared.Sections` contains sections with `Num() == 0` vertices, attempting to create a mesh section from them will result in invalid geometry. The algorithm must skip these sections [S3, unofficial].
*   **Missing Materials**: If a block type is not found in the `BlockMaterials` map, a null pointer dereference may occur during material assignment. The algorithm must fall back to `FallbackMat` [S3, unofficial].
*   **Precision**: Vertex positions are stored as `Float32`, which may lead to z-fighting in large worlds if not managed with appropriate camera near/far planes or floating-point precision techniques [G].
*   **Index Overflow**: The index buffer uses `UInt16`, limiting the maximum number of vertices per mesh to 65,535 [S1, unofficial].

## Subtopics

### [Section-based Mesh Generation](4220-section-based-mesh-generation.md)
A chunk-level surface extraction strategy that partitions a tall voxel chunk into horizontal slabs (sections) to enable efficient, localized geometry updates when voxels change. It solves the performance bottleneck of global remeshing in dynamic voxel worlds by limiting computational cost to the immediate vicinity of the change.

### [Chunk Region Meshing with Dirty Regions](4402-chunk-region-meshing-with-dirty-regions.md)
An incremental surface extraction method that generates geometry for a voxel chunk by processing only a specified subset of "dirty" cells, while consulting the complete chunk and neighbor data for visibility, ambient occlusion, and fluid interactions. It solves the performance bottleneck of full-chunk remeshing by decoupling geometry updates from frame rendering, ensuring that only modified regions trigger expensive mesh assembly.

### [VoxelMesher::build_mesh](12771-voxelmesher-build-mesh.md)
Constructs a Godot `ArrayMesh` from voxel buffer data, handling material assignment, surface assembly, and optional Transvoxel detail normal map generation. It serves as the final assembly step in the blocky meshing pipeline, converting abstract voxel topology into renderable geometry. It differs from [Section-based Mesh Generation](4220-section-based-mesh-generation.md) by assembling complete `ArrayMesh` objects with material handling rather than generating raw vertex buffers, and from [Chunk Region Meshing with Dirty Regions](4402-chunk-region-meshing-with-dirty-regions.md) by focusing on the mesh construction logic itself rather than the culling or region management.

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, S2, S3, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, S2, S3, unofficial].
*   **Measured Performance**: Not given in the sources [S1, S2, S3, unofficial].
*   **Scaling**: Not given in the sources [S1, S2, S3, unofficial].
*   **Strengths**: Efficiently handles multiple material layers and block types. Uses contiguous memory layouts for optimal GPU submission [S2, unofficial].
*   **Limitations**: Requires full remeshing if the chunk structure changes significantly. Index buffer size is limited by the chosen index format (e.g., `UInt16` limits to 65,535 vertices) [S1, unofficial].
*   **When to Use**: Not given in the sources [S1, S2, S3, unofficial].
*   **When Not to Use**: Not given in the sources [S1, S2, S3, unofficial].

## Background
Chunk Mesh Assembly aggregates data from multiple layers (opaque, water, transparent, etc.) into contiguous arrays for GPU submission [S2, unofficial]. It is used in engines like Unity and Godot to bridge voxel data structures and renderable meshes [S1, unofficial][S3, unofficial].

## Sources
[S1] Eldemarkki/Marching-Cubes-Terrain, https://github.com/Eldemarkki/Marching-Cubes-Terrain, fetched 2026-10-26 (unofficial)
[S2] nerima-games/mc-meshing, https://github.com/nerima-games/mc-meshing, fetched 2026-10-28 (unofficial)
[S3] HawkDev15/VoxelWorld, https://github.com/HawkDev15/VoxelWorld, fetched 2026-10-28 (unofficial)
