# Chunk Mesh Assembly

Also called: Mesh Assembly, Mesh Buffer Packing, PackedMeshBuffers, Procedural Voxel Mesh Generation, Section-based Mesh Building, Unity Mesh Configuration

## Overview
Chunk Mesh Assembly aggregates mesh data from multiple rendering layers (opaque, water, transparentSolid, crossPlants, fluids, specialBlocks) into contiguous typed arrays for GPU submission [S2, unofficial].

## How it works
**Inputs:**
*   Voxel data store (block types) [S1, unofficial].
*   Color store (optional) [S1, unofficial].
*   Chunk coordinate [S1, unofficial].
*   Prepared mesh sections map containing vertices, triangles, normals, and UVs per block type [S3, unofficial].
*   Block materials map [S3, unofficial].

**Outputs:**
*   A configured mesh object with vertex and index buffers populated [S1, unofficial][S3, unofficial].
*   Updated chunk metadata including collision flags and shadow casting state [S3, unofficial].

**Data Structures:**
*   `PackedMeshBuffers`: `{ positions: Float32Array, normals: Int8Array, blockIds: Uint16Array, ambientOcclusion: Uint8Array, blockLight: Uint8Array, skyLight: Uint8Array, indices: Uint32Array, groups: MeshBufferGroup[] }` [S2, unofficial].
*   `MeshBufferGroup`: `{ layer: MeshBufferLayer, vertexOffset: number, vertexCount: number, indexOffset: number, indexCount: number }` [S2, unofficial].
*   `FChunkMeshSection`: Stores `Vertices` (TArray<FVector>), `Triangles` (TArray<int32>), `Normals` (TArray<FVector>), `UVs` (TArray<FVector2D>) [S3, unofficial].
*   `FPreparedChunkMesh`: Holds `ChunkIndex`, `SizeX`, `SizeY`, `Sections` (TMap<EBlockType, FChunkMeshSection>), and `CollisionSection` [S3, unofficial].

**Steps:**
1.  Check `chunkProperties.HasChanges` [S1, unofficial]. If true, call `GenerateMeshImmediate` [S1, unofficial].
2.  In `GenerateMeshImmediate`, call `VoxelWorld.VoxelMesher.CreateMesh` with the voxel data store, color store, and chunk coordinate [S1, unofficial]. If the result is null, return [S1, unofficial].
3.  Calculate total quad count across all layers in `MESH_BUFFER_LAYERS` [S2, unofficial].
4.  Clear existing mesh sections on the component [S3, unofficial].
5.  Allocate output arrays: positions/normals size = `quadCount * 4 * 3`; indices size = `quadCount * 6`; auxiliary arrays size = `quadCount * 4` [S2, unofficial].
6.  Initialize writer with `indexOffset: 0` and `vertexOffset: 0` [S2, unofficial].
7.  Iterate over `Prepared.Sections` map [S3, unofficial]. Skip sections where `Section.Vertices.Num() == 0` to avoid invalid mesh section creation [S3, unofficial].
8.  For each layer in `MESH_BUFFER_LAYERS`: record current offsets, append quads for that layer, record new offsets in `MeshBufferGroup` [S2, unofficial].
9.  Look up material for the block type [S3, unofficial]. If not found, use `FallbackMat` (first non-null material in `BlockMaterials`) to prevent null pointer dereference [S3, unofficial].
10. Configure mesh vertex buffer params with `vertexCount` and `MeshingVertexData.VertexBufferMemoryLayout` [S1, unofficial]. Set index buffer params with `vertexCount` and `IndexFormat.UInt16` [S1, unofficial].
11. Create mesh section using `CreateMeshSection` with vertices, triangles, normals, UVs, empty color/tangent arrays, and `false` for `bUpdateBounds` [S3, unofficial].
12. Increment `SectionIndex` after each successfully created section [S3, unofficial].
13. Set submesh count to 1 [S1, unofficial]. Create a `SubMeshDescriptor` with index count `vertexCount` and set it as submesh 0 [S1, unofficial]. Recalculate bounds [S1, unofficial].
14. Assign component and metadata to `OutChunk`: `MeshComp`, `CollisionSectionIndex` (points to next available section), `PendingCollision`, `bHasCollision=false`, `bCastsShadow=false` [S3, unofficial].
15. Assign mesh to chunk's `MeshFilter` and `MeshCollider` [S1, unofficial]. Enable collider and renderer [S1, unofficial]. Reset `HasChanges` to false and set `IsMeshGenerated` to true [S1, unofficial].

**Formulas & Layouts:**
*   Vertex layout: 3 floats per vertex (x, y, z), 3 signed bytes per vertex (nx, ny, nz) [S2, unofficial].
*   Index layout: 6 indices per quad (2 triangles), vertex offsets relative to the start of the positions array [S2, unofficial].
*   Triangle fan indexing: `0-1-2, 0-2-3` [S2, unofficial].

**Parameters:**
*   `BlockSize`: Static constexpr float defining world units per voxel edge. Default value is `100.f` [S3, unofficial].
*   `NO_AMBIENT_OCCLUSION`: Constant value `0` used when AO is not provided [S2, unofficial].
*   `NO_LIGHT`: Constant value `0` used when light data is not provided [S2, unofficial].
*   `FallbackMat`: `UMaterialInterface*` assigned to the first non-null material found in `BlockMaterials` map during initialization [S3, unofficial].

**Pitfalls:**
*   Empty vertex arrays in `Prepared.Sections` cause invalid mesh section creation; handled by skipping sections with `Num() == 0` [S3, unofficial].
*   Missing block type in `BlockMaterials` map prevents null pointer dereference during material assignment; falls back to `FallbackMat` [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def assemble_chunk_mesh(chunk_properties, voxel_store, color_store, chunk_coordinate, prepared_sections, block_materials):
    # 1. Change Detection
    if not chunk_properties.has_changes:
        return

    # 2. Geometry Generation
    mesh_result = voxel_mesher.create_mesh(voxel_store, color_store, chunk_coordinate)
    if mesh_result is None:
        return

    # 3. Buffer Allocation
    total_quads = sum(len(layer.quads) for layer in mesh_result.layers)
    positions = [0.0] * (total_quads * 4 * 3)
    normals = [0] * (total_quads * 4 * 3)
    indices = [0] * (total_quads * 6)
    block_ids = [0] * (total_quads * 4)
    ao_data = [0] * (total_quads * 4)
    light_data = [0] * (total_quads * 4)

    # 4. Initialization
    mesh_sections = []
    vertex_offset = 0
    index_offset = 0
    mesh_groups = []

    # 5. Layer Iteration
    for layer in mesh_result.layers:
        start_vertex = vertex_offset
        start_index = index_offset

        for quad in layer.quads:
            # Compute vertices from quad bounds
            verts = compute_quad_vertices(quad)

            # Write vertex data
            for i in range(4):
                positions[(vertex_offset + i) * 3 : (vertex_offset + i + 1) * 3] = verts[i]
                normals[(vertex_offset + i) * 3 : (vertex_offset + i + 1) * 3] = quad.normal
            block_ids[(vertex_offset) * 4 : (vertex_offset + 1) * 4] = [quad.block_id, 0, 0, 0]
            ao_data[(vertex_offset) * 4 : (vertex_offset + 1) * 4] = [quad.ao if quad.ao is not None else 0, 0, 0, 0]
            light_data[(vertex_offset) * 4 : (vertex_offset + 1) * 4] = [quad.light if quad.light is not None else 0, 0, 0, 0]

            # Write indices (triangle fan: 0-1-2, 0-2-3)
            base_idx = index_offset
            indices[index_offset : index_offset + 6] = [base_idx, base_idx + 1, base_idx + 2, base_idx, base_idx + 2, base_idx + 3]

            vertex_offset += 4
            index_offset += 6

        mesh_groups.append({
            'layer': layer.name,
            'vertexOffset': start_vertex,
            'vertexCount': vertex_offset - start_vertex,
            'indexOffset': start_index,
            'indexCount': index_offset - start_index
        })

    # 6. Mesh Construction
    mesh = create_mesh()
    mesh.set_vertex_buffer_params(vertex_count=vertex_offset // 4, layout=VertexBufferMemoryLayout)
    mesh.set_index_buffer_params(vertex_count=vertex_offset // 4, format=IndexFormat.UInt16)
    mesh.set_submesh_count(1)
    mesh.set_submesh(0, create_submesh_descriptor(index_count=vertex_offset // 4))
    mesh.recalculate_bounds()

    # 7. Material Assignment
    fallback_mat = find_first_non_null_material(block_materials)
    for layer in mesh_result.layers:
        layer.material = block_materials.get(layer.block_type, fallback_mat)

    # 8. Finalization
    mesh_filter.mesh = mesh
    mesh_collider.shared_mesh = mesh
    chunk_properties.has_changes = False
    chunk_properties.is_mesh_generated = True

def compute_quad_vertices(quad):
    return [quad.min, quad.min + quad.dx, quad.min + quad.dy, quad.min + quad.dx + quad.dy]

def create_mesh():
    return type('Mesh', (), {'set_vertex_buffer_params': lambda **k: None, 'set_index_buffer_params': lambda **k: None, 'set_submesh_count': lambda n: None, 'set_submesh': lambda i, s: None, 'recalculate_bounds': lambda: None})()

def create_submesh_descriptor(index_count):
    return {'indexCount': index_count}

def find_first_non_null_material(materials):
    for mat in materials.values():
        if mat is not None:
            return mat
    return None
```

## Subtopics

### [Section-based Mesh Generation](4220-section-based-mesh-generation.md)
Partitions a tall voxel chunk into horizontal slabs to enable efficient, localized geometry updates when voxels change. Choose when dynamic voxel worlds require limiting computational cost to the immediate vicinity of a change.

### [Chunk Region Meshing with Dirty Regions](4402-chunk-region-meshing-with-dirty-regions.md)
Generates geometry for a voxel chunk by processing only a specified subset of "dirty" cells. Choose when decoupling geometry updates from frame rendering is necessary to ensure only modified regions trigger expensive mesh assembly.

### [VoxelMesher::build_mesh](12771-voxelmesher-build-mesh.md)
Constructs a Godot `ArrayMesh` from voxel buffer data, handling material assignment and optional Transvoxel detail normal map generation. Choose when the final assembly step requires converting abstract voxel topology into renderable geometry with material handling.

## Operating characteristics
The method executes deterministically and produces byte-identical output on every machine for given fixtures, enabling exact quad count verification rather than relying on timing benchmarks [S2, unofficial]. Contiguous buffer allocation requires pre-calculation of the total quad count before writing geometry [S2, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Eldemarkki/Marching-Cubes-Terrain, https://github.com/Eldemarkki/Marching-Cubes-Terrain, fetched 2026-10-26 (unofficial)
[S2] nerima-games/mc-meshing, https://github.com/nerima-games/mc-meshing, fetched 2026-10-28 (unofficial)
[S3] HawkDev15/VoxelWorld, https://github.com/HawkDev15/VoxelWorld, fetched 2026-10-28 (unofficial)
