# Mesh Configuration and Data Structures

Also called: Block ID Data Structures, ChunkView and FluidQuad Layout, SurfaceMeshNodeTypes Attribute

## Overview
This method defines the attribute arrays and data layouts required to store topological node types and material block identifiers for a blocky surface mesh during assembly [G]. It distinguishes itself from sibling methods by focusing on attribute storage and identity mapping rather than geometric traversal or triangle emission [G].

## How it works
### Inputs and Outputs
*   **Inputs**: Chunk voxel data, a block type registry, chunk coordinates, per-chunk height, and a byte view for meshing [S1, unofficial].
*   **Outputs**: A vertex attribute array `SurfaceMeshNodeTypes` containing integer topology IDs [S2]; native JavaScript `Set` instances for material classification (`transparentSolidBlockIds`, `waterBlockIds`) [S1, unofficial]; a `ChunkView` structure [S1, unofficial]; and an optional `FluidQuad` structure [S1, unofficial].

### Data Structures and Layouts
#### 1. SurfaceMeshNodeTypes Attribute
An integer attribute array attached to the vertices of the surface mesh [S2]. It identifies the topological role of each vertex to enable debugging and specialized material routing [G].
*   **Type**: 32-bit integer.
*   **Location**: Vertex attributes.
*   **Mapping** [S2]:
    *   `2`: Normal Vertex
    *   `3`: Triple Line
    *   `4`: Quadruple Point
    *   `12`: Normal Vertex on the outer surface
    *   `13`: Triple Line on the outer surface
    *   `14`: Quadruple Point on the outer surface

#### 2. BlockId Data Structures
Data structures used to track which block types are present in a chunk to determine rendering behavior [G].
*   **Type**: Native JavaScript `Set` of integers [S1, unofficial].
*   **Constraint**: Must be registry-derived. Untrusted numeric inputs must be converted using `BlockId.result` API before building sets or maps [S1, unofficial].
*   **Performance**: Native `Set` is mandatory. Custom `HashSet` implementations are forbidden due to severe performance degradation (~400k membership tests per chunk) [S1, unofficial].
*   **Classification**: Transparent solids are split into two sets [S1, unofficial]:
    1.  `transparentSolidBlockIds`: For glass, leaves, etc. (atlas material + alpha blend).
    2.  `waterBlockIds`: For water (dedicated shader for ripples/refraction/variable height).

#### 3. ChunkView Structure
A view into the underlying voxel data for a specific chunk, used during meshing [G].
*   **Fields**: `coord` (chunk coordinates), `height` (per-chunk value), `byteView` (byte view for meshing) [S1, unofficial].
*   **Constraint**: Does not implicitly truncate or zero-pad different heights [S1, unofficial].
*   **Storage**: The `blockIndex` storage layout is identical to the reference implementation to allow direct use of reference chunk fixtures as golden inputs [S1, unofficial].

#### 4. FluidQuad Structure
Geometry properties for fluid rendering [G].
*   **Fields**: `direction` (flow vector), optional `flow` object (contains `direction` vector and `falling` flag), and geometry properties [S1, unofficial].

### Algorithm Steps
1.  Initialize native JavaScript `Set` instances for `transparentSolidBlockIds` and `waterBlockIds` [S1, unofficial].
2.  Validate incoming block identifiers using `BlockId.result` to ensure registry-derived values before set insertion [S1, unofficial].
3.  Iterate through chunk voxels, classify materials, and populate the respective `BlockId` sets using native `Set.add()` [S1, unofficial].
4.  Delegate geometric traversal and triangle emission to the parent method [Mesh Assembly and Data Structure](6268-mesh-assembly-and-data-structure.md) [G].
5.  Assign topological IDs to the `SurfaceMeshNodeTypes` vertex attribute array based on local connectivity and boundary status [S2].
6.  Construct `ChunkView` with chunk coordinates, height, and byte view, ensuring no implicit padding is applied [S1, unofficial].
7.  Populate `FluidQuad` with direction and flow flags if fluid geometry is present [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def configure_mesh_data(chunk_voxels, chunk_coord, chunk_height, byte_view, has_fluid, flow_direction, falling):
    # 1. Initialize native sets for block IDs [S1, unofficial]
    transparent_solid_ids = set()
    water_ids = set()

    # 2. Process voxels and populate block sets [S1, unofficial]
    for voxel in chunk_voxels:
        raw_id = voxel.block_id
        # Validate untrusted input via registry API [S1, unofficial]
        block_id = BlockId.result(raw_id)
        if voxel.material_type == 'water':
            water_ids.add(block_id)
        elif voxel.material_type in ('glass', 'leaves'):
            transparent_solid_ids.add(block_id)

    # 3. Assign SurfaceMeshNodeTypes to vertices [S2]
    # Mapping: 2=Normal, 3=Triple, 4=Quad, 12=Outer Normal, 13=Outer Triple, 14=Outer Quad
    node_type_map = {
        ('inner', 'face'): 2, ('inner', 'edge'): 3, ('inner', 'corner'): 4,
        ('outer', 'face'): 12, ('outer', 'edge'): 13, ('outer', 'corner'): 14
    }
    vertex_node_types = []
    for vertex in chunk_voxels.vertices:
        location = 'outer' if vertex.is_on_chunk_boundary else 'inner'
        topology = vertex.topology_category  # 'face', 'edge', or 'corner'
        vertex_node_types.append(node_type_map[(location, topology)])

    # 4. Construct ChunkView [S1, unofficial]
    chunk_view = {
        'coord': chunk_coord,
        'height': chunk_height,
        'byte_view': byte_view,
        'block_index_layout': 'reference_match'  # Matches reference implementation [S1, unofficial]
    }

    # 5. Construct FluidQuad [S1, unofficial]
    fluid_quad = None
    if has_fluid:
        fluid_quad = {
            'direction': flow_direction,
            'flow': {'direction': flow_direction, 'falling': falling}
        }

    return {
        'block_sets': {'transparent_solid': transparent_solid_ids, 'water': water_ids},
        'node_types': vertex_node_types,
        'chunk_view': chunk_view,
        'fluid_quad': fluid_quad
    }
```

### Edge Cases and Pitfalls
*   **Performance**: Using non-native `HashSet` implementations for block ID lookups causes severe performance degradation (~400k tests per chunk) [S1, unofficial].
*   **Untrusted Input**: Block IDs from external sources must be validated via `BlockId.result` to prevent registry corruption [S1, unofficial].
*   **Padding**: `ChunkView` does not handle implicit padding; the caller must ensure the byte view is correctly sized [S1, unofficial].
*   **Debugging**: The internal mesh structure is not visible in standard renderers. Use ParaView's Threshold filter on `SurfaceMeshNodeTypes` for values 2–4 and 'Surface With Edges' rendering to inspect [S2].

### Parameters
Not given in the sources.

## Operating characteristics
*   **Time Complexity**: Block set population is $O(N)$ where $N$ is the number of voxels in the chunk, with $O(1)$ average insertion for native `Set` [S1, unofficial].
*   **Memory Complexity**: $O(M)$ where $M$ is the number of unique block types in the chunk. The `SurfaceMeshNodeTypes` array scales as $O(V)$ where $V$ is the number of vertices [G].
*   **Strengths**: Native `Set` usage guarantees high performance for transparency culling. Explicit node typing enables precise debugging and material routing.
*   **Limitations**: Requires strict input validation via registry API. Debugging relies on external visualization tools due to non-visual ID encoding.

## Background
The `SurfaceMeshNodeTypes` attribute system originates from the DREAM.3D surface meshing tutorial, which uses integer IDs to distinguish internal from surface topology for debugging purposes [S2]. The block ID data structures, `ChunkView`, and `FluidQuad` layouts originate from the nerima-games/mc-meshing project, which optimizes for JavaScript performance and specific fluid rendering pipelines [S1, unofficial].

## Sources
[S1] nerima-games/mc-meshing, https://github.com/nerima-games/mc-meshing, fetched 2026-10-28 (unofficial)
[S2] SurfaceMeshing - DREAM.3D, https://dream3d.bluequartz.net/Help/2_Tutorials/SurfaceMeshing/, fetched 2026-10-30
