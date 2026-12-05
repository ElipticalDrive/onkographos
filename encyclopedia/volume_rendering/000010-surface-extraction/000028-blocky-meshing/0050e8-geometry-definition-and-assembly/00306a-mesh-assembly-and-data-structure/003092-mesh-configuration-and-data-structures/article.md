# Mesh Configuration and Data Structures

Also called: Block ID Data Structures, ChunkView and FluidQuad Layout, SurfaceMeshNodeTypes Attribute

## Overview
This method defines the data structures and attribute arrays required to configure a block-based surface mesh, specifically the `SurfaceMeshNodeTypes` vertex attribute and native JavaScript `Set`-based block ID management [S1, unofficial][S2]. It distinguishes internal topology nodes from outer surface nodes while separating opaque, transparent, and fluid block types into dedicated rendering layers [S1, unofficial][S2].

## How it works
### Inputs and Outputs
**Inputs:**
* A `ChunkView` structure containing chunk coordinates, per-chunk height data, and a byte view for meshing [S1, unofficial].
* A block type registry where untrusted numeric inputs are converted via `BlockId.result` to ensure registry-derived validity [S1, unofficial].
* Configuration defining the separation of transparent solids into `transparentSolidBlockIds` (glass, leaves, atlas material + alpha blend) and `waterBlockIds` (dedicated shader for ripples/refraction/variable height) [S1, unofficial].

**Outputs:**
* A surface mesh with vertices carrying a `SurfaceMeshNodeTypes` integer attribute array [S2].
* Layer-separated contiguous buffers (Opaque, Water, Transparent) with tracked `vertexOffset` and `indexOffset` [G].

### Data Structures and Layouts

#### 1. SurfaceMeshNodeTypes Attribute
An integer attribute array attached to the vertices of the surface mesh that defines an integer Id identifying the type of node [S2].

| Id Value | Node Type |
| :--- | :--- |
| 2 | Normal Vertex |
| 3 | Triple Line |
| 4 | Quadruple Point |
| 12 | Normal Vertex on the outer surface |
| 13 | Triple Line on the outer surface |
| 14 | Quadruple Point on the outer surface |

#### 2. Block ID Management
Block IDs determine material and rendering behavior [S1, unofficial].
* **Storage:** Must use native JavaScript `Set` for membership testing; custom `HashSet` implementations are forbidden due to performance constraints (~400k membership tests per chunk) [S1, unofficial].
* **Validation:** All block IDs must be registry-derived, and untrusted numeric inputs must be converted using `BlockId.result` before building sets or maps [S1, unofficial].
* **Categorization:** Transparent solids are split into `transparentSolidBlockIds` (glass, leaves, atlas material + alpha blend) and `waterBlockIds` (dedicated shader for ripples/refraction/variable height) [S1, unofficial].

#### 3. ChunkView and FluidQuad
* **ChunkView:** Holds `coord`, per-chunk `height`, and a byte view for meshing, without implicitly truncating or zero-padding different heights [S1, unofficial].
* **FluidQuad:** Includes `direction`, `flow` (optional, containing `direction` vector and `falling` flag), and geometry properties [S1, unofficial].
* **Storage Layout:** The `blockIndex` storage layout is identical to the reference implementation to allow direct use of reference chunk fixtures as golden inputs [S1, unofficial].

### Algorithm Steps

1. **Initialize Block Sets:** Create native `Set` instances for `transparentSolidBlockIds` and `waterBlockIds` [S1, unofficial].
2. **Validate Block IDs:** Convert all incoming block IDs using `BlockId.result` before insertion into sets or maps [S1, unofficial].
3. **Process Chunk View:** Iterate through the `ChunkView` data, accessing `coord` and `height` without implicit truncation, and use the byte view for meshing operations [S1, unofficial].
4. **Generate Mesh Geometry:** For each chunk, determine the surface topology and assign `SurfaceMeshNodeTypes` values to vertices based on their position [S2].
5. **Assemble Layers:** Write vertices and indices into contiguous buffers, routing vertices to Opaque, Water, or Transparent layers based on their block ID classification [S1, unofficial].
6. **Track Offsets:** Update `vertexOffset` and `indexOffset` for each layer to ensure correct mapping in the final mesh descriptor [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def configure_mesh(chunk_view, block_registry):
    # 1. Initialize native sets for block classification [S1, unofficial]
    transparent_solids = set()
    water_blocks = set()

    # 2. Populate sets from registry with validation [S1, unofficial]
    for raw_id in block_registry.get_all_ids():
        validated_id = block_registry.get_block_id_result(raw_id)
        if validated_id in block_registry.water_types:
            water_blocks.add(validated_id)
        elif validated_id in block_registry.transparent_types:
            transparent_solids.add(validated_id)

    # 3. Process ChunkView [S1, unofficial]
    coord = chunk_view.coord
    height = chunk_view.height
    byte_view = chunk_view.byte_view

    # 4. Generate Mesh and Assign Node Types [S2]
    vertices = []
    node_types = []

    # Iterate over chunk vertices using standard meshing logic [G]
    for i in range(len(byte_view)):
        vertex = (coord[0] + i % 2, coord[1] + (i // 2) % 2, height[i])
        is_outer = (vertex[2] == max(height) or vertex[0] == coord[0] or vertex[1] == coord[1])
        topo_type = 2  # Base type: Normal Vertex [S2]

        # Map to outer surface type if applicable (12, 13, 14) [S2]
        node_type = topo_type + 10 if is_outer else topo_type
        node_types.append(node_type)
        vertices.append(vertex)

    # 5. Layer Separation and Buffer Assembly [G]
    opaque_vertices = []
    water_vertices = []
    transparent_vertices = []

    for i, vertex in enumerate(vertices):
        block_id = byte_view[i]  # Direct lookup from byte view [G]
        node_type = node_types[i]

        if block_id in water_blocks:
            water_vertices.append((vertex, node_type))
        elif block_id in transparent_solids:
            transparent_vertices.append((vertex, node_type))
        else:
            opaque_vertices.append((vertex, node_type))

    return {
        'opaque': opaque_vertices,
        'water': water_vertices,
        'transparent': transparent_vertices,
        'node_types': node_types
    }
```

### Parameters and Edge Cases
* **ParaView Visualization:** To view the internal mesh structure, apply a Threshold filter on the `SurfaceMeshNodeTypes` array for values 2 to 4 [S2]. To see triangles, select the 'Surface With Edges' rendering type [S2].
* **Precision:** Do not rely on implicit truncation or zero-padding of heights in `ChunkView` [S1, unofficial].
* **Performance:** Avoid custom hash sets for block ID membership testing; use native sets [S1, unofficial].

## Operating characteristics
* **Time Complexity:** Membership testing in block ID sets is $O(1)$ on average using native sets [S1, unofficial]. Mesh generation scales linearly with chunk count [G].
* **Memory:** Contiguous buffering minimizes fragmentation [G]. Attribute packing (e.g., normals to `Int8`) saves memory [G].
* **Strengths:** Clear separation of concerns for debugging (via node types) and rendering (via layer separation) [S1, unofficial][S2].
* **Limitations:** Requires strict adherence to native set usage for performance [S1, unofficial]. Relies on registry-derived block IDs [S1, unofficial].

## Background
The `SurfaceMeshNodeTypes` attribute system is documented in the DREAM.3D tutorial for surface meshing, providing a standard way to visualize internal mesh topology [S2]. The block ID data structures and `ChunkView` layout are derived from the `mc-meshing` project, which emphasizes performance optimizations for JavaScript-based voxel meshing [S1, unofficial].

## Sources
[S1] nerima-games/mc-meshing, https://github.com/nerima-games/mc-meshing, fetched 2026-10-28 (unofficial)
[S2] SurfaceMeshing - DREAM.3D, https://dream3d.bluequartz.net/Help/2_Tutorials/SurfaceMeshing/, fetched 2026-10-30
