# Mesh Configuration and Data Structures

Also called: Block ID Data Structures, ChunkView and FluidQuad Layout, SurfaceMeshNodeTypes Attribute

## Overview
This method defines the data layouts and attribute mappings for assembling surface meshes from voxel blocks, specifically routing geometry into distinct rendering layers and assigning topological node identifiers [S1, unofficial][S2]. It differs from sibling methods by enforcing native JavaScript `Set` usage for block ID lookups to prevent performance regressions, and by defining explicit integer IDs for mesh topology nodes to enable internal structure visualization [S1, unofficial][S2].

## How it works
### Inputs and Outputs
**Inputs:**
* Raw voxel chunk data and configuration parameters [G].
* Block ID registry containing trusted, registry-derived values [S1, unofficial].

**Outputs:**
* Layer-separated mesh buffers (Opaque, Water, Transparent) [G].
* Vertex attributes including `SurfaceMeshNodeTypes` [S2].
* Internal data structures: `ChunkView`, `FluidQuad`, and Block ID sets [S1, unofficial].

### Data Structures and Layouts
#### 1. Block ID Management
Block IDs determine material properties and rendering layers [S1, unofficial].
* **Storage:** Native JavaScript `Set` objects [S1, unofficial].
* **Constraint:** Custom `HashSet` implementations are forbidden due to performance constraints (~400k membership tests per chunk) [S1, unofficial].
* **Security:** Untrusted numeric inputs must be converted using `BlockId.result` API before building sets or maps [S1, unofficial].
* **Classification:**
    * `transparentSolidBlockIds`: Contains glass, leaves, etc. (atlas material + alpha blend) [S1, unofficial].
    * `waterBlockIds`: Dedicated shader for ripples, refraction, and variable height [S1, unofficial].

#### 2. ChunkView Structure
Holds the state for a single chunk during meshing [S1, unofficial].
* **Fields:**
    * `coord`: Chunk coordinates [S1, unofficial].
    * `height`: Per-chunk height data [S1, unofficial].
    * `byteView`: Byte view for meshing operations [S1, unofficial].
* **Behavior:** Does not implicitly truncate or zero-pad different heights [S1, unofficial].
* **Storage Layout:** The `blockIndex` storage layout is identical to the reference implementation to allow direct use of reference chunk fixtures as golden inputs [S1, unofficial].

#### 3. FluidQuad Structure
Defines geometry properties for fluid surfaces [S1, unofficial].
* **Fields:**
    * `direction`: Flow direction [S1, unofficial].
    * `flow` (optional): Contains `direction` vector and `falling` flag [S1, unofficial].
    * Geometry properties: Standard mesh geometry data [S1, unofficial].

#### 4. SurfaceMeshNodeTypes Attribute
An integer attribute array sitting on the vertices of the surface mesh, identifying the topological type of each node [S2].

**Node Type Mapping:**

| Id Value | Node Type |
| :--- | :--- |
| 2 | Normal Vertex |
| 3 | Triple Line |
| 4 | Quadruple Point |
| 12 | Normal Vertex on the outer surface |
| 13 | Triple Line on the outer surface |
| 14 | Quadruple Point on the outer surface |

### Formulas and Parameters
* **Vertex Packing Format:** $V_{packed} = [x, y, z, \text{node\_type\_id}]$ where $x,y,z \in \mathbb{R}$ and $\text{node\_type\_id} \in \{2, 3, 4, 12, 13, 14\}$ [S2].
* **Index Offset Calculation:** $I_{final} = I_{local} + V_{offset}$ where $V_{offset}$ accumulates the total vertex count per layer [G].
* **Parameters:** Typical block ID registry sizes and chunk dimensions are Not given in the sources.

### Algorithm Steps
1. **Initialize Block ID Sets:**
    * Create `transparentSolidBlockIds` and `waterBlockIds` as native JavaScript `Set` instances [S1, unofficial].
    * Populate these sets using only registry-derived Block IDs [S1, unofficial]. Convert any untrusted inputs via `BlockId.result` [S1, unofficial].

2. **Prepare ChunkView:**
    * Instantiate `ChunkView` with `coord`, `height`, and `byteView` [S1, unofficial].
    * Ensure `byteView` is correctly mapped to the underlying voxel data without implicit truncation or zero-padding [S1, unofficial].

3. **Mesh Generation (Per Chunk):**
    * Iterate through exposed faces (quads/triangles) for solid voxels [G].
    * For each vertex generated, assign the appropriate `SurfaceMeshNodeTypes` ID based on its topological position (Normal, Triple Line, Quadruple Point, or Outer Surface variants) [S2].

4. **Layer Separation:**
    * Route generated geometry into distinct buffers based on the block ID of the source voxel [G].
    * If block ID is in `waterBlockIds`, route to Water layer [S1, unofficial].
    * If block ID is in `transparentSolidBlockIds`, route to Transparent layer [S1, unofficial].
    * Otherwise, route to Opaque layer [G].
    * Accumulate vertex and index offsets for each layer to enable efficient submesh creation [G].

5. **Attribute Packing:**
    * Interleave `SurfaceMeshNodeTypes` with geometric coordinates (positions) in the vertex buffer to minimize GPU memory bandwidth usage [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class BlockRegistry:
    """Minimal registry to satisfy self-contained pseudocode requirement."""
    def __init__(self, blocks):
        self.blocks = blocks  # list of (id, is_water, is_transparent)
    def get_all_blocks(self):
        return self.blocks
    def resolve(self, block_id):
        return block_id  # [S1, unofficial] - converts untrusted inputs
    def is_water(self, block_id):
        return any(b[0] == block_id and b[1] for b in self.blocks)
    def is_transparent(self, block_id):
        return any(b[0] == block_id and b[2] for b in self.blocks)

def assign_node_type(face):
    """Assigns SurfaceMeshNodeTypes ID based on topology [S2]."""
    is_outer = face.is_outer_surface
    if face.is_quadruple_point:
        return 14 if is_outer else 4
    elif face.is_triple_line:
        return 13 if is_outer else 3
    else:
        return 12 if is_outer else 2

def assemble_mesh(chunk_view, block_registry, exposed_faces):
    """
    Assembles surface mesh from chunk data, separating layers and assigning node types.
    """
    # 1. Initialize native Sets for block ID lookups [S1, unofficial]
    transparent_solid_ids = set()
    water_ids = set()
    
    # Populate sets from registry
    for block_id in block_registry.get_all_blocks():
        safe_id = block_registry.resolve(block_id)  # [S1, unofficial]
        if block_registry.is_water(safe_id):
            water_ids.add(safe_id)
        elif block_registry.is_transparent(safe_id):
            transparent_solid_ids.add(safe_id)
            
    # 2. Prepare ChunkView [S1, unofficial]
    # chunk_view is passed as input with coord, height, byte_view
    
    # 3. Generate Geometry & Route
    opaque_vertices, opaque_indices = [], []
    water_vertices, water_indices = [], []
    transparent_vertices, transparent_indices = [], []
    vertex_offset = 0
    
    for face in exposed_faces:
        block_id = face.block_id
        node_type_id = assign_node_type(face)  # Returns 2, 3, 4, 12, 13, or 14 [S2]
        
        # Pack vertex: (x, y, z, node_type_id)
        vertex_data = []
        for v in face.vertices:
            vertex_data.extend([v.x, v.y, v.z, node_type_id])
            
        if block_id in water_ids:
            water_vertices.extend(vertex_data)
            water_indices.extend([i + vertex_offset for i in face.indices])
        elif block_id in transparent_solid_ids:
            transparent_vertices.extend(vertex_data)
            transparent_indices.extend([i + vertex_offset for i in face.indices])
        else:
            opaque_vertices.extend(vertex_data)
            opaque_indices.extend([i + vertex_offset for i in face.indices])
            
        vertex_offset += len(face.vertices)
        
    return {
        'opaque': {'vertices': opaque_vertices, 'indices': opaque_indices},
        'water': {'vertices': water_vertices, 'indices': water_indices},
        'transparent': {'vertices': transparent_vertices, 'indices': transparent_indices}
    }
```

### Edge Cases and Pitfalls
* **Performance:** Using non-native `HashSet` implementations for block ID membership tests causes severe performance degradation (~400k tests per chunk) [S1, unofficial].
* **Security:** Using untrusted numeric inputs directly as block IDs without conversion via `BlockId.result` can lead to invalid lookups or security issues [S1, unofficial].
* **Visualization:** To debug mesh topology, users must apply a Threshold filter on the `SurfaceMeshNodeTypes` array for values 2 to 4 and use "Surface With Edges" rendering in ParaView [S2].

## Operating characteristics
* **Time Complexity:** Not given in the sources. The use of native `Set` ensures $O(1)$ average case for block ID lookups, critical for the ~400k tests per chunk [S1, unofficial].
* **Memory Complexity:** Not given in the sources. Vertex attributes are packed to minimize bandwidth [G], but storing `SurfaceMeshNodeTypes` adds a small per-vertex overhead [S2].
* **Strengths:** High performance due to native data structures; precise debugging capability via node type attributes; flexible layer separation for complex materials (water, glass, leaves) [S1, unofficial][S2].
* **Limitations:** Requires careful management of block ID registries; visualization of internal structure requires specific ParaView filters [S2].

## Background
The `SurfaceMeshNodeTypes` attribute and its specific integer mapping originate from the DREAM.3D surface meshing tutorial, which uses these IDs to distinguish between normal vertices, triple lines, and quadruple points for debugging internal mesh structures [S2]. The block ID data structures, `ChunkView`, and `FluidQuad` layouts are derived from the nerima-games/mc-meshing project, which emphasizes performance optimizations such as native JavaScript `Set` usage and specific storage layouts for golden input testing [S1, unofficial].

## Sources
[S1] nerima-games/mc-meshing, https://github.com/nerima-games/mc-meshing, fetched 2026-10-28 (unofficial)
[S2] SurfaceMeshing - DREAM.3D, https://dream3d.bluequartz.net/Help/2_Tutorials/SurfaceMeshing/, fetched 2026-10-30
