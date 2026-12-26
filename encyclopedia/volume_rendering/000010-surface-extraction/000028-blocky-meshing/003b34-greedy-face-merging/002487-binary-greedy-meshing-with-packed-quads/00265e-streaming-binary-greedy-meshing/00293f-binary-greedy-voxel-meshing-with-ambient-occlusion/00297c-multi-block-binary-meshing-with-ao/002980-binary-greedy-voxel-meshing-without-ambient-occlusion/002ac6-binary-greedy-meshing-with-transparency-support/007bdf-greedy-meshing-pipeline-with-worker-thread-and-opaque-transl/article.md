# Greedy Meshing Pipeline with Worker Thread and Opaque/Translucent Separation

Also called: Web Worker Greedy Meshing with Opaque/Translucent Separation

## Overview
This method is a 3D greedy meshing pipeline that sweeps across all six face directions to merge adjacent identical faces into maximal rectangles, while strictly separating the resulting geometry into opaque and translucent quad lists [S1, unofficial]. It distinguishes itself from its parent [Binary Greedy Meshing with Transparency Support](4839-binary-greedy-meshing-with-transparency-support.md) by offloading the meshing computation to a dedicated Web Worker thread and utilizing a data-driven `MeshSampleQuad` representation to reduce memory overhead and simplify worker-side processing [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A sparse map of voxel sections, where each section is a flat `Uint32Array` of block IDs. The pipeline requires the centre section plus its 26 immediate neighbours (3x3x3 volume) [S1, unofficial].
*   **Output:** Two `RenderBuffers` per section: one for opaque geometry and one for translucent geometry, containing flat typed arrays for positions, normals, UVs, ambient occlusion (AO), and tint colors [S1, unofficial].

**Data Structures:**
*   **MeshSampleQuad:** A simplified quad representation used by the worker instead of full `BakedModel` objects. It contains:
    *   `face`: The face direction (e.g., +X, -Y).
    *   `textureAtlasId`: Index into the texture atlas.
    *   `uvBounds`: UV coordinates for the texture.
    *   `tintColor`: Color tint index.
    *   `opacityFlag`: Boolean flag indicating if the quad is translucent [S1, unofficial].
*   **RenderBuffers:** Typed arrays matching the `BlockShader` attribute contract. It includes buffers for `position`, `normal`, `uv`, `ao`, and `tintColor`. The redundant `color` array and pre-baked face shading are dropped, as the shader derives shading from the normal [S1, unofficial].
*   **Opaque ID Set:** A set of blockstate IDs considered opaque, used for consistent face culling [S1, unofficial].

**Steps:**
1.  **Registry Initialization:** The main thread calls `setBakedModelRegistry()` to provide the worker with blockstate data. The worker receives an `INIT_REGISTRIES` message containing the opaque ID set and `UPDATE_BAKED_CACHE` messages containing `[stateId, MeshSampleQuad[]][]` entries [S1, unofficial].
2.  **Section Gathering:** `WorldRenderer` gathers the centre section and its 26 neighbours. Each section is decompressed into a flat `Uint32Array` [S1, unofficial].
3.  **Job Dispatch:** The main thread sends a `MESH_REQUEST` message to the worker, transferring the centre section and the sparse neighbour map as zero-copy `Uint32Array` buffers [S1, unofficial].
4.  **Sampling:** `SectionSampler` provides padded read access to the centre section and its 26 neighbours via a sparse map. It handles coordinate routing and treats missing neighbours as uniform air to handle boundary conditions [S1, unofficial].
5.  **Meshing:** `GreedyMesher` executes the 3D greedy meshing algorithm:
    *   It sweeps across all 6 face directions [S1, unofficial].
    *   It uses `MeshSampleQuad` as the resolver (the worker-side simplified `BakedQuad` form) [S1, unofficial].
    *   It fixes the Z-sweep axis assignment by permuting `(x, y, z, w, h)` per face direction for `MeshBuilder` [S1, unofficial].
    *   It merges adjacent identical faces into maximal rectangles [S1, unofficial].
    *   It separates quads at generation time based on the `BakedQuad.isTranslucent` flag [S1, unofficial].
6.  **Building:** `MeshBuilder` converts the greedy-mesher quads into flat typed arrays suitable for `Three.js BufferGeometry`. It handles UV tiling for merged quads and per-vertex AO baking [S1, unofficial].
7.  **Response:** The worker sends a `MESH_RESPONSE` message containing the completed opaque and translucent `RenderBuffers`, which are transferred back to the main thread [S1, unofficial].
8.  **Rendering:** The main thread uploads the buffers to separate `Three.js BufferGeometry` objects, one for the opaque pass and one for the translucent pass [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Main Thread
def on_mesh_request(section_id, centre_data, neighbour_map):
    # centre_data and neighbour_map are Uint32Array, transferred zero-copy
    worker.postMessage({
        type: 'MESH_REQUEST',
        section_id: section_id,
        centre: centre_data,
        neighbours: neighbour_map
    }, [centre_data, neighbour_map])

def on_mesh_response(section_id, opaque_buffer, translucent_buffer):
    # opaque_buffer and translucent_buffer are RenderBuffers
    opaque_geometries[section_id] = create_buffer_geometry(opaque_buffer)
    translucent_geometries[section_id] = create_buffer_geometry(translucent_buffer)

# Worker Thread
def on_message(msg):
    if msg.type == 'INIT_REGISTRIES':
        opaque_id_set = set(msg.opaque_ids)
        baked_cache = msg.baked_cache # Map<stateId, MeshSampleQuad[]>
    elif msg.type == 'UPDATE_BAKED_CACHE':
        for state_id, quads in msg.entries:
            baked_cache[state_id] = quads
    elif msg.type == 'MESH_REQUEST':
        centre = msg.centre
        neighbours = msg.neighbours
        
        # Create sampler
        sampler = SectionSampler(centre, neighbours)
        
        # Run greedy meshing
        opaque_quads = []
        translucent_quads = []
        
        for face_direction in [FACE_POS_X, FACE_NEG_X, FACE_POS_Y, FACE_NEG_Y, FACE_POS_Z, FACE_NEG_Z]:
            # Permute axes for current face direction
            permuted_axes = get_permuted_axes(face_direction)
            
            # Sweep and merge
            quads = greedy_sweep(sampler, face_direction, permuted_axes, baked_cache, opaque_id_set)
            
            for quad in quads:
                if quad.is_translucent:
                    translucent_quads.append(quad)
                else:
                    opaque_quads.append(quad)
        
        # Build buffers
        opaque_buffer = MeshBuilder.build(opaque_quads)
        translucent_buffer = MeshBuilder.build(translucent_quads)
        
        # Send response
        post_message({
            type: 'MESH_RESPONSE',
            section_id: msg.section_id,
            opaque: opaque_buffer,
            translucent: translucent_buffer
        }, [opaque_buffer, translucent_buffer])

# SectionSampler
class SectionSampler:
    def __init__(self, centre, neighbours):
        self.centre = centre
        self.neighbours = neighbours # Sparse map: (dx, dy, dz) -> Uint32Array
    
    def get_block(self, x, y, z):
        # Determine which section contains (x, y, z)
        # Route to centre or neighbour based on relative coordinates
        # If neighbour is missing, return AIR_ID
        pass

# GreedyMesher
def greedy_sweep(sampler, face_direction, axes, baked_cache, opaque_ids):
    quads = []
    # Iterate over the 2D plane of the face direction
    # For each cell, check if it is solid and matches the face direction
    # If so, expand to find maximal rectangle
    # Resolve texture using baked_cache and MeshSampleQuad
    # Add to quads list
    return quads

# MeshBuilder
def build(quads):
    positions = []
    normals = []
    uvs = []
    aos = []
    tints = []
    
    for quad in quads:
        # Generate vertices for the maximal rectangle
        # Apply UV tiling
        # Bake per-vertex AO
        # Append to buffers
        pass
    
    return RenderBuffer(positions, normals, uvs, aos, tints)
```

**Parameters:**
*   **Padded Section Data:** Includes the centre section plus 26 neighbours [S1, unofficial].
*   **Opaque ID Set:** Derived from the `BakedModelRegistry` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Missing Neighbours:** Treated as uniform air to handle boundary conditions [S1, unofficial].
*   **Unknown Block IDs:** Emit nothing rather than falling back to a cube, handled by data-driven rules [S1, unofficial].
*   **Axis Assignment:** The Z-sweep axis assignment must be correctly permuted per face direction to ensure proper meshing [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels in the 3x3x3 section volume (27 sections total). The greedy meshing step is efficient due to maximal rectangle merging.
*   **Memory Complexity:** Low overhead due to the use of `MeshSampleQuad` instead of full `BakedModel` objects. Zero-copy buffer transfers minimize memory duplication between main and worker threads [S1, unofficial].
*   **Performance:** Offloading to a Web Worker allows the main thread to remain responsive. Zero-copy transfers reduce serialization overhead [S1, unofficial].
*   **Strengths:** Separation of opaque and translucent geometry allows for correct rendering order and alpha blending. Data-driven architecture simplifies adding new blocks [S1, unofficial].
*   **Limitations:** Requires a Web Worker environment. Boundary conditions must be handled carefully with the padded neighbour map [S1, unofficial].

## Background
This method was implemented as part of the MC-Universal-Planner project, specifically in Pull Request #1, to improve the performance and correctness of voxel meshing in a web-based environment [S1, unofficial]. It builds upon the principles of binary greedy meshing with transparency support, adding worker-based parallelism and explicit opaque/translucent separation [S1, unofficial].

## Sources
[S1] Implement greedy meshing pipeline with worker thread and opaque/translucent separation, https://github.com/DreamerTone/MC-Universal-Planner/pull/1, fetched 2026-11-08 (unofficial)
