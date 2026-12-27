# Greedy Meshing Pipeline with Worker Thread and Opaque/Translucent Separation

Also called: Web Worker Greedy Meshing with Opaque/Translucent Separation

## Overview
This method is a 3D greedy meshing pipeline that sweeps across all six face directions to merge adjacent identical faces into maximal rectangles, while strictly separating the resulting geometry into opaque and translucent quad lists [S1, unofficial]. It distinguishes itself from its parent [Binary Greedy Meshing with Transparency Support](4839-binary-greedy-meshing-with-transparency-support.md) by offloading the meshing computation to a dedicated Web Worker thread and utilizing a data-driven `MeshSampleQuad` representation to reduce memory overhead and simplify worker-side processing [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A sparse map of voxel sections, where each section is a flat `Uint32Array` of block IDs. The pipeline requires the centre section plus its 26 immediate neighbours [S1, unofficial].
*   **Output:** Two `RenderBuffers` per section: one for opaque geometry and one for translucent geometry, containing flat typed arrays for positions, normals, UVs, ambient occlusion (AO), and tint colors [S1, unofficial].

**Data Structures:**
*   **MeshSampleQuad:** A simplified quad representation used by the worker instead of full `BakedModel` objects. It contains: `face` (face direction), `textureAtlasId` (index into the texture atlas), `uvBounds` (UV coordinates), `tintColor` (color tint index), and `opacityFlag` (boolean indicating translucency) [S1, unofficial].
*   **RenderBuffers:** Typed arrays matching the `BlockShader` attribute contract. It includes buffers for `position`, `normal`, `uv`, `ao`, and `tintColor` [S1, unofficial]. The redundant `color` array and pre-baked face shading are dropped, as the shader derives shading from the normal [S1, unofficial].
*   **Opaque ID Set:** A set of blockstate IDs considered opaque, used for consistent face culling [S1, unofficial].

**Steps:**
1.  **Registry Initialization:** The main thread calls `setBakedModelRegistry()` to provide the worker with blockstate data [S1, unofficial]. The worker receives an `INIT_REGISTRIES` message containing the opaque ID set and `UPDATE_BAKED_CACHE` messages containing `[stateId, MeshSampleQuad[]][]` entries [S1, unofficial].
2.  **Section Gathering:** `WorldRenderer` gathers the centre section and its 26 neighbours [S1, unofficial]. Each section is decompressed into a flat `Uint32Array` [S1, unofficial].
3.  **Job Dispatch:** The main thread sends a `MESH_REQUEST` message to the worker, transferring the centre section and the sparse neighbour map as zero-copy `Uint32Array` buffers [S1, unofficial].
4.  **Sampling:** `SectionSampler` provides padded read access to the centre section and its 26 neighbours via a sparse map [S1, unofficial]. It handles coordinate routing and treats missing neighbours as uniform air to handle boundary conditions [S1, unofficial].
5.  **Meshing:** `GreedyMesher` executes the 3D greedy meshing algorithm [S1, unofficial]. It sweeps across all 6 face directions [S1, unofficial]. It uses `MeshSampleQuad` as the resolver (the worker-side simplified `BakedQuad` form) [S1, unofficial]. It fixes the Z-sweep axis assignment by permuting `(x, y, z, w, h)` per face direction for `MeshBuilder` [S1, unofficial]. It merges adjacent identical faces into maximal rectangles [S1, unofficial]. It separates quads at generation time based on the `BakedQuad.isTranslucent` flag [S1, unofficial].
6.  **Building:** `MeshBuilder` converts the greedy-mesher quads into flat typed arrays suitable for `Three.js BufferGeometry` [S1, unofficial]. It handles UV tiling for merged quads and per-vertex AO baking [S1, unofficial].
7.  **Response:** The worker sends a `MESH_RESPONSE` message containing the completed opaque and translucent `RenderBuffers`, which are transferred back to the main thread [S1, unofficial].
8.  **Rendering:** The main thread uploads the buffers to separate `Three.js BufferGeometry` objects, one for the opaque pass and one for the translucent pass [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants for face directions
FACE_DIRS = [
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1)
]

SECTION_SIZE = 16  # Standard voxel section dimension

class RenderBuffer:
    def __init__(self):
        self.positions = []
        self.normals = []
        self.uvs = []
        self.aos = []
        self.tints = []

class MeshSampleQuad:
    def __init__(self, face, tex_id, uv_min, uv_max, tint_idx, is_translucent):
        self.face = face
        self.tex_id = tex_id
        self.uv_min = uv_min
        self.uv_max = uv_max
        self.tint_idx = tint_idx
        self.is_translucent = is_translucent

class SectionSampler:
    def __init__(self, centre_data, neighbour_map):
        self.centre = centre_data
        self.neighbours = neighbour_map  # dict mapping (dx, dy, dz) to Uint32Array

    def get_block(self, x, y, z):
        dx, dy, dz = x // SECTION_SIZE, y // SECTION_SIZE, z // SECTION_SIZE
        if dx == 0 and dy == 0 and dz == 0:
            idx = (x % SECTION_SIZE) + (y % SECTION_SIZE) * SECTION_SIZE + (z % SECTION_SIZE) * SECTION_SIZE * SECTION_SIZE
            return self.centre[idx]
        key = (dx, dy, dz)
        if key in self.neighbours:
            nx, ny, nz = x % SECTION_SIZE, y % SECTION_SIZE, z % SECTION_SIZE
            idx = nx + ny * SECTION_SIZE + nz * SECTION_SIZE * SECTION_SIZE
            return self.neighbours[key][idx]
        return 0  # AIR_ID

def get_permuted_axes(face_dir):
    # Permutes (x, y, z, w, h) per face direction for MeshBuilder
    # w and h represent the two axes orthogonal to the face normal
    if face_dir == (1, 0, 0) or face_dir == (-1, 0, 0):
        return ('y', 'z', 'y', 'z')
    elif face_dir == (0, 1, 0) or face_dir == (0, -1, 0):
        return ('x', 'z', 'x', 'z')
    else:
        return ('x', 'y', 'x', 'y')

def greedy_sweep(sampler, face_dir, axes, baked_cache, opaque_ids):
    quads = []
    # Iterate over the 2D plane orthogonal to face_dir
    # For each cell, check if solid and matches face direction
    # Expand to find maximal rectangle
    # Resolve texture using baked_cache and MeshSampleQuad
    # Unknown block IDs emit nothing based on data-driven rules
    return quads

def build_buffers(quads):
    buf = RenderBuffer()
    for quad in quads:
        # Generate vertex positions and normals for the maximal rectangle
        # Apply UV tiling based on uv_min/uv_max
        # Bake per-vertex AO
        # Append to buf.positions, buf.normals, buf.uvs, buf.aos, buf.tints
        pass
    return buf

def process_mesh_request(centre_data, neighbour_map, baked_cache, opaque_ids):
    sampler = SectionSampler(centre_data, neighbour_map)
    opaque_quads = []
    translucent_quads = []

    for face_dir in FACE_DIRS:
        permuted_axes = get_permuted_axes(face_dir)
        quads = greedy_sweep(sampler, face_dir, permuted_axes, baked_cache, opaque_ids)
        for q in quads:
            if q.is_translucent:
                translucent_quads.append(q)
            else:
                opaque_quads.append(q)

    opaque_buf = build_buffers(opaque_quads)
    translucent_buf = build_buffers(translucent_quads)
    return opaque_buf, translucent_buf
```

**Parameters:**
*   **Padded Section Data:** Includes the centre section plus 26 neighbours [S1, unofficial].
*   **Opaque ID Set:** Derived from the `BakedModelRegistry` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Missing Neighbours:** Treated as uniform air to handle boundary conditions [S1, unofficial].
*   **Unknown Block IDs:** Emit nothing rather than falling back to a cube, handled by data-driven rules [S1, unofficial].
*   **Axis Assignment:** The Z-sweep axis assignment must be correctly permuted per face direction to ensure proper meshing [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Low overhead due to the use of `MeshSampleQuad` instead of full `BakedModel` objects [S1, unofficial]. Zero-copy buffer transfers minimize memory duplication between main and worker threads [S1, unofficial].
*   **Performance:** Offloading to a Web Worker allows the main thread to remain responsive [S1, unofficial]. Zero-copy transfers reduce serialization overhead [S1, unofficial].
*   **Strengths:** Separation of opaque and translucent geometry allows for correct rendering order and alpha blending [S1, unofficial]. Data-driven architecture simplifies adding new blocks [S1, unofficial].
*   **Limitations:** Requires a Web Worker environment [S1, unofficial]. Boundary conditions must be handled carefully with the padded neighbour map [S1, unofficial].

## Background
Implemented in Pull Request #1 of the referenced repository to improve voxel meshing performance and correctness in a web-based environment [S1, unofficial]. It builds upon [Binary Greedy Meshing with Transparency Support](4839-binary-greedy-meshing-with-transparency-support.md) by adding worker-based parallelism and explicit opaque/translucent separation [S1, unofficial].

## Sources
[S1] Implement greedy meshing pipeline with worker thread and opaque/translucent separation, https://github.com/DreamerTone/MC-Universal-Planner/pull/1, fetched 2026-11-08 (unofficial)
