# Basic Opaque Voxel Rendering Pipeline

Also called: Basic Opaque Rendering Pipeline, Voxel Chunk Rendering Pipeline

## Overview
The Basic Opaque Voxel Rendering Pipeline renders voxel-based geometry by converting voxel data into geometric primitives and submitting them to a standard rasterization pipeline [S1, unofficial][S2, unofficial]. It solves the performance bottleneck of traditional per-frame triangle mesh generation for dynamic voxel worlds [S1, unofficial][S2, unofficial]. Unlike standard polygonal rendering, it treats voxels as volumetric primitives and utilizes a 2D texture array for face textures with UV adjustments to prevent texture bleeding [S1, unofficial]. It is distinguished from its siblings by its focus on opaque, front-facing geometry with back-face culling and simple lighting models, serving as a baseline for more complex pipelines like [Voxel Rendering Pipeline](16079-voxel-rendering-pipeline.md) or [Forward Rendering Pipeline Integration](17677-forward-rendering-pipeline-integration.md) [S2, unofficial].

## How it works
The pipeline processes voxel chunks into GPU-drawable meshes and renders them using a fragment shader that samples a texture array [S1, unofficial].

### Inputs and Outputs
*   **Input**: Voxel chunk data containing block types (e.g., Air, Grass, Dirt, Metal, Glass, Machine) [S1, unofficial].
*   **Output**: Rasterized opaque pixels on the screen, with optional debug views for normals and linear depth [S2, unofficial].

### Data Structures
**Vertex Layout (WGSL)**:
The vertex shader expects the following attributes per vertex [S1, unofficial]:
*   `position`: `vec3<f32>` at location 0.
*   `normals`: `vec2<u32>` at location 1.
*   `uvs`: `vec2<u32>` at location 2.
*   `index`: `u32` at location 3.

**Fragment Shader Inputs**:
*   `uvs`: `vec2<f32>` interpolated from vertex shader [S1, unofficial].
*   `index`: `u32` interpolated from vertex shader [S1, unofficial].
*   `clip_position`: `vec4<f32>` builtin [S1, unofficial].

**Texture Binding**:
*   A 2D texture array (`texture_2d_array<f32>`) bound at group 1, binding 0 [S1, unofficial].
*   A sampler bound at group 1, binding 1, configured with `AddressMode::Repeat` and `FilterMode::Nearest` for both min and mag filters [S1, unofficial].

### Pipeline Configuration
The graphics pipeline is configured with the following settings [S2, unofficial]:
*   **Front Face**: Counter-Clockwise (CCW) [S2, unofficial].
*   **Depth Buffer**: `Depth32Float` [S2, unofficial].
*   **Culling**: Back-face culling enabled [S2, unofficial].
*   **Depth Write**: Enabled (standard for opaque rendering) [G].

### Algorithm Steps

1.  **Chunk Initialization and Request**:
    *   Calculate `chunks_to_spawn` as `(WORLD_SIZE / 2) + 1` [S1, unofficial].
    *   Generate requests for all chunk positions from `-chunks_to_spawn` to `chunks_to_spawn` in x, y, z [S1, unofficial].
    *   Sort requests by distance to origin (`Vec3::ZERO`) [S1, unofficial].
    *   Send `ClientMessage::RequestChunk` for each position [S1, unofficial].

2.  **Chunk Loading and Mesh Generation**:
    *   Upon receiving `ServerBlockMessage::Chunk`, decompress the data to a `Chunk` structure [S1, unofficial].
    *   Spawn an async task on `AsyncComputeTaskPool` to create the chunk mesh via `create_chunk_mesh` [S1, unofficial].
    *   The mesh generation process iterates through the voxel grid, determines visible faces based on neighbors, and generates vertices with positions, normals, UVs, and block indices [S1, unofficial].
    *   UV Adjustment: To prevent texture bleeding, if `uvs.x` is 0, set it to 0.001; else subtract 0.001. Same logic applies to `uvs.y` [S1, unofficial].

3.  **Mesh Spawning and Neighbor Connection**:
    *   Poll the async task. If ready, retrieve `chunk`, `mesh`, and `mesh_data` [S1, unofficial].
    *   Calculate `chunk_pos` and world position (`CHUNK_SIZE * chunk.pos`) [S1, unofficial].
    *   Create an `Arc<RwLock<Chunk>>` and insert into `loaded_chunks.ent_map` [S1, unofficial].
    *   Create `ChunkComp` and connect neighbors in 6 directions (Top, Bottom, Front, Back, Left, Right) using a `connect_neighbor` helper [S1, unofficial].
    *   If a neighbor exists, set neighbor references and mark the neighbor as dirty if necessary [S1, unofficial].
    *   Add `MaterialMeshBundle` with the mesh and material (using `ChunkTexture`) [S1, unofficial].
    *   Add a collider [S1, unofficial].
    *   Remove `CreateChunkTask` component [S1, unofficial].
    *   Cap updates per frame to `MAX_CHUNK_UPDATES_PER_FRAME` [S1, unofficial].

4.  **Dirty Chunk Update**:
    *   Iterate through loaded chunks. If `chunk.read_dirty()` is true [S1, unofficial]:
        *   Create a new mesh via `create_chunk_mesh` [S1, unofficial].

5.  **Rendering**:
    *   **Vertex Shader**: Transform position from local to clip space using `mesh_position_local_to_clip` with the model matrix [S1, unofficial]. Pass `uvs`, `normals`, and `index` to the fragment shader [S1, unofficial].
    *   **Fragment Shader**: Sample the 2D texture array using `input.uvs` and `input.index` as the array layer index [S1, unofficial]. Apply shading using sun, sky, and baked-AO lighting models [S2, unofficial]. For debug views, output normals or linear depth instead of color [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adjust_uv(uv: list[float]) -> list[float]:
    if uv[0] == 0.0:
        uv[0] = 0.001
    else:
        uv[0] -= 0.001
    if uv[1] == 0.0:
        uv[1] = 0.001
    else:
        uv[1] -= 0.001
    return uv

def block_to_index(block: str) -> int:
    mapping = {"Air": 0, "Grass": 1, "Dirt": 2, "Metal": 3, "Glass": 4, "Machine": 5}
    return mapping.get(block, 0)

def get_face_normal(direction: str) -> list[float]:
    normals = {
        "Top": [0, 1, 0], "Bottom": [0, -1, 0],
        "Front": [0, 0, 1], "Back": [0, 0, -1],
        "Left": [-1, 0, 0], "Right": [1, 0, 0]
    }
    return normals[direction]

def get_face_uv(block: str, direction: str) -> list[float]:
    return [0.0, 0.0]

def generate_face_vertices(block: str, direction: str, x: int, y: int, z: int) -> list[list[float]]:
    if direction == "Top":
        return [[x, y+1, z], [x+1, y+1, z], [x+1, y+1, z+1], [x, y+1, z+1]]
    elif direction == "Bottom":
        return [[x, y, z+1], [x+1, y, z+1], [x+1, y, z], [x, y, z]]
    elif direction == "Front":
        return [[x, y, z+1], [x+1, y, z+1], [x+1, y+1, z+1], [x, y+1, z+1]]
    elif direction == "Back":
        return [[x+1, y, z], [x, y, z], [x, y+1, z], [x+1, y+1, z]]
    elif direction == "Left":
        return [[x, y, z+1], [x, y, z], [x, y+1, z], [x, y+1, z+1]]
    elif direction == "Right":
        return [[x+1, y, z], [x+1, y, z+1], [x+1, y+1, z+1], [x+1, y+1, z]]
    return []

def generate_face_indices() -> list[int]:
    return [0, 1, 2, 0, 2, 3]

def get_neighbor_coords(x: int, y: int, z: int, direction: str) -> tuple[int, int, int]:
    if direction == "Top": return (x, y+1, z)
    if direction == "Bottom": return (x, y-1, z)
    if direction == "Front": return (x, y, z+1)
    if direction == "Back": return (x, y, z-1)
    if direction == "Left": return (x-1, y, z)
    if direction == "Right": return (x+1, y, z)
    return (x, y, z)

def create_chunk_mesh(chunk_data: dict, chunk_size: int) -> dict:
    vertices = []
    indices = []
    directions = ["Top", "Bottom", "Front", "Back", "Left", "Right"]
    
    for x in range(chunk_size):
        for y in range(chunk_size):
            for z in range(chunk_size):
                block = chunk_data.get((x, y, z))
                if block == "Air":
                    continue
                
                for direction in directions:
                    nx, ny, nz = get_neighbor_coords(x, y, z, direction)
                    if (nx < 0 or nx >= chunk_size or ny < 0 or ny >= chunk_size or nz < 0 or nz >= chunk_size or
                        chunk_data.get((nx, ny, nz)) == "Air"):
                        
                        face_verts = generate_face_vertices(block, direction, x, y, z)
                        face_uv = get_face_uv(block, direction)
                        adjusted_uv = adjust_uv(face_uv)
                        normal = get_face_normal(direction)
                        block_idx = block_to_index(block)
                        
                        for v in face_verts:
                            vertices.append({
                                "position": v,
                                "normals": normal,
                                "uvs": adjusted_uv,
                                "index": block_idx
                            })
                        indices.extend(generate_face_indices())
                        
    return {"vertices": vertices, "indices": indices}
```

### Parameters and Typical Values
*   **UV Bias**: 0.001 [S1, unofficial].
*   **Depth Buffer**: `Depth32Float` [S2, unofficial].
*   **Texture Filter**: `Nearest` [S1, unofficial].
*   **Chunk Size**: Defined by `CHUNK_SIZE` constant [S1, unofficial].
*   **Max Updates Per Frame**: `MAX_CHUNK_UPDATES_PER_FRAME` [S1, unofficial].

### Edge Cases and Pitfalls
*   **Texture Bleeding**: Without UV adjustment (adding/subtracting 0.001), nearest-neighbor filtering can cause bleeding from adjacent texels [S1, unofficial].
*   **Dirty State Management**: Neighbors must be marked dirty when a chunk's boundary blocks change, requiring efficient neighbor reference management [S1, unofficial].
*   **Frame Rate Caps**: Updates per frame are capped to prevent stuttering during chunk loading [S1, unofficial].

## Subtopics

### [Voxel Rendering Pipeline](16079-voxel-rendering-pipeline.md)
The Voxel Rendering Pipeline renders voxel-based geometry by decoupling the construction of voxel data from the final rasterization pass, utilizing either GPU-based ray tracing or CPU/GPU hybrid batched rendering. It solves the problem of efficiently displaying large, dynamic voxel worlds by avoiding the overhead of traditional triangle mesh generation for every frame. Unlike standard polygonal rendering, it treats voxels as volumetric primitives, either by ray-marching them in screen space or by batching them into instanced draw calls after a synchronous baking step. Choose this when dynamic updates are frequent and mesh regeneration is too costly.

### [Forward Rendering Pipeline Integration](17677-forward-rendering-pipeline-integration.md)
Forward Rendering Pipeline Integration incorporates voxel-based global illumination into a standard forward rendering pipeline by inserting dedicated rendering passes between the opaque and transparent geometry passes. It solves the problem of integrating volumetric lighting data into existing mesh-based renderers without requiring a full deferred rendering architecture. It is distinguished by its seamless integration with mesh rendering, enabling developers to mix voxel and mesh representations for different objects within the same scene. Choose this when voxel lighting needs to interact with standard mesh lighting in a forward renderer.

### WBOIT Rendering Pipeline
A graphics pipeline using Weighted Blended Order Independent Transparency (WBOIT) for translucent voxel meshes, sharing lighting and shadow infrastructure with non-voxel 3D rendering [S3]. It separates meshes into Opaque/Cutout and Translucent categories, rendering Opaque meshes with depth testing and lighting, then rendering Translucent meshes using Weighted Blended OIT accumulation, and finally composing the OIT result with the final frame buffer [S3]. Choose this when rendering translucent voxels (e.g., glass) without order-dependent transparency artifacts [S3].

## Operating characteristics
*   **Time Complexity**: Mesh generation is $O(N)$ where $N$ is the number of voxels in the chunk, but only visible faces are generated. Rendering is $O(F)$ where $F$ is the number of visible faces. [G]
*   **Memory Complexity**: $O(N)$ for chunk data and mesh buffers. [G]
*   **Performance**: Depends heavily on the number of visible faces and the efficiency of the async mesh generation. Capping updates per frame helps maintain consistent frame rates [S1, unofficial].
*   **Strengths**: Simple to implement, leverages standard rasterization pipelines, efficient for opaque geometry. [S2, unofficial]
*   **Limitations**: Not suitable for translucent voxels without additional passes (e.g., WBOIT). Mesh generation can be a bottleneck if not properly asynced. [S1, unofficial][G]

## Background
The Basic Opaque Voxel Rendering Pipeline is implemented in systems such as `spall_render` [S2, unofficial] and `logic_voxels` [S1, unofficial]. The approach of using 2D texture arrays for voxel faces and adjusting UVs to prevent bleeding is documented in these implementations [S1, unofficial].

## Sources
[S1] mwbryant/logic_voxels, https://github.com/mwbryant/logic_voxels, fetched 2026-10-27 (unofficial)
[S2] T05 — Visible voxel baseline (spall_mesh, spall_render), https://github.com/deranjer/spall/pull/10, fetched 2026-10-27 (unofficial)
[S3] V0.1.4 — Voxel engine design and implementation specification, https://github.com/EreliaStudio/Sparkle/pull/37, fetched 2026-10-26
