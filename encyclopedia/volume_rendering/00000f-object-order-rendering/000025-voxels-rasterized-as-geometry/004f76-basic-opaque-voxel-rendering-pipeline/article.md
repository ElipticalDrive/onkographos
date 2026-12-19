# Basic Opaque Voxel Rendering Pipeline

Also called: Basic Opaque Rendering Pipeline, Voxel Chunk Rendering Pipeline

## Overview
The Basic Opaque Voxel Rendering Pipeline renders voxel-based geometry by converting voxel data into geometric primitives (typically cubes or quads) and submitting them to a standard rasterization pipeline [S1, unofficial][S2, unofficial]. It solves the problem of efficiently displaying large, dynamic voxel worlds by avoiding the overhead of traditional triangle mesh generation for every frame, instead relying on batched rendering or instancing after a synchronous baking step [S1, unofficial][S2, unofficial]. Unlike standard polygonal rendering, it treats voxels as volumetric primitives, often utilizing a 2D texture array for face textures with UV adjustments to prevent texture bleeding [S1, unofficial]. It is distinguished from its siblings by its focus on opaque, front-facing geometry with back-face culling and simple lighting models, serving as a baseline for more complex pipelines like [Voxel Rendering Pipeline](16079-voxel-rendering-pipeline.md) or [Forward Rendering Pipeline Integration](17677-forward-rendering-pipeline-integration.md).

## How it works
The pipeline processes voxel chunks into GPU-drawable meshes and renders them using a fragment shader that samples a texture array.

### Inputs and Outputs
*   **Input**: Voxel chunk data (block types, e.g., Air, Grass, Dirt, Metal, Glass, Machine) [S1, unofficial].
*   **Output**: Rasterized opaque pixels on the screen, with optional debug views (normals, linear depth) [S2, unofficial].

### Data Structures
**Vertex Layout (WGSL)**:
The vertex shader expects the following attributes per vertex [S1, unofficial]:
*   `position`: `vec3<f32>` at location 0.
*   `normals`: `vec2<u32>` at location 1 (likely encoding normal direction as integer indices or quantized values) [S1, unofficial].
*   `uvs`: `vec2<u32>` at location 2 (likely encoding texture atlas UVs) [S1, unofficial].
*   `index`: `u32` at location 3 (likely the block type or face index) [S1, unofficial].

**Fragment Shader Inputs**:
*   `uvs`: `vec2<f32>` interpolated from vertex shader [S1, unofficial].
*   `index`: `u32` interpolated from vertex shader [S1, unofficial].
*   `clip_position`: `vec4<f32>` builtin [S1, unofficial].

**Texture Binding**:
*   A 2D texture array (`texture_2d_array<f32>`) bound at group 1, binding 0 [S1, unofficial].
*   A sampler bound at group 1, binding 1, configured with `AddressMode::Repeat` and `FilterMode::Nearest` for both min and mag filters [S1, unofficial].

### Pipeline Configuration
The graphics pipeline is configured with the following settings [S2, unofficial]:
*   **Front Face**: Counter-Clockwise (CCW).
*   **Depth Buffer**: `Depth32Float`.
*   **Culling**: Back-face culling enabled.
*   **Depth Write**: Enabled (for opaque rendering).

### Algorithm Steps

1.  **Chunk Initialization and Request**:
    *   Calculate `chunks_to_spawn` as `(WORLD_SIZE / 2) + 1` [S1, unofficial].
    *   Generate requests for all chunk positions from `-chunks_to_spawn` to `chunks_to_spawn` in x, y, z [S1, unofficial].
    *   Sort requests by distance to origin (`Vec3::ZERO`) [S1, unofficial].
    *   Send `ClientMessage::RequestChunk` for each position [S1, unofficial].

2.  **Chunk Loading and Mesh Generation**:
    *   Upon receiving `ServerBlockMessage::Chunk`, decompress the data to a `Chunk` structure [S1, unofficial].
    *   Spawn an async task on `AsyncComputeTaskPool` to create the chunk mesh via `create_chunk_mesh` [S1, unofficial].
    *   The mesh generation process involves:
        *   Iterating through the voxel grid.
        *   For each filled block, determining visible faces based on neighbors [S1, unofficial].
        *   Generating vertices with positions, normals, UVs, and block indices [S1, unofficial].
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
        *   Update the mesh handle [S1, unofficial].
        *   Update the collider [S1, unofficial].

5.  **Rendering**:
    *   **Vertex Shader**:
        *   Transform position from local to clip space using `mesh_position_local_to_clip` with the model matrix [S1, unofficial].
        *   Pass `uvs`, `normals`, and `index` to the fragment shader [S1, unofficial].
    *   **Fragment Shader**:
        *   Sample the 2D texture array using `input.uvs` and `input.index` as the array layer index [S1, unofficial].
        *   Apply shading using sun, sky, and baked-AO lighting models [S2, unofficial].
        *   For debug views, output normals or linear depth instead of color [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Vertex Shader (WGSL-like pseudocode)
fn vertex_main(
    position: vec3<f32>,
    normals: vec2<u32>,
    uvs: vec2<u32>,
    index: u32
) -> VertexOutput {
    var out: VertexOutput;
    
    // Transform to clip space
    out.clip_position = mesh_position_local_to_clip(position);
    
    // Pass through attributes
    out.normals = normals;
    out.index = index;
    
    // UV adjustment to prevent texture bleeding
    var uv_f32: vec2<f32> = vec2<f32>(uvs);
    if (uv_f32.x == 0.0) {
        uv_f32.x = 0.001;
    } else {
        uv_f32.x -= 0.001;
    }
    if (uv_f32.y == 0.0) {
        uv_f32.y = 0.001;
    } else {
        uv_f32.y -= 0.001;
    }
    out.uvs = uv_f32;
    
    return out;
}

# Fragment Shader (WGSL-like pseudocode)
@group(1) @binding(0) var tex_array: texture_2d_array<f32>;
@group(1) @binding(1) var samp: sampler;

fn fragment_main(
    input: VertexOutput
) -> @location(0) vec4<f32> {
    // Sample texture array using index as layer
    let color = textureSample(tex_array, samp, input.uvs, f32(input.index));
    
    // Apply lighting model (Sun + Sky + Baked AO)
    // Note: Exact lighting formula not provided in sources, assumed standard PBR or simple diffuse
    let lit_color = apply_lighting(color, input.normals);
    
    return lit_color;
}

# Chunk Mesh Generation Logic
fn create_chunk_mesh(chunk: Chunk) -> MeshData {
    let vertices = [];
    let indices = [];
    
    for x in 0..CHUNK_SIZE:
        for y in 0..CHUNK_SIZE:
            for z in 0..CHUNK_SIZE:
                let block = chunk.get_block(x, y, z);
                if block == Block::Air:
                    continue;
                
                # Check 6 neighbors
                for direction in [Top, Bottom, Front, Back, Left, Right]:
                    let neighbor_block = chunk.get_neighbor_block(x, y, z, direction);
                    if neighbor_block == Block::Air:
                        # Generate face for this direction
                        let face_vertices = generate_face_vertices(block, direction, x, y, z);
                        let face_indices = generate_face_indices();
                        let face_uv = get_face_uv(block, direction);
                        let face_normal = get_face_normal(direction);
                        
                        # Add to vertex buffer with adjusted UVs
                        for v in face_vertices:
                            vertices.append(Vertex {
                                position: v.pos,
                                normals: encode_normal(face_normal),
                                uvs: adjust_uv(face_uv),
                                index: block_to_index(block)
                            });
                        
                        # Add to index buffer
                        indices.append(face_indices);
    
    return MeshData { vertices, indices };
}

fn adjust_uv(uv: vec2<f32>) -> vec2<f32>:
    if uv.x == 0.0:
        uv.x = 0.001;
    else:
        uv.x -= 0.001;
    if uv.y == 0.0:
        uv.y = 0.001;
    else:
        uv.y -= 0.001;
    return uv;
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
A graphics pipeline using Weighted Blended Order Independent Transparency (WBOIT) for translucent voxel meshes, sharing lighting and shadow infrastructure with non-voxel 3D rendering [S3]. It separates meshes into Opaque/Cutout and Translucent categories, rendering Opaque meshes with depth testing and lighting, then rendering Translucent meshes using Weighted Blended OIT accumulation, and finally composing the OIT result with the final frame buffer [S3]. Choose this when rendering translucent voxels (e.g., glass) without order-dependent transparency artifacts.

## Operating characteristics
*   **Time Complexity**: Mesh generation is $O(N)$ where $N$ is the number of voxels in the chunk, but only visible faces are generated. Rendering is $O(F)$ where $F$ is the number of visible faces.
*   **Memory Complexity**: $O(N)$ for chunk data and mesh buffers.
*   **Performance**: Depends heavily on the number of visible faces and the efficiency of the async mesh generation. Capping updates per frame helps maintain consistent frame rates [S1, unofficial].
*   **Strengths**: Simple to implement, leverages standard rasterization pipelines, efficient for opaque geometry.
*   **Limitations**: Not suitable for translucent voxels without additional passes (e.g., WBOIT). Mesh generation can be a bottleneck if not properly asynced.
*   **When to Use**: For opaque voxel worlds where performance is critical and transparency is not required.
*   **When Not to Use**: For scenes requiring complex lighting interactions with voxels (use Forward Rendering Pipeline Integration) or translucent voxels (use WBOIT).

## Background
The Basic Opaque Voxel Rendering Pipeline is a foundational technique in voxel rendering, often implemented in game engines and voxel editors. It is exemplified by implementations like `spall_render` [S2, unofficial] and `logic_voxels` [S1, unofficial]. The approach of using 2D texture arrays for voxel faces and adjusting UVs to prevent bleeding is a common optimization in voxel rendering [S1, unofficial]. The use of async mesh generation and chunk-based updates is a standard pattern for handling large voxel worlds [S1, unofficial].

## Sources
[S1] mwbryant/logic_voxels, https://github.com/mwbryant/logic_voxels, fetched 2026-10-27 (unofficial)
[S2] T05 — Visible voxel baseline (spall_mesh, spall_render), https://github.com/deranjer/spall/pull/10, fetched 2026-10-27 (unofficial)
[S3] V0.1.4 — Voxel engine design and implementation specification, https://github.com/EreliaStudio/Sparkle/pull/37, fetched 2026-10-26
