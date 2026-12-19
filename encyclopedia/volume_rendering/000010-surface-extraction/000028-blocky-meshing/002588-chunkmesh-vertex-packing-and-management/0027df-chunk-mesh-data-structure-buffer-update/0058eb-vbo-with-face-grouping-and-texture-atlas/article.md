# VBO with Face Grouping and Texture Atlas

Also called: ChunkMesh Texture-Atlas VBO Management, Face Grouping, Texture Atlas Grouping

## Overview
This method groups faces into Vertex Buffer Objects (VBOs) based on texture and face orientation to avoid rebuilding buffers every frame and minimize texture changes [S1, unofficial]. It pools faces across chunks into shared buffers and separates face normals into shader uniforms rather than vertex attributes [S1, unofficial]. It builds on [Chunk Mesh Data Structure & Buffer Update](4182-chunk-mesh-data-structure-buffer-update.md) by defining how that data is packed into GPU buffers [G].

## How it works
**Inputs:** Visible chunks containing polygonized faces [S1, unofficial].
**Outputs:** A set of VBOs grouped by texture and face orientation, and corresponding draw calls [S1, unofficial].

**Data Structures:**
1. **Face Pool:** A contiguous array of face descriptors containing `texture_id`, `face_type` (NORTH, SOUTH, EAST, WEST, TOP, BOTTOM), and `vertex_indices` [G].
2. **VBO:** A GPU buffer containing vertex data (positions, UVs) indexed by the Face Pool [G].

**Steps:**
1. **Frustum Culling:** Test chunk centers against a frustum expanded by half a block; discard chunks entirely outside this volume [S1, unofficial].
2. **Polygonization & Interior Culling:** For each visible chunk, generate faces and cull interior faces (faces adjacent to another solid block) [S1, unofficial].
3. **Face Grouping:** Iterate through generated faces and group them by `texture_id` [S1, unofficial]. Within each texture group, sort faces by `face_type` so indices for the same orientation are adjacent in the element array [S1, unofficial]. Pack faces into VBOs; multiple chunks share a single VBO until it is "full" [S1, unofficial].
4. **Normal Handling:** Do not store face normals in the VBO; instead, compute the normalized, projected normal for each face type and upload it as a shader uniform [S1, unofficial].
5. **Rendering:** For each texture group VBO, set the texture atlas uniform, then for each face type (NORTH, SOUTH, etc.), set the corresponding normal uniform and call `glDrawRangeElements` using the subset of indices for that face type [S1, unofficial].
6. **Lifecycle Management:** Create VBOs when chunks become visible and destroy them when invisible for a long time to keep memory consumption down [S1, unofficial]. Re-polygonize and update VBOs only when a chunk is edited [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
NORTH, SOUTH, EAST, WEST, TOP, BOTTOM = 0, 1, 2, 3, 4, 5
FACE_NORMALS = {
    NORTH: (0, 0, 1), SOUTH: (0, 0, -1),
    EAST: (1, 0, 0), WEST: (-1, 0, 0),
    TOP: (0, 1, 0), BOTTOM: (0, -1, 0)
}

def is_chunk_in_frustum(chunk_center, frustum_min, frustum_max):
    return frustum_min.x <= chunk_center.x <= frustum_max.x and \
           frustum_min.y <= chunk_center.y <= frustum_max.y and \
           frustum_min.z <= chunk_center.z <= frustum_max.z

def get_normal_uniform(face_type):
    return FACE_NORMALS[face_type]

def generate_faces(chunk):
    # [G] Standard polygonization step: emit visible quads, cull interior faces
    return chunk.visible_faces

def bind_texture_atlas(tex_id):
    # [G] Standard GPU state: bind texture atlas to active slot
    pass

def get_or_create_vbo_for_texture(tex_id):
    # [G] Standard GPU allocation: return existing buffer or allocate new one
    return VBO()

def set_shader_uniform(name, value):
    # [G] Standard GPU state: upload uniform to shader program
    pass

class VBO:
    def append_indices(self, indices):
        # [G] Standard GPU buffer update: append to index buffer
        pass
    def draw_range_elements(self, face_type):
        # [G] Standard GPU draw call: glDrawRangeElements equivalent
        pass

def render_voxel_world(chunks, frustum_min, frustum_max, texture_atlas):
    visible_chunks = []
    for chunk in chunks:
        if is_chunk_in_frustum(chunk.center, frustum_min, frustum_max):
            visible_chunks.append(chunk)

    face_groups = {}
    for chunk in visible_chunks:
        if not chunk.is_polygonized:
            chunk.faces = generate_faces(chunk)
            chunk.is_polygonized = True
        for face in chunk.faces:
            tex_id = face.texture_id
            face_type = face.type
            if tex_id not in face_groups:
                face_groups[tex_id] = {}
            if face_type not in face_groups[tex_id]:
                face_groups[tex_id][face_type] = []
            face_groups[tex_id][face_type].append(face.vertex_indices)

    for tex_id, type_groups in face_groups.items():
        bind_texture_atlas(tex_id)
        vbo = get_or_create_vbo_for_texture(tex_id)
        for face_type in [NORTH, SOUTH, EAST, WEST, TOP, BOTTOM]:
            if face_type in type_groups:
                indices = type_groups[face_type]
                if not indices:
                    continue
                vbo.append_indices(indices)
                set_shader_uniform("normal", get_normal_uniform(face_type))
                vbo.draw_range_elements(face_type)
```

**Parameters:**
*   **Frustum Expansion:** Half a block size [S1, unofficial].
*   **VBO Capacity:** Faces are packed into shared VBOs until full, similar to `malloc` allocation [S1, unofficial].

**Edge Cases:**
*   **Dynamic Destruction:** If blocks are destroyed dynamically, a secondary smaller buffer for recently modified blocks can mitigate rebuilding the entire large buffer every frame [S2, unofficial].
*   **Precision:** Normals are pre-computed and normalized [S1, unofficial].

## Subtopics

### Single-Buffer Transparent Block Batching
A variant for transparent geometry (e.g., water) where all visible transparent blocks are grouped into a single large VBO and rendered in one draw call after opaque blocks [S2, unofficial]. This replaces per-chunk VAO/VBO setups for transparency [S2, unofficial]. It requires walking the octree to identify visible transparent blocks and appending their indices to the single buffer [S2, unofficial]. A pitfall is dynamic block destruction, which may require a second smaller buffer for recently modified blocks to avoid rebuilding the entire large buffer every frame [S2, unofficial].

### [Texture/Material Grouping for State Minimization](22137-texture-material-grouping-for-state-minimization.md)
An optimization strategy that groups objects sharing the same shader parameters and textures to minimize state changes. It solves the performance bottleneck caused by frequent driver overhead from binding new textures and uniforms per object. It sets itself apart from [Instanced Rendering](16287-instanced-rendering.md) by not requiring geometry reuse or transformation matrix buffers, and from [VBO with Face Grouping and Texture Atlas](16286-vbo-with-face-grouping-and-texture-atlas.md) by focusing on shader/uniform state rather than just vertex buffer layout.

## Operating characteristics
*   **Time Complexity:** $O(N)$ for face generation and grouping, where $N$ is the number of visible faces [G]. Draw calls are proportional to the number of texture/orientation groups, not individual chunks or faces [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for VBO storage [G]. Memory is reused across frames, reducing allocation overhead [S1, unofficial].
*   **Performance:** Significantly reduces draw call overhead and state changes [S1, unofficial]. The biggest speedup comes from culling interior faces and avoiding per-frame VBO rebuilds [S1, unofficial].
*   **Strengths:** Efficient for static or semi-static voxel worlds [G]. Minimizes CPU-GPU bandwidth for buffer updates [S1, unofficial].
*   **Limitations:** Requires re-polygonization only when chunks are edited, which is rare compared to rendering [S1, unofficial].
*   **When to Use:** Voxel games with large, mostly static worlds [G].
*   **When Not to Use:** Highly dynamic scenes with frequent block changes require careful buffer management to avoid excessive rebuilds [G].

## Background
This method is inspired by rendering techniques used in voxel games like Minecraft [S1, unofficial]. It addresses the "death by a thousand cuts" problem of excessive function calls and state changes [S1, unofficial]. The approach of grouping faces by texture and orientation, and using uniforms for normals, was described in community discussions on game development forums [S1, unofficial].

## Sources
[S1] How can I improve rendering speeds of a Voxel/Minecraft type game?, https://gamedev.stackexchange.com/questions/22664/how-can-i-improve-rendering-speeds-of-a-voxel-minecraft-type-game, fetched 2026-10-27 (unofficial)
[S2] Storing rendering data for voxel game 1 VAO and VBO or 1 for every chunk, https://gamedev.stackexchange.com/questions/135793/storing-rendering-data-for-voxel-game-1-vao-and-vbo-or-1-for-every-chunk, fetched 2026-10-26 (unofficial)
