# G-Buffer Rasterization (Voxel Rendering Pass)

Also called: Front Framebuffer Pass, Voxel Grid Rasterizer

## Overview
This method performs the initial rasterization pass for voxelization, rendering scene geometry into a multi-target framebuffer (G-Buffer) to capture position, normal, and albedo data [S1, unofficial]. It differs from standard deferred shading by configuring the output targets specifically for subsequent voxelization algorithms rather than screen-space lighting [S1, unofficial]. It builds on [Voxelization Pass](13160-voxelization-pass.md) by providing the raw geometric data required for that stage [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Active camera list, mesh list, voxel grid parameters (`grid.offset`), previous frame G-Buffer state.
*   **Outputs:** Updated G-Buffer textures (Position, Normal, Albedo, Picker), Depth-Stencil buffer.

**Data Structures:**
*   **G-Buffer:** A Framebuffer Object (FBO) with 3 or 4 color attachments plus a depth-stencil target [S1, unofficial].
    *   Target 0: Position.
    *   Target 1: Normal.
    *   Target 2: Albedo.
    *   Target 3 (Optional): Picker (used for object ID) [S1, unofficial].
*   **Uniform Buffers:** `PerScene` (stores `viewProj`), `PerMesh` (stores model matrices), `Palette` (material/texture data) [S1, unofficial].

**Numbered Steps:**
1.  **State Change Detection:** Compare current G-Buffer/picker texture configurations with stored rasterizer state. If any differ, mark state as dirty [S1, unofficial].
2.  **Framebuffer Recreation:** If state is dirty, destroy the old FBO and create a new one with 3 or 4 color targets plus a depth-stencil target. Store the new state [S1, unofficial].
3.  **Binding and Configuration:** Bind the recreated FBO. Set viewport to full G-Buffer resolution. Configure rasterization state: enable rasterization, disable blending, enable depth-stencil testing [S1, unofficial].
4.  **Buffer Clearing:** Clear depth buffer to $1.0$ if not cleared. Clear color targets 0-2 (Position, Normal, Albedo) to $(0, 0, 0, 0)$ if not cleared. Clear color target 3 (Picker) to $(65535, 65535, 0, 0)$ if present and not cleared [S1, unofficial].
5.  **Camera Loop:** For each active camera:
    a. Compute View Matrix: $V = M_{camera}^{-1}$, where $M_{camera}$ is the camera's local-to-world matrix [S1, unofficial].
    b. Compute View-Projection Matrix: $VP = P \times V$, where $P$ is the projection matrix [S1, unofficial].
    c. Upload $VP$ to the `PerScene` uniform buffer [S1, unofficial].
    d. Set Viewport and Scissor Rectangles based on the camera's `viewportOffset` and `viewportSize`, scaled by the G-Buffer dimensions [S1, unofficial].
    e. Bind the appropriate shader pipeline (with or without picker), vertex array, and uniform buffers (`PerScene`, `PerMesh`, `Palette`) [S1, unofficial].
6.  **Mesh Loop:** For each mesh:
    a. Compute Final Model Matrix: $M_{final} = M_{mesh} \times T(\text{grid.offset}) \times T(\text{mesh.baseOffset})$, where $M_{mesh}$ is the mesh's local-to-world transform, $T$ is a translation matrix, `grid.offset` is the voxel grid's world-space offset, and `mesh.baseOffset` is the mesh's specific offset within the grid [S1, unofficial].
    b. Upload $M_{final}$ to `PerMesh` uniform buffer.
    c. Draw mesh.
7.  **Swap References:** After processing all cameras, swap the front and back framebuffer references and picker textures to prevent unnecessary recreation in the next frame [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def g_buffer_rasterization_pass(cameras, meshes, voxel_grid, previous_state):
    # Step 1: State Change Detection
    current_targets = query_gbuffer_attachment_config()
    needs_recreation = (current_targets != previous_state.config)
    if needs_recreation:
        previous_state.config = current_targets

    # Step 2: Framebuffer Recreation
    if needs_recreation:
        delete_framebuffer(previous_state.fbo)
        previous_state.fbo = create_framebuffer(
            color_targets=[POSITION, NORMAL, ALBEDO],
            depth_stencil=DEPTH_STENCIL,
            picker_target=PRESENCE_OF_PICKER
        )
        if PRESENCE_OF_PICKER:
            attach_color_target(previous_state.fbo, PICKER, index=3)

    # Step 3: Binding and Configuration
    bind_framebuffer(previous_state.fbo)
    set_viewport(0, 0, previous_state.fbo.width, previous_state.fbo.height)
    set_scissor(0, 0, previous_state.fbo.width, previous_state.fbo.height)
    enable_rasterization()
    disable_blending()
    enable_depth_stencil()

    # Step 4: Buffer Clearing
    if not previous_state.depth_cleared:
        clear_depth_buffer(1.0)
        previous_state.depth_cleared = True
    if not previous_state.color_cleared:
        clear_color_buffer(0, 0, 0, 0, targets=[0, 1, 2])
        if PRESENCE_OF_PICKER and not previous_state.picker_cleared:
            clear_color_buffer(65535, 65535, 0, 0, target=3)
            previous_state.picker_cleared = True
        previous_state.color_cleared = True

    # Step 5: Camera Loop
    for camera in cameras:
        view_matrix = inverse(camera.local_to_world_matrix)
        vp_matrix = camera.projection_matrix @ view_matrix
        upload_to_uniform_buffer("PerScene", {"viewProj": vp_matrix})

        vp_x = camera.viewport_offset.x * previous_state.fbo.width
        vp_y = camera.viewport_offset.y * previous_state.fbo.height
        vp_w = camera.viewport_size.x * previous_state.fbo.width
        vp_h = camera.viewport_size.y * previous_state.fbo.height
        set_viewport(vp_x, vp_y, vp_w, vp_h)
        set_scissor(vp_x, vp_y, vp_w, vp_h)

        bind_shader_pipeline(has_picker=PRESENCE_OF_PICKER)
        bind_vertex_array(camera.vao)
        bind_uniform_buffer("PerMesh", previous_state.per_mesh_buffer)
        bind_uniform_buffer("Palette", previous_state.palette_buffer)

        # Step 6: Mesh Loop
        for mesh in meshes:
            translation_grid = translate(voxel_grid.offset)
            translation_mesh = translate(mesh.base_offset)
            final_model = mesh.local_to_world_matrix @ translation_grid @ translation_mesh
            upload_to_uniform_buffer("PerMesh", {"model": final_model})
            draw_mesh(mesh)

    # Step 7: Swap References
    swap_framebuffer_references(previous_state)
    swap_picker_textures(previous_state)

# Standard graphics operations defined for self-containment
def query_gbuffer_attachment_config(): return [] # Standard graphics query
def delete_framebuffer(fbo): pass # Standard graphics op
def create_framebuffer(color_targets, depth_stencil, picker_target): return {} # Standard graphics op
def attach_color_target(fbo, target, index): pass # Standard graphics op
def bind_framebuffer(fbo): pass # Standard graphics op
def set_viewport(x, y, w, h): pass # Standard graphics op
def set_scissor(x, y, w, h): pass # Standard graphics op
def enable_rasterization(): pass # Standard graphics op
def disable_blending(): pass # Standard graphics op
def enable_depth_stencil(): pass # Standard graphics op
def clear_depth_buffer(val): pass # Standard graphics op
def clear_color_buffer(r, g, b, a, targets=None, target=None): pass # Standard graphics op
def upload_to_uniform_buffer(name, data): pass # Standard graphics op
def bind_shader_pipeline(has_picker): pass # Standard graphics op
def bind_vertex_array(vao): pass # Standard graphics op
def bind_uniform_buffer(name, buf): pass # Standard graphics op
def draw_mesh(mesh): pass # Standard graphics op
def swap_framebuffer_references(state): pass # Standard graphics op
def swap_picker_textures(state): pass # Standard graphics op
```

**Parameters:**
*   `viewportOffset`, `viewportSize`: Camera-specific scissoring parameters. Typical values depend on multi-monitor or split-screen setups; default to $(0,0)$ and $(1,1)$ for full screen [G].
*   `grid.offset`: Voxel grid world-space origin [S1, unofficial].
*   `mesh.baseOffset`: Mesh-specific offset within the voxel grid [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Position buffer precision must be sufficient to avoid z-fighting or voxelization artifacts [G]. Use 32-bit floats for position if the scene scale is large [G].
*   **Boundaries:** Ensure `viewportOffset` and `viewportSize` do not exceed G-Buffer dimensions [G].
*   **Degenerate Input:** Empty mesh lists or cameras with invalid matrices should be handled gracefully (e.g., skip draw calls) [G].

## Subtopics

### Position Map FBO Setup
Configures the specific texture formats and internal storage for the position, normal, and albedo targets. It sets apart the G-Buffer from standard lighting buffers by optimizing for spatial reconstruction rather than shading. Choose it when the voxelization algorithm requires precise per-pixel world-space coordinates. [Position Map FBO Setup](13161-position-map-fbo-setup.md)

### Voxelization Pass
The subsequent pass that consumes the G-Buffer to generate voxel data. It sets apart the pipeline by decoupling rasterization from volumetric conversion. Choose it when the rendering architecture requires a dedicated geometry capture stage. [Voxelization Pass](13160-voxelization-pass.md)

### Billboard Voxelization
A voxelization technique that may use the G-Buffer data for billboard-based voxel generation. It sets apart the method by projecting 2D screen-space data into 3D voxels without full ray-marching. Choose it for performance-critical scenarios where approximate voxel density suffices. [Billboard Voxelization](13159-billboard-voxelization.md)

## Operating characteristics
*   **Time Complexity:** $O(C \times M)$, where $C$ is the number of active cameras and $M$ is the number of meshes. Each mesh is drawn once per camera [G].
*   **Memory Complexity:** $O(W \times H \times D)$ for the G-Buffer textures, where $W, H$ are G-Buffer dimensions and $D$ is the number of channels (3 or 4) [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Performance scales linearly with the number of cameras and meshes. G-Buffer resolution affects memory bandwidth and clear time [G].
*   **Strengths:** Efficiently captures all necessary geometric data in a single pass per camera. Reuses framebuffer state to minimize allocation overhead [G].
*   **Limitations:** Requires careful management of framebuffer state changes. Picker target is optional and adds overhead if used [G].
*   **When to use:** When voxelizing scene geometry from multiple viewpoints or when the voxelization algorithm requires per-pixel position/normal/albedo data [G].
*   **When not:** If the voxelization algorithm can work directly with depth-only buffers or if the scene is static and can be pre-voxelized [G].

## Background
This method is part of the voxelization pipeline in the Cubos engine [S1, unofficial]. It was introduced as part of the engine's rendering subsystem to support efficient voxel-based rendering techniques [S1, unofficial]. The specific implementation details are derived from the Cubos engine source code [S1, unofficial].

## Sources
[S1] GameDevTecnico/cubos, https://github.com/GameDevTecnico/cubos, fetched 2026-10-27 (unofficial)
