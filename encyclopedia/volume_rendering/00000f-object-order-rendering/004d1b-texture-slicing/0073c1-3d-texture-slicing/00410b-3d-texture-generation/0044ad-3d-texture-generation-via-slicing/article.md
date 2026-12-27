# 3D Texture Generation via Slicing

Also called: Clip-plane voxelizer, Framebuffer-based voxelization, GPU Voxelization via Clip Planes and Framebuffers, Slice-based Volume Generation

## Overview
This method generates a 3D voxel volume from a polygonal mesh by rendering front and back faces with distinct colors through a moving clip plane, then copying the rasterized result directly into a 3D texture [S1, unofficial]. It approximates volumetric data by slicing the scene into 2D layers, described as one of the simplest methods for volume visualization [S2, unofficial]. It differs from sibling methods by using hardware clip planes and framebuffers to perform voxelization on the GPU, allowing direct render-to-3D-texture and automatic mipmap generation, whereas alternatives might rely on stencil buffers or CPU-side processing [S1, unofficial].

## How it works
**Inputs:** A polygonal mesh, an Axis-Aligned Bounding Box (AABB) defining the volume extent, and a target volume resolution $(W, H, D)$ where $W=H$ (square 2D slices) [S1, unofficial].
**Outputs:** A 3D texture object (e.g., `GL_TEXTURE_3D`) containing the voxelized data [S1, unofficial].

**Data Structures:**
*   **3D Texture:** Dimensions $(W, H, D)$ [G]. Format is typically `GL_RED` (1 component) to minimize memory usage (e.g., 256 MB for $1024 \times 1024 \times 256$) [S1, unofficial].
*   **Clip Plane:** Defined by normal $\mathbf{N}$ and point $\mathbf{P}$, converted to plane equation coefficients $[A, B, C, D]$ where $A=N_x, B=N_y, C=N_z, D=-\mathbf{N} \cdot \mathbf{P}$ [S1, unofficial].
*   **Render Target:** A 2D framebuffer attached to a 2D texture of size $W \times H$ [S1, unofficial].

**Parameters:**
*   `volume_size`: The resolution of the 2D slices ($W=H$) [S1, unofficial].
*   `slice_size`: The depth step per slice, calculated as $\frac{\text{AABB.max.z} - \text{AABB.min.z}}{D}$ [S1, unofficial].
*   `FORE_COLOR`: White $(1.0, 1.0, 1.0, 1.0)$, representing occupied voxels [S1, unofficial].
*   `BACK_COLOR`: Black $(0.0, 0.0, 0.0, 0.0)$, representing empty voxels [S1, unofficial].

**Steps:**
1.  **Setup Projection:** Set the viewport to $(0, 0, W, H)$ and configure an orthographic projection matrix matching the AABB extents ($min.x, max.x, min.y, max.y, min.z, max.z$) [S1, unofficial].
2.  **Loop Slices:** For each slice index $z$ from $0$ to $D-1$:
    a.  **Define Clip Plane:** Calculate the plane position $P_z$ at $z = \text{AABB.min.z} + \text{slice\_size} \times z$. The normal $\mathbf{N}$ is $-Z$ axis $(0, 0, -1)$ [S1, unofficial].
    b.  **Clear Buffers:** Clear the color and depth buffers using `BACK_COLOR` [S1, unofficial].
    c.  **Enable Clipping:** Enable the clip plane state [S1, unofficial].
    d.  **Render Front Faces:** Set color to `FORE_COLOR`, cull back faces, and draw the mesh [S1, unofficial].
    e.  **Render Back Faces:** Set color to `BACK_COLOR`, cull front faces, and draw the mesh [S1, unofficial].
    f.  **Copy to 3D Texture:** Bind the 3D texture and copy the rendered 2D slice from the framebuffer into the 3D texture at offset $(0, 0, z)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_3d_texture_via_slicing(mesh, aabb, volume_size, depth_slices):
    """
    Generates a 3D texture from a mesh using GPU slicing.
    
    Args:
        mesh: The polygonal model to voxelize.
        aabb: Axis-Aligned Bounding Box with min (Vec3) and max (Vec3).
        volume_size: Width and height of the 2D slices (W=H).
        depth_slices: Number of slices (D).
        
    Returns:
        texture_id: ID of the generated 3D texture.
    """
    # Standard operations defined explicitly to avoid library internals
    def set_viewport(x, y, width, height):
        """Standard operation: glViewport(x, y, width, height)"""
        pass

    def set_orthographic_projection(min_x, max_x, min_y, max_y, min_z, max_z):
        """Standard operation: glOrtho(min_x, max_x, min_y, max_z, min_z, max_z)"""
        pass

    def clear_color_and_depth(color_rgba):
        """Standard operation: glClearColor(r,g,b,a); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)"""
        pass

    def enable_clip_plane():
        """Standard operation: glEnable(GL_CLIP_PLANE0)"""
        pass

    def set_clip_plane_coefficients(coeffs):
        """Standard operation: glClipPlane(GL_CLIP_PLANE0, coeffs)"""
        pass

    def set_draw_color(color_rgba):
        """Standard operation: glColor4fv(color_rgba)"""
        pass

    def set_cull_face(mode):
        """Standard operation: glCullFace(mode)"""
        pass

    def draw_mesh():
        """Standard operation: model.Draw()"""
        pass

    def copy_2d_slice_to_3d_texture(texture_id, z_offset, width, height):
        """Standard operation: glCopyTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, z_offset, 0, 0, width, height)"""
        pass

    # 1. Setup 3D Texture
    texture_id = create_3d_texture(width=volume_size, height=volume_size, depth=depth_slices, format="GL_RED")
    
    # 2. Setup Orthographic Projection
    min_x, max_x = aabb.min.x, aabb.max.x
    min_y, max_y = aabb.min.y, aabb.max.y
    min_z, max_z = aabb.min.z, aabb.max.z
    
    # Slice size in world units
    slice_size = (max_z - min_z) / depth_slices
    
    # 3. Loop through each slice
    for z in range(depth_slices):
        # a. Define Clip Plane
        # Normal N = (0, 0, -1) pointing in -Z direction
        # Point P is at current slice depth
        p_z = min_z + slice_size * z
        plane_coeffs = [0.0, 0.0, -1.0, p_z]
        
        # b. Clear Buffers
        clear_color_and_depth([0.0, 0.0, 0.0, 1.0])
        
        # c. Enable Clip Plane
        enable_clip_plane()
        set_clip_plane_coefficients(plane_coeffs)
        
        # d. Render Front Faces (Inside)
        set_draw_color([1.0, 1.0, 1.0, 1.0])
        set_cull_face("BACK")
        draw_mesh()
        
        # e. Render Back Faces (Outside/Empty)
        set_draw_color([0.0, 0.0, 0.0, 1.0])
        set_cull_face("FRONT")
        draw_mesh()
        
        # f. Copy Slice to 3D Texture
        copy_2d_slice_to_3d_texture(texture_id, z, volume_size, volume_size)
        
    return texture_id
```

**Edge Cases and Pitfalls:**
*   **Concave Meshes:** The front/back face culling approach draws the closest front and back-facing polygons, which does not correctly handle concave geometries [S1, unofficial].
*   **Performance Overhead:** Using `glGetTexImage()` hundreds of times is slow; `glCopyTexSubImage3D` from an FBO is preferred [S1, unofficial]. Asynchronous Pixel Buffer Objects (PBOs) are recommended to mitigate overhead [S1, unofficial].
*   **Memory Constraints:** Storing full RGB normals requires significant VRAM (e.g., 768 MB for $1024 \times 1024 \times 256$); using single-component formats like `GL_RED` reduces this to 256 MB [S1, unofficial].
*   **Artifacts:** The method may capture air and noise, resulting in 'smoke' artifacts around the object [S4, unofficial].

## Subtopics

### 3D Texture Generation via Vertex Shader Iteration
This variant renders to a specific slice of a 3D texture in a single draw call by iterating over texels of a source depth buffer in the vertex shader and projecting them into the 3D volume [S5, unofficial]. It avoids the performance penalty of multiple draw calls (one per slice) and redundant sampling of the depth texture for every slice [S5, unofficial]. It differs from the standard slicing method by using `gl_Layer` in the vertex shader to target slices directly, rather than rendering 2D slices sequentially [S5, unofficial].
*   **When to choose:** When the input data is already in a depth buffer format and you want to avoid the overhead of $D$ draw calls [S5, unofficial].
*   **Pitfall:** The `gl_Layer` variable in the vertex shader is not part of the core OpenGL specification prior to version 4.2; it requires the `GL_AMD_vertex_shader_layer` extension or a geometry shader pass-through [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method requires $2 \times D$ draw calls per slice (front and back faces) and copying each slice to the 3D texture. Using `glGetTexImage()` repeatedly introduces significant overhead; asynchronous Pixel Buffer Objects (PBOs) are recommended to mitigate this [S1, unofficial].
*   **Strengths:** Simple implementation, automatic flood-filling of volumes, direct render-to-3D-texture, supports automatic mipmap generation [S1, unofficial].
*   **Limitations:** High VRAM usage for large volumes, potential for 'smoke' artifacts [S1, unofficial][S4, unofficial].
*   **When to use:** When memory is constrained and single-channel data is sufficient, or when per-voxel normals can be calculated on the host side [S1, unofficial].
*   **When not to use:** When per-voxel normals are required and must be stored directly in the 3D texture without host-side calculation, or when concave meshes require accurate inside/outside distinction without stencil buffers [S1, unofficial].

## Background
The method originated in early GPU-based voxelization techniques around 2008, as discussed in community forums regarding real-time voxel raytracing [S1, unofficial]. It was proposed as a simpler alternative to stencil-buffer-based voxelizers, leveraging framebuffer objects (FBOs) and clip planes to directly render to 3D textures [S1, unofficial]. It is used in volume visualization engines to display volumetric data stored in RAW files by treating the scanned object as a 3D voxel grid rather than a conventional 3D mesh made from polygons [S4, unofficial].

## Sources
[S1] Forum archive / Ken Silverman / Real-time voxel raytracing, in development.., https://www.jonof.id.au/forum/topic-1433.html, fetched 2026-10-26 (unofficial)
[S2] Volumetric Render Engine - GitHub, https://github.com/mikejernil/volumetric-render-engine, fetched 2026-10-27 (unofficial)
[S3] al-ro/volumetrics, https://github.com/al-ro/volumetrics, fetched 2026-10-27 (unofficial)
[S4] What in the Graphics is Volumetric Rendering?!, https://www.3denginerd.com/blog/what-in-the-graphics-is-volumetric-rendering, fetched 2026-10-27 (unofficial)
[S5] Efficiently rendering to 3D texture, https://gamedev.stackexchange.com/questions/63956/efficiently-rendering-to-3d-texture, fetched 2026-10-26 (unofficial)
