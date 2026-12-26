# Point Light Voxel Injection

Also called: Point Light Capture, Point Light Injection

## Overview
Point Light Voxel Injection accumulates point light radiance into a 3D voxel grid by rendering scene geometry to a depth buffer, then dispatching a compute shader that reads voxel albedo/normal/radiance textures and the light's cube depth map to inject lighting data [S1, unofficial]. It differs from standard geometry voxelization by leveraging cube map depth maps for occlusion-aware radiance injection relative to each point light [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   Scene geometry (vertices, indices, normals, UVs) [S1, unofficial].
*   Voxel grid data: Albedo texture, Normal texture, and Radiance texture (read-write) [S1, unofficial].
*   Point light parameters: Position, color, and attenuation cutoff ($0.05f$) [S1, unofficial].
*   Voxel grid resolution ($m\_PointLightInjectionRes$) and compute shader group size ($m\_LightInjectionGroupSize$) [S1, unofficial].

**Outputs:**
*   Updated Voxel Radiance texture (3D texture, format `GL_R32UI`) [S1, unofficial].

### Data Structures and Layouts

**Uniform Buffer Layout (Point Light Capture):**
The uniform buffer stores transformation matrices and light parameters [S1, unofficial].
*   Offset 0: `glm::mat4` array of size 6 (Light view matrices for the 6 faces of the cube map) [S1, unofficial].
*   Offset $6 \times 16$ bytes: `glm::mat4` (Projection matrix) [S1, unofficial].
*   Offset $7 \times 16$ bytes: `glm::vec4` (Light position) [S1, unofficial].
*   Offset $7 \times 16 + 16$ bytes: `glm::vec2` (Capture range: near and far planes) [S1, unofficial].

**Texture Bindings:**
*   **Voxel Albedo:** Read-only image texture [S1, unofficial].
*   **Voxel Normal:** Read-only image texture [S1, unofficial].
*   **Voxel Radiance:** Read-write image texture with format `GL_R32UI`, bound at `BINDING_POINT_START_VOXEL_IMG + VoxelChannel::TexVoxelRadiance` [S1, unofficial].
*   **Cube Depth Map:** Bound to texture unit 0, storing depth values from the geometry rasterization pass relative to the point light [S1, unofficial].

### Parameters
*   **Attenuation Cutoff ($atten\_cutoff$):** Threshold used to compute the point light cutoff radius [S1, unofficial]. Value: `0.05f` [S1, unofficial].
*   **Capture Range:** Near and far planes for the light's cube map frustum [S1, unofficial]. Value: `(0.1f, range_far)`, where `range_far` is computed from the attenuation cutoff [S1, unofficial].

### Algorithm Steps

1.  **Iterate Active Lights:** Loop over all active point lights in the scene [S1, unofficial].
2.  **Setup Depth FBO:** For the current light, bind a depth FBO and its associated cube depth map [S1, unofficial].
3.  **Compute Cutoff:** Calculate the light's cutoff radius using the attenuation threshold ($0.05f$) [S1, unofficial].
4.  **Setup Frustum:** Set the capture range to $(0.1f, cutoff)$ [S1, unofficial].
5.  **Generate Matrices:** Generate 6 cube map view matrices and a projection matrix [S1, unofficial].
6.  **Upload Uniforms:** Upload the 6 view matrices, projection matrix, light position, and capture range to the uniform buffer [S1, unofficial].
7.  **Clear Depth:** Clear the depth buffer of the FBO [S1, unofficial].
8.  **Render Geometry:** Render scene geometry for the point light injection pass [S1, unofficial].
9.  **Bind Textures:** Bind voxel albedo and normal textures as read-only image textures [S1, unofficial]. Bind the voxel radiance texture as a read-write image texture with format `GL_R32UI` [S1, unofficial]. Bind the cube depth map to texture unit 0 [S1, unofficial].
10. **Set Compute Uniforms:** Set light position, color, and current light pass index uniforms [S1, unofficial].
11. **Dispatch Compute Shader:** Dispatch the compute shader with grid dimensions $\lceil m\_PointLightInjectionRes / m\_LightInjectionGroupSize \rceil$ [S1, unofficial].
12. **Barrier:** Issue a `GL_SHADER_IMAGE_ACCESS_BARRIER_BIT` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def point_light_voxel_injection(scene_geometry, voxel_albedo, voxel_normal, voxel_radiance,
                                point_lights, grid_resolution, group_size, atten_cutoff=0.05):
    for light in point_lights:
        # Compute cutoff radius from atten_cutoff (formula not provided in sources) [G]
        # Set capture range to (0.1, cutoff)
        capture_range = (0.1, 0.0)  # [G]

        # Generate 6 cube map view matrices and 1 projection matrix (implementation not provided in sources) [G]
        view_matrices = [None] * 6
        projection_matrix = None

        # Setup Depth FBO and Render Geometry
        depth_fbo = create_depth_fbo()  # [G]
        bind_fbo(depth_fbo)  # [G]
        clear_depth_buffer()  # [G]
        for mesh in scene_geometry:
            set_view_projection(view_matrices, projection_matrix, light.position)  # [G]
            render_mesh(mesh)  # [G]
        unbind_fbo()  # [G]

        # Bind Textures for Compute Shader
        bind_image_texture(voxel_albedo, access=READ_ONLY)  # [G]
        bind_image_texture(voxel_normal, access=READ_ONLY)  # [G]
        bind_image_texture(voxel_radiance,
                           binding=BINDING_POINT_START_VOXEL_IMG + TEX_VOXEL_RADIANCE,
                           access=READ_WRITE,
                           format=GL_R32UI)  # [S1, unofficial]
        bind_texture(depth_fbo.cube_map, texture_unit=0)  # [G]

        # Set Compute Shader Uniforms
        set_uniform("u_ViewMatrices", view_matrices)  # [G]
        set_uniform("u_ProjectionMatrix", projection_matrix)  # [G]
        set_uniform("u_LightPosition", light.position)  # [G]
        set_uniform("u_CaptureRange", capture_range)  # [G]
        set_uniform("u_LightColor", light.color)  # [G]
        set_uniform("u_LightPassIndex", current_light_index)  # [G]

        # Dispatch Compute Shader
        dispatch_count = math.ceil(grid_resolution / group_size)
        dispatch_compute_shader(dispatch_count, dispatch_count, dispatch_count)  # [G]

        # Memory Barrier
        gl_shader_image_access_barrier()  # [G]
```

### Edge Cases and Pitfalls
*   **Boundaries:** The capture range is fixed at `(0.1f, cutoff)` [S1, unofficial]. Geometry closer than 0.1f to the light may be clipped or cause depth precision issues [G].
*   **Degenerate Input:** If a point light has zero intensity or invalid position, the cutoff radius calculation may fail or produce undefined behavior [G].

## Operating characteristics

### Time and Memory Complexity
Not given in the sources.

### Measured Performance
Not given in the sources.

### Scaling
Not given in the sources.

### Strengths and Limitations
*   **Strengths:** Efficiently captures indirect diffuse lighting from point lights using GPU parallelism [S1, unofficial].
*   **Limitations:** Approximates only indirect diffuse lighting, not specular [GPU Voxelization with Lighting Accumulation](2925-gpu-voxelization-with-lighting-accumulation.md). Limited by the precision of `GL_R32UI` [S1, unofficial].

### When to Use
*   Use when real-time indirect diffuse lighting from point lights is required and cone tracing is the chosen rendering technique [G].
*   Not suitable for specular lighting or global illumination involving complex bounces beyond the first indirect diffuse pass [GPU Voxelization with Lighting Accumulation](2925-gpu-voxelization-with-lighting-accumulation.md).

## Background

### Origin
The method is implemented in the "HarshLight" project by MangoSister [S1, unofficial].

### History and Development
The technique is described in the source code of the HarshLight repository as an implementation detail of a custom renderer rather than a widely published academic algorithm [S1, unofficial].

### Where It Is Used
Used in the HarshLight renderer for voxelizing scene lighting for cone tracing [S1, unofficial].

## Sources

[S1] MangoSister/HarshLight, https://github.com/MangoSister/HarshLight, fetched 2026-10-26 (unofficial)
