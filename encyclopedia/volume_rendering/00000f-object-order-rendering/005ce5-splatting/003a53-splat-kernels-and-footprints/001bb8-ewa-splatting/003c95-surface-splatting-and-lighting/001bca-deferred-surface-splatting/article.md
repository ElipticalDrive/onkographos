# Deferred Surface Splatting

Also called: EWA surface splatting with deferred shading, Finalization Shader, Point Cloud Splatting, Point cloud splatting to G-buffer, Surface Splatting Finalization Pass

## Overview
Deferred Surface Splatting is a rendering technique that converts unstructured point clouds into continuous, shaded surfaces by projecting points as splats into a deferred rendering pipeline [S2, unofficial]. It solves the problem of sparse dot cloud aliasing and transparency artifacts by assigning each point sample an extent drawn as a small oriented primitive (a splat) carrying a radially decreasing reconstruction kernel [S2, unofficial]. Unlike standard surface splatting which may compute lighting per-splat, this method accumulates surface attributes (depth, normals, color/weight) into a G-buffer and applies lighting in a final pass over a screen quad, decoupling geometric projection from illumination [S2, unofficial][G].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of surfels $\{p_i\}$, where each surfel $i$ has position $\mathbf{p}_i$, normal $\mathbf{n}_i$, and color $\mathbf{c}_i$ [S2, unofficial].
*   **Output:** A final color image with smooth shading, stored in the default framebuffer [S2, unofficial].

**Data Structures:**
The method uses a multi-pass pipeline writing to a G-Buffer (off-screen framebuffer) before the final resolve [S2, unofficial].
1.  **Depth Attachment:** `GL_DEPTH_COMPONENT32F` texture [S2, unofficial]. Stores the front-surface depth of the visible splats [S2, unofficial].
2.  **Normal Attachment:** `GL_COLOR_ATTACHMENT0` using `GL_RGBA32F` texture [S2, unofficial]. Stores view-space normals in RGB; the Alpha channel is allocated but unused [S2, unofficial].
3.  **Color/Weight Attachment:** `GL_COLOR_ATTACHMENT1` using `GL_RGBA32F` texture [S2, unofficial]. Stores the weighted color $(R, G, B)$ and the accumulated weight $W$ in the Alpha channel [S2, unofficial].

**Uniform Blocks (std140, column_major):**
*   `Camera`: `mat4 modelview_matrix`, `mat4 modelview_matrix_it`, `mat4 projection_matrix` [S1, unofficial].
*   `Raycast`: `mat4 projection_matrix_inv`, `vec4 viewport` [S1, unofficial].
*   `Parameter`: `vec3 material_color`, `float material_shininess`, `float radius_scale`, `float ewa_radius`, `float epsilon` [S1, unofficial].

**Parameters:**
*   $\varepsilon$ (epsilon): A float parameter calculated as `_renderingParams->_epsilonMultiplier * _renderingParams->_pointSize` [S2, unofficial].
*   `particle_radius`: The splat size $r$, passed to vertex and fragment shaders [S2, unofficial].
*   `SMOOTH`: Boolean define (1 if smooth shading, 0 if flat) [S1, unofficial].

**Steps:**

1.  **Initialization:**
    *   Load shaders: `finalization_vs_glsl`, `finalization_fs_glsl`, `lighting_glsl` [S1, unofficial].
    *   Compile shaders with defines `SMOOTH` and `COLOR_MATERIAL` [S1, unofficial].
    *   Link program and bind uniform blocks: 'Raycast' to binding point 1, 'Frustum' to binding point 2, 'Parameter' to binding point 3 [S1, unofficial].
    *   Initialize OpenGL state: Enable depth test (`GL_LESS`), enable vertex program point size, set point sprite coordinate origin to `GL_LOWER_LEFT` [S2, unofficial].

2.  **Depth Pass (Visibility):**
    *   Bind G-Buffer. Set color mask to false for RGB (only write depth) [S2, unofficial].
    *   Draw scene using `_shader_depth` (vertex: `splat.vert`, fragment: `splat_depth.frag`) [S2, unofficial].
    *   Uniforms: `view_proj_matrix`, `fov_y`, `viewport_size`, `epsilon`, `particle_radius`, `z_near`, `z_far` [S2, unofficial].
    *   *Fragment Shader Logic:* Each splat is rendered as a sphere impostor [S2, unofficial]. Fragments outside the unit disk are discarded [S2, unofficial]. The analytic front-surface depth is calculated:
        $$z = z_{center} - \sqrt{r^2 - x^2 - y^2}$$
        This depth is pushed back by $\varepsilon$ before writing to the depth buffer, creating a thin depth slab around the visible surface [S2, unofficial].

3.  **Attribute Blend Pass (Accumulation):**
    *   Bind G-Buffer. Bind `_gDepthTex` to `GL_TEXTURE0` [S2, unofficial].
    *   Set color mask to true for all channels [S2, unofficial]. Disable depth mask. Disable depth test. Enable blending with `GL_ONE, GL_ONE` (pure additive) [S2, unofficial].
    *   Draw scene using `_shader_attr` (vertex: `splat.vert`, fragment: `splat_attributes.frag`) [S2, unofficial].
    *   *Fragment Shader Logic:* Each fragment compares its own sphere depth against the depth texture from Pass 1 [S2, unofficial]. It discards fragments falling behind the $\varepsilon$ slab [S2, unofficial]. Surviving fragments accumulate with weight $w = w_{radial} \cdot w_{depth}$:
        $$w_{radial} = 1 - \frac{d}{r}$$
        $$w_{depth} = \frac{z_{surface} - z_{frag}}{\varepsilon}$$
        where $d$ is the distance from the splat center in screen space, $r$ is the particle radius, $z_{surface}$ is the depth from the depth pass, and $z_{frag}$ is the current fragment's depth [S2, unofficial].
    *   The accumulated color and weight are written to `GL_COLOR_ATTACHMENT1` [S2, unofficial]. The normal is reconstructed and written to `GL_COLOR_ATTACHMENT0` [S2, unofficial].

4.  **Rendering Pass (Finalization/Lighting):**
    *   Bind default framebuffer (0). Clear color buffer [S2, unofficial].
    *   Draw a full-screen quad using `_quadVAO` with the finalization shader [S2, unofficial].
    *   The shader reads from `_gDepthTex`, `_gNormalTex`, and `_gColorTex` [S2, unofficial].
    *   *Fragment Shader Logic (Pseudocode):*

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Inputs: In.texture_uv (screen UV), gl_FragCoord (fragment position), viewport (vec4), projection_matrix_inv (mat4)
# Textures: color_texture (RGBA32F), normal_texture (RGBA32F), depth_texture (DEPTH_COMPONENT32F)
# Uniforms: material_shininess, light_dir_view_spc, light_color, ambient_strength, specular_strength
# Defines: SMOOTH, MULTISAMPLING

res = vec4(0.0)

if MULTISAMPLING:
    itexture_uv = textureSize(color_texture) * In.texture_uv
    for i in range(4):
        pixel = texelFetch(color_texture, itexture_uv, i)
        if SMOOTH:
            normal = normalize(texelFetch(normal_texture, itexture_uv, i).rgb)
            depth = texelFetch(depth_texture, itexture_uv, i).r
        else:
            normal = vec3(0.0)
            depth = 0.0
        if pixel.a > 0.0:
            p_ndc = vec4(
                (gl_FragCoord.x / viewport.x) * 2.0 - 1.0,
                (gl_FragCoord.y / viewport.y) * 2.0 - 1.0,
                (depth - gl_DepthRange.near) / (gl_DepthRange.far - gl_DepthRange.near) * 2.0 - 1.0,
                1.0
            )
            v_eye = projection_matrix_inv @ p_ndc
            v_eye.xyz /= v_eye.w
            if SMOOTH:
                L = normalize(light_dir_view_spc)
                N = normal
                V = normalize(-v_eye.xyz)
                H = normalize(L + V)
                diffuse = max(dot(N, L), 0.0)
                specular = pow(max(dot(N, H), 0.0), material_shininess)
                color = pixel.rgb / pixel.a
                res += vec4(ambient_strength * color + diffuse * light_color * color + specular * light_color, 1.0)
            else:
                res += vec4(pixel.rgb / pixel.a, 1.0)
        else:
            res += vec4(1.0, 1.0, 1.0, 1.0)
else:
    pixel = texture(color_texture, In.texture_uv)
    if SMOOTH:
        normal = normalize(texture(normal_texture, In.texture_uv).rgb)
        depth = texture(depth_texture, In.texture_uv).r
    else:
        normal = vec3(0.0)
        depth = 0.0
    if pixel.a > 0.0:
        p_ndc = vec4(
            (gl_FragCoord.x / viewport.x) * 2.0 - 1.0,
            (gl_FragCoord.y / viewport.y) * 2.0 - 1.0,
            (depth - gl_DepthRange.near) / (gl_DepthRange.far - gl_DepthRange.near) * 2.0 - 1.0,
            1.0
        )
        v_eye = projection_matrix_inv @ p_ndc
        v_eye.xyz /= v_eye.w
        if SMOOTH:
            L = normalize(light_dir_view_spc)
            N = normal
            V = normalize(-v_eye.xyz)
            H = normalize(L + V)
            diffuse = max(dot(N, L), 0.0)
            specular = pow(max(dot(N, H), 0.0), material_shininess)
            color = pixel.rgb / pixel.a
            res += vec4(ambient_strength * color + diffuse * light_color * color + specular * light_color, 1.0)
        else:
            res += vec4(pixel.rgb / pixel.a, 1.0)
    else:
        res += vec4(1.0, 1.0, 1.0, 1.0)

if MULTISAMPLING:
    frag_color = sqrt(res / 4.0)
else:
    frag_color = sqrt(res)
```
    *   Note: The square root operation `sqrt(res)` is applied in the final output step [S1, unofficial]. If `SMOOTH` is false, lighting is skipped, and the normalized color is added directly [S1, unofficial]. If `SMOOTH` is true, lighting is computed using `light_dir_view_spc`, `light_color`, `ambient_strength`, and `specular_strength` [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Normal Buffer Format:** The implementation uses `GL_RGBA32F` for the normal buffer instead of `GL_RGB32F` because "RGB doesn't work on my laptop" on certain hardware [S2, unofficial]. The Alpha channel is allocated but not used for data [S2, unofficial].
*   **Raw Points Mode:** If `_renderingParams->_rawPoints` is true, the splatting pipeline is skipped [S2, unofficial]. The scene is drawn directly to the screen using `_shader_points` with additive blending disabled and depth test enabled, using the same vertex shader to maintain consistent screen-space point sizing [S2, unofficial]. This avoids the overhead of splatting but results in hard disks without area or connectivity, causing aliasing and seeing-through artifacts compared to the blended splatting result [S2, unofficial].
*   **Depth Slab Tuning:** The $\varepsilon$ slab depth bias can cause z-fighting or gaps if not tuned correctly [G].

## Subtopics

### [Deferred Lighting Resolve](1401-deferred-lighting-resolve.md)
Deferred Lighting Resolve applies a lighting model to surface data accumulated during a deferred surface splatting pipeline. It reconstructs the final pixel color by combining weighted color and surface normals from G-buffers with ambient, diffuse, and specular terms. It decouples geometric projection from lighting, allowing screen-space shading without re-projecting geometry [G].

### [Point-Based Rendering](2827-point-based-rendering.md)
Point-Based Rendering (PBR) approximates continuous surfaces using a dense set of non-polygonal proxy geometry, typically points or disks known as surfels, which are rasterized directly. It solves the problem of rendering high-density point clouds obtained from range scanners or implicit surfaces without the computational overhead of mesh generation or the topological complexity of isosurface extraction. Unlike its siblings, it bypasses explicit connectivity, relying on spatial locality and splatting to reconstruct the visual appearance, making it particularly suitable for data where meshing is difficult or undesirable.

### [Hardware EWA Splatting Pipeline](13219-hardware-ewa-splatting-pipeline.md)
The Hardware EWA Splatting Pipeline is a specialized GPU architecture designed to render Elliptical Weighted Average (EWA) splats in a single pass, addressing the inefficiencies of multi-pass software implementations on standard graphics hardware. It solves the problem of accurate attribute accumulation and normalization for point-based surfaces by introducing a frame buffer-sized surface reconstruction buffer and a ternary depth test, allowing splats to be processed with maximum reuse of existing GPU units. Unlike standard triangle rasterization, which processes discrete primitives, this pipeline defers shading until after splat contributions are accumulated, enabling any fragment shading program to be used on the reconstructed surface.

### Weighted Splatting with Depth Proximity
A rendering technique where point clouds are rendered as spheres (splats) in a multi-pass pipeline [S2, unofficial]. It accumulates weighted attributes (color, normal) into a G-buffer to handle heavy overlap and reconstruct surface properties, deferring lighting to a final resolve pass [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The method requires multiple passes: one for depth visibility, one for attribute accumulation, and one for final lighting [S2, unofficial]. The complexity is proportional to the number of splats $N$ for the rasterization passes and the screen resolution $W \times H$ for the final pass [S2, unofficial].
*   **Memory Complexity:** Requires storage for the G-Buffer (Depth, Normal, Color/Weight textures) [S2, unofficial]. The size is $W \times H \times (4 + 4 + 4)$ bytes (assuming 32-bit floats for all attachments) [S2, unofficial].
*   **Strengths:** Handles high-density point clouds without meshing [S2, unofficial]. Avoids lighting artifacts caused by overlapping splats by normalizing attributes in screen space [S1, unofficial]. Smooth shading is achieved without surface connectivity [S2, unofficial].
*   **Limitations:** Multi-pass nature increases overhead compared to single-pass rasterization [S2, unofficial]. The $\varepsilon$ slab depth bias can cause z-fighting or gaps if not tuned correctly [G]. The "RGB doesn't work" pitfall on some hardware requires using RGBA for normals, doubling memory usage for that attachment [S2, unofficial].
*   **When to use:** Rendering large, unstructured point clouds (e.g., from LiDAR or 3D scans) where mesh generation is impractical or undesirable [S2, unofficial].
*   **When not to use:** When single-pass performance is critical and the point cloud is sparse enough to be rendered as raw points without significant aliasing [S2, unofficial].

## Background
The technique is based on the EWA (Elliptical Weighted Average) splatting formulation introduced by Zwicker, Pfister, van Baar, and Gross in *Surface Splatting* (SIGGRAPH 2001) [S2, unofficial]. The multi-pass GPU pipeline for high-quality surface splatting was further developed by Botsch, Hornung, Zwicker, and Kobbelt in *High-Quality Surface Splatting on Today's GPUs* (PBG 2005) [S2, unofficial]. The specific implementation details cited here are from unofficial repositories: `sebastianlipponer/surface_splatting` [S1, unofficial] and `arminkz/PointCloudRendering` [S2, unofficial].

## Sources
[S1] sebastianlipponer/surface_splatting, https://github.com/sebastianlipponer/surface_splatting, fetched 2026-10-28 (unofficial)
[S2] arminkz/PointCloudRendering, https://github.com/arminkz/PointCloudRendering, fetched 2026-10-28 (unofficial)
