# Fragment Shader Volume Ray Casting

Also called: Direct Ray Casting (Volume with Light), GLSL Ray Casting, GPU Ray Casting via Rasterization, OpenGL Fragment Shader Volume Rendering, Ray Casting with Gradient-Based Lighting, Shader Type 2: RAY CASTING Method, Volume Rendering with Lighting, fragShaderLighting

## Overview
Fragment Shader Volume Ray Casting is a volume rendering technique implemented via a fragment shader that samples a 3D texture along rays cast from the camera through a unit cube geometry to produce a final color [S4, unofficial]. It solves the problem of mapping scalar volume data to screen pixels by performing ray marching within the fragment shader [S4, unofficial]. Unlike implicit approaches based on 3D textures, this explicit approach rasterizes a bounding box to establish ray origins and directions, leveraging the intrinsic parallelism of the fragment unit by associating one ray with each screen pixel [S2, unofficial][S3]. It builds on [Intersection using Rasterization](8072-intersection-using-rasterization.md) [S3].

## How it works
The method employs a two-pass rendering pipeline to decouple ray-box intersection from the volume integration loop, allowing the fragment shader to focus on sampling and compositing [S3].

### Inputs and Outputs
**Inputs:**
*   **Volume Data:** A 3D texture (`sampler3D`) containing the scalar field, typically stored as unsigned byte (GLubyte) with no header [S4, unofficial].
*   **Transfer Function:** A 1D texture (`sampler1D`) mapping scalar values to RGBA color and opacity [S3].
*   **Lighting Data:** Optional pre-computed gradient textures (`sampler3D`) or light position uniforms for shading [S2, unofficial].
*   **Geometry:** A unit cube defined by 8 vertices at coordinates $(\pm 0.5, \pm 0.5, \pm 0.5)$ and 36 indices forming 12 triangles (GL_TRIANGLES) [S4, unofficial].
*   **Camera/Projection:** Model-View-Projection (MVP) matrix and camera position in world space [S4, unofficial].
*   **Parameters:** Step size scale factor (`dt_scale`), opacity threshold for early termination, and lighting coefficients (ambient, diffuse, specular, shininess) [S2, unofficial].

**Outputs:**
*   **Final Color:** A 4-component vector (`vec4`) stored in the framebuffer output variable (e.g., `vFragColor`) [S3].

### Data Structures
*   **Uniforms:**
    *   `u_MVPMatrix`: `mat4` for projection [S4, unofficial].
    *   `u_Volume3DSampler`: `sampler3D` bound to unit 0 [S4, unofficial].
    *   `u_cameraPosition`: `vec3` representing camera position [S4, unofficial].
    *   `u_stepSize`: `vec3` representing step size $(1/XDIM, 1/YDIM, 1/ZDIM)$ [S4, unofficial].
    *   `lastHit`: `sampler2D` (binding 1) storing the exit point of the ray from the first pass [S3].
    *   `transferFunction`: `sampler1D` (binding 2) [S3].
    *   `volume`: `sampler3D` (binding 3) [S3].
    *   `gradients`: `sampler3D` for lighting [S2, unofficial].
    *   `colormap`: `sampler2D` for intensity-to-color mapping [S2, unofficial].
    *   `volume_dims`: `ivec3` dimensions of the volume [S2, unofficial].
    *   `dt_scale`: `float` scaling the step size `dt` to adjust sampling density [S2, unofficial].
    *   `light_pos`: `vec3` light position [S2, unofficial].
*   **Geometry Buffers:**
    *   VAO (`VAO_cube_RayCastingCube`) containing two VBOs: one for vertex positions (GL_ARRAY_BUFFER) and one for indices (GL_ELEMENT_ARRAY_BUFFER) [S4, unofficial].

### Steps

1.  **Shader Initialization:** Create and compile vertex shader (e.g., `RayCasting.vs.glsl`) and fragment shader (e.g., `RayCasting.fs.glsl`) [S4, unofficial]. Link into `shaderProgramObject_RayCasting` [S4, unofficial]. Bind attribute `aPosition` to `ATTRIBUTE_POSITION` [S4, unofficial]. Retrieve uniform locations for `u_MVPMatrix`, `u_Volume3DSampler`, `u_cameraPosition`, and `u_stepSize` [S4, unofficial].
2.  **First Pass (Exit Point Calculation):**
    *   Set primitive topology to TRIANGLELIST [S1, unofficial].
    *   Set depth stencil to NONE, blend state to PREMULTIPLIED [S1, unofficial].
    *   Bind CBVs for per-object, per-frame, and sample resolution (CB_SAMPLE_RES) to PS slot 0 [S1, unofficial].
    *   Bind SRVs for colors at PS slot 0 and light map at PS slot 1 [S1, unofficial].
    *   Bind LINEAR_CLAMP sampler to PS slot 0 [S1, unofficial].
    *   Draw the unit cube using 36 unsigned short indices (1 instance, 3 vertices per triangle) [S1, unofficial][S4, unofficial].
    *   *Fragment Shader Logic (Pass 1):*
        *   Calculate ray direction: `ray_dir = normalize(vray_dir)` [S2, unofficial].
        *   Compute ray-box intersection to find entry (`t_hit.x`) and exit (`t_hit.y`) distances: `t_hit = intersect_box(transformed_eye, ray_dir)` [S2, unofficial].
        *   Discard ray if it misses the box: `if t_hit.x > t_hit.y: discard` [S2, unofficial].
        *   Store the exit point (`t_hit.y`) in the `lastHit` texture using `texelFetch` [S3].
3.  **Second Pass (Volume Integration):**
    *   Enable blending [S4, unofficial].
    *   Set the shader program [S4, unofficial].
    *   Pass the ModelViewProjection matrix (`perspectiveProjMatrix_glm * ModelViewMatrix`) [S4, unofficial].
    *   Pass the camera position [S4, unofficial].
    *   Pass the step size [S4, unofficial].
    *   Bind the 3D volume texture to unit 0 [S4, unofficial].
    *   Draw the unit cube again [S4, unofficial].
    *   *Fragment Shader Logic (Pass 2):*
        *   **Fetch Exit Point:** Fetch the exit point from the `lastHit` texture using `texelFetch` [S3].
        *   **Calculate Ray Properties:**
            *   Clamp entry distance to start at volume surface: `t_hit.x = max(t_hit.x, 0.0)` [S2, unofficial].
            *   Calculate ray direction and length $D$ from the entry (`first`) and exit (`last`) points:
                ```python
                direction = last.xyz - first.xyz
                D = length(direction)
                direction = normalize(direction)
                ```
            *   Calculate step size `dt` based on volume dimensions, ray direction, and scale factor:
                ```python
                dt_vec = 1.0 / (vec3(volume_dims) * abs(ray_dir))
                dt = dt_scale * min(dt_vec.x, min(dt_vec.y, dt_vec.z))
                ```
                [S2, unofficial]
        *   **Initialize Accumulators:**
            *   Initialize sample position with jittered start to reduce banding:
                ```python
                offset = hash_function(int(gl_FragCoord.x + 640.0 * gl_FragCoord.y)) [G]
                p = transformed_eye + (t_hit.x + offset * dt) * ray_dir
                ```
                [S2, unofficial]
            *   Initialize color accumulator: `color = vec4(0.0, 0.0, 0.0, 1.0)` [S3].
        *   **Ray Marching Loop:** Traverse the volume from $t=0$ to $t \le D$ with step $h$ (or $dt$) [S3].
            ```python
            tr = first
            ray_step = direction * h
            for t in range(0, int(D / h) + 1):
                val = texture(volume, tr).x
                samp = texture(transfer_function, val).rgba
                samp.a = 1.0 - exp(-0.5 * samp.a)
                samp.rgb *= samp.a
                color.rgb += samp.rgb * (1.0 - color.a)
                color.a += samp.a * (1.0 - color.a)
                if 1.0 - color.a > opacity_threshold: break [S3]
                tr += ray_step
            color.a = 1.0 - color.a
            vFragColor = color
            ```
            [S3]
            
            *Alternative Implementation with Lighting (from [S2, unofficial]):*
            If lighting is enabled, the loop incorporates gradient sampling and lighting calculations:
            ```python
            for t from t_hit.x to t_hit.y step dt:
                val = texture(volume, p).r
                val_color = texture(colormap, vec2(val, 0.5)).rgba
                grad_sample = texture(gradients, p)
                grad_sample.rgb = normalize(grad_sample.rgb * 2.0 - 1.0) [S2, unofficial]
                light_norm_dot = dot(grad_sample.rgb, light_position)
                ambient = val_color.rgb * ambient_coeff
                diffuse = max(light_norm_dot, 0.0) * val_color.rgb * diffuse_coeff
                specular = specular_coeff * pow(max(dot(reflect(light_position, grad_sample.rgb), light_dir), 0.0), shininess)
                val_color.rgb = ambient + diffuse + specular
                val_color.a = 1.0 - pow((1.0 - val_color.a), dt_scale) [S2, unofficial]
                color.rgb += (1.0 - color.a) * val_color.a * val_color.rgb [S2, unofficial]
                color.a += (1.0 - color.a) * val_color.a
                if color.a >= 0.95: break
                p += ray_dir * dt
            ```
            [S2, unofficial]

### Parameters
*   **Lighting:** ambient=1.0, diffuse=0.2, specular=0.2, shininess=10.0 [S2, unofficial].
*   **Opacity Threshold:** 0.99 for early ray termination [S3].
*   **Step Size:** `u_stepSize` is a `vec3` uniform $(1/XDIM, 1/YDIM, 1/ZDIM)$ [S4, unofficial]. `dt_scale` adjusts sampling density [S2, unofficial].
*   **Jittering:** Uses a hash function for random offset generation to reduce banding [S2, unofficial].

### Edge Cases and Pitfalls
*   **Ray Miss:** Rays that do not intersect the volume box must be discarded to prevent artifacts [S2, unofficial].
*   **Precision:** Floating-point precision in ray marching can cause gaps or artifacts; jittering helps mitigate banding [S2, unofficial].
*   **Boundary Conditions:** Entry distance must be clamped to 0.0 to ensure sampling starts at the volume surface [S2, unofficial].

## Subtopics

### [GPU Fragment Program Ray Casting](10330-gpu-fragment-program-ray-casting.md)
A variant that approximates the volume rendering integral via discrete sampling, exploiting the intrinsic parallelism of the fragment unit by associating one ray with each screen pixel. It is less performant than implicit approaches but quality decreases less with high-quality techniques. It builds on Fragment Shader Volume Ray Casting.

### [Rasterization-based Ray Setup](10857-rasterization-based-ray-setup.md)
Generates a ray for each screen fragment by rasterizing the volume's axis-aligned bounding box (AABB). It solves the problem of determining the ray origin and direction in world space for fragment shader volume ray casting, yielding identical ray setup logic for both orthogonal and perspective projections.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples along the ray, which depends on the volume dimensions and step size [G]. The two-pass approach adds constant overhead for intersection calculation [S3].
*   **Memory Complexity:** Requires storage for the 3D volume texture, transfer function, and intermediate textures (e.g., `lastHit`) [S3].
*   **Strengths:** Simple implementation, leverages standard rasterization pipeline, supports complex lighting and transfer functions [S3][G].
*   **Limitations:** Performance degrades with high-resolution volumes or small step sizes. Two-pass rendering increases memory bandwidth usage [S3][G].
*   **When to Use:** Suitable for real-time volume rendering where simplicity and flexibility in shading are prioritized over maximum performance [G].
*   **When Not to Use:** Not ideal for very large volumes requiring high sampling density or when memory bandwidth is a critical bottleneck [G].

## Background
Fragment Shader Volume Ray Casting originated as a method to leverage the programmable graphics pipeline for volume visualization [S4, unofficial]. It was developed as part of early GPU-based volume rendering techniques, moving away from CPU-based ray casting [G]. The method is described in various academic and practical implementations, including comparisons of GPU-based volume ray casting implementations [S3]. It is used in scientific visualization and medical imaging applications [S4, unofficial][S3].

## Sources
[S1] StarsX/FluidX12, https://github.com/StarsX/FluidX12, fetched 2026-10-26 (unofficial)
[S2] rordenlab/MRIcroWeb, https://github.com/rordenlab/MRIcroWeb, fetched 2026-10-26 (unofficial)
[S3] A Comparison between GPU-based Volume Ray Casting Implementations: Fragment Shader, Compute Shader, OpenCL and CUDA, https://www.researchgate.net/publication/321454253_A_Comparison_between_GPU-based_Volume_Ray_Casting_Implementations_Fragment_Shader_Compute_Shader_OpenCL_and_CUDA, fetched 2026-10-26
[S4] Volumetric Render Engine, https://github.com/mikejernil/volumetric-render-engine, fetched 2026-10-27 (unofficial)
