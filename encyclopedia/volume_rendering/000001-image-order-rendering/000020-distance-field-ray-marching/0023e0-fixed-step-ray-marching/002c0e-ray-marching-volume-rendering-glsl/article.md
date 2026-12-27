# Ray Marching Volume Rendering (GLSL)

Also called: Fragment Shader Ray Marching, GLSL Ray Marching Volume Rendering, GPGPU volume mode, GPU Ray Marching, GPU volume raymarching, GPU-Based Ray Marching, Gray-Scott 3D Volume Raymarching, Ray Marching on the GPU

## Overview
Ray Marching Volume Rendering is a direct volume rendering technique where the ray is discretized into fixed steps and marched through a 3D volume texture stored in GPU memory, accumulating color and opacity using front-to-back compositing to produce the final pixel color [S1, S3, S6, unofficial]. It processes rays independently, allowing optimizations like early ray termination and adaptive sampling, and avoids the visible slice artifacts associated with low sampling rates in slice-based methods [S9, unofficial]. It is implemented efficiently in a single fragment shader pass on standard PC graphics hardware [S4, S9, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A 3D volume texture (scalar field), a 1D transfer function (or colormap), camera matrices (View/Projection), camera position, and volume transformation matrices [S1, S2, unofficial].
*   **Outputs:** Final pixel color (RGB) and accumulated alpha (A) [S1, S3, unofficial].

**Data Structures:**
*   **Volume Texture:** Typically `gl.TEXTURE_3D` with internal format `gl.R8` (single channel, 8-bit unsigned byte) or `gl.R32F` [S6, unofficial]. Dimensions are stored in a uniform `ivec3` [S6, unofficial]. Min filter is `gl.LINEAR` [S6, unofficial]. Wrap modes are `gl.CLAMP_TO_EDGE` [S6, unofficial].
*   **Transfer Function:** A 1D texture (`gl.TEXTURE_1D` or `gl.TEXTURE_2D` with height 1) mapping scalar values to RGBA [S6, unofficial].
*   **Uniforms:**
    *   `u_volume_size` / `volume_dims`: `ivec3` dimensions of the volume [S1, S6, unofficial].
    *   `u_matrix_translation` / `worldToLocal`: `mat4` transforming world to local volume space [S1, unofficial].
    *   `u_matrix_camera_translation` / `camToWorld`: `mat4` transforming camera to world space [S1, unofficial].
    *   `eye_pos`: `vec3` camera position in world space [S6, unofficial].
    *   `proj_view`: `mat4` combined projection and view matrix [S6, unofficial].
    *   `dt_scale`: `float` controlling step size multiplier and opacity correction [S6, unofficial].
    *   `lower_bound`, `upper_bound`: `float` thresholds for the transfer function [S6, unofficial].
    *   `opacity`: `float` global opacity multiplier [S7, unofficial].
    *   `color_scalar`: `float` multiplier for layer color [S2, unofficial].
    *   `gamma`: `float` exponent for gamma correction [S2, unofficial].

**Numbered Steps:**

1.  **Ray Generation:**
    *   Compute the ray direction in camera space: `rayDir_cam = normalize(cam_rel_pos.xyz)` [S1, unofficial].
    *   Transform the ray origin to local volume space: `rayOrigin_local = (camToLocal * vec4(0.0, 0.0, 0.0, 1.0)).xyz` where `camToLocal = worldToLocal * camToWorld` [S1, unofficial].
    *   Transform the ray direction to local volume space and normalize: `rayDir_local = normalize((camToLocal * vec4(rayDir_cam, 0.0)).xyz)` [S1, unofficial].
    *   *Alternative (Screen-space):* Calculate ray direction from fragment coordinates: `ray_direction.xy = 2.0 * gl_FragCoord.xy / viewport_size - 1.0; ray_direction.x *= aspect_ratio; ray_direction.z = -focal_length; ray_direction = (vec4(ray_direction, 0) * ViewMatrix).xyz` [S3, unofficial].

2.  **Ray-Box Intersection:**
    *   Define the volume bounding box. For a unit cube, `boxMin = vec3(0.0)` and `boxMax = vec3(1.0)` [S6, unofficial], or `vec3(-0.5)` to `vec3(0.5)` [S8, unofficial].
    *   Compute the intersection interval `[t0, t1]` using the slab method:
        ```glsl
        vec3 invDir = 1.0 / (rayDir_local + 0.0000001); // Add epsilon to avoid division by zero [S1, S7, unofficial]
        vec3 t0s = (boxMin - rayOrigin_local) * invDir;
        vec3 t1s = (boxMax - rayOrigin_local) * invDir;
        vec3 tSmaller = min(t0s, t1s);
        vec3 tLarger = max(t0s, t1s);
        float t0 = max(max(tSmaller.x, tSmaller.y), max(tSmaller.z, 0.0));
        float t1 = min(min(tLarger.x, tLarger.y), tLarger.z);
        ```
    *   If `t0 > t1`, the ray misses the volume; discard the fragment [S6, S8, unofficial].
    *   Clamp `t0` to be at least 0.0 [S1, S6, unofficial].

3.  **Step Size Calculation:**
    *   *Fixed Step:* Define a constant `STEP_SIZE` (e.g., 0.01) [S8, unofficial] or calculate based on diagonal traversal: `gStepSize = 1.73205081 / float(MAX_STEPS)` [S5, unofficial].
    *   *Voxel-Aligned Step:* Calculate `dt` to ensure at least one sample per voxel dimension: `size = vec3(u_volume_size) * abs(rayDir_local); dt_vec = 1.0 / size; dt = min(dt_vec.x, min(dt_vec.y, dt_vec.z))` [S1, unofficial].
    *   *Scaled Step:* `dt = dt_scale * min(dt_vec.x, min(dt_vec.y, dt_vec.z))` [S6, unofficial].

4.  **Ray Marching Loop:**
    *   Initialize `accumulatedColor = vec4(0.0)` and `accumulatedAlpha = 0.0` [S7, S8, unofficial].
    *   Loop from `t = t0` to `t < t1` with step `dt` [S1, S6, unofficial]:
        1.  **Sample Position:** Compute world/local position: `pos = rayOrigin_local + t * rayDir_local` [S1, S8, unofficial].
        2.  **Texture Coordinate Adjustment:** Add offset `+0.5` to map to texture coordinates [S1, S8, unofficial]. `samplePos = pos + vec3(0.5)`.
        3.  **Boundary Check:** If any coordinate of `samplePos` is outside `[0.0, 1.0]`, skip sample [S1, unofficial].
        4.  **Volume Sample:** Read scalar value: `val = texture(volume, samplePos).r` [S1, S6, unofficial].
        5.  **Transfer Function:** Map `val` to color and alpha.
            *   If `val < lower_bound` or `val > upper_bound`, set `val = 0.0` [S6, unofficial].
            *   `voxel_color = texture(transfer_fn, vec2(val, 0.5))` [S1, unofficial].
            *   Or use a colormap: `val_color = vec4(texture(colormap, vec2(val, 0.5)).rgb, val)` [S6, unofficial].
        6.  **Alpha/Color Adjustment:**
            *   Calculate alpha contribution: `a = val * voxel_color.a` [S1, unofficial].
            *   Or apply opacity correction: `a_corrected = 1.0 - pow(1.0 - a_val, dt_scale)` [S6, unofficial].
            *   Scale alpha: `layer_col.a *= opacity` [S2, unofficial].
            *   Scale color: `layer_col *= color_scalar` [S2, unofficial].
        7.  **Front-to-Back Compositing:**
            *   `accumulatedColor.rgb += (1.0 - accumulatedColor.a) * a * voxel_color.rgb` [S1, S6, unofficial].
            *   `accumulatedColor.a += (1.0 - accumulatedColor.a) * a` [S1, S6, unofficial].
            *   *Max-Value Sampling Variant:* If `u_enable_max_value_sampling == 1`, update `color.rgb = voxel_color.rgb * a` and `color.a = max(a, color.a)` if `a > color.a` [S1, unofficial].
        8.  **Early Ray Termination:** If `accumulatedColor.a >= 0.95` (or 0.96 [S7, unofficial]), break the loop [S6, S7, S8, unofficial].
        9.  **Advance Ray:** `t += dt` [S8, unofficial].

5.  **Final Output:**
    *   Blend with background: `colour.rgb = colour.a * colour.rgb + (1 - colour.a) * pow(background_colour, vec3(gamma)).rgb` [S3, unofficial].
    *   Apply gamma correction: `a_colour.rgb = pow(colour.rgb, vec3(1.0 / gamma))` [S3, unofficial].
    *   Discard fragments with very low final alpha (e.g., `< 0.004`) to avoid rendering transparent voids [S7, S8, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march_volume(ray_origin, ray_dir, volume_tex, transfer_fn, volume_size, world_to_local, cam_to_world, dt_scale, lower_bound, upper_bound, opacity, color_scalar, gamma, max_steps):
    # 1. Ray Generation
    cam_to_local = inverse(world_to_local) * cam_to_world
    ray_origin_local = (cam_to_local * vec4(ray_origin, 1.0)).xyz
    ray_dir_local = normalize((cam_to_local * vec4(ray_dir, 0.0)).xyz)
    
    # 2. Ray-Box Intersection (Unit Cube [0,1]^3)
    box_min = vec3(0.0)
    box_max = vec3(1.0)
    inv_dir = 1.0 / (ray_dir_local + 0.0000001)
    
    t0s = (box_min - ray_origin_local) * inv_dir
    t1s = (box_max - ray_origin_local) * inv_dir
    
    t_smaller = min(t0s, t1s)
    t_larger = max(t0s, t1s)
    
    t0 = max(max(t_smaller.x, t_smaller.y), max(t_smaller.z, 0.0))
    t1 = min(min(t_larger.x, t_larger.y), t_larger.z)
    
    if t0 > t1:
        return vec4(0.0, 0.0, 0.0, 0.0)
        
    travel_distance = t1 - t0
    if travel_distance <= 0.0:
        return vec4(0.0, 0.0, 0.0, 0.0)

    # 3. Step Size (Voxel-aligned)
    size = vec3(volume_size) * abs(ray_dir_local)
    dt_vec = 1.0 / size
    dt = min(dt_vec.x, min(dt_vec.y, dt_vec.z))
    
    # 4. Ray Marching
    accumulated_color = vec4(0.0)
    accumulated_alpha = 0.0
    
    t = t0
    step_count = 0
    while t < t1 and accumulated_alpha < 0.95 and step_count < max_steps:
        # Sample Position
        pos = ray_origin_local + t * ray_dir_local
        sample_pos = pos + vec3(0.5)
        
        # Boundary Check
        if sample_pos.x < 0.0 or sample_pos.x > 1.0 or \
           sample_pos.y < 0.0 or sample_pos.y > 1.0 or \
           sample_pos.z < 0.0 or sample_pos.z > 1.0:
            t += dt
            step_count += 1
            continue
            
        # Volume Sample
        val = sample_texture(volume_tex, sample_pos).r
        
        # Transfer Function
        if val < lower_bound or val > upper_bound:
            val = 0.0
            
        voxel_color = sample_texture(transfer_fn, vec2(val, 0.5))
        
        # Alpha/Color Adjustment
        a = val * voxel_color.a
        if a <= 0.001:
            t += dt
            step_count += 1
            continue
            
        # Front-to-Back Compositing
        accumulated_color.rgb += (1.0 - accumulated_alpha) * a * voxel_color.rgb
        accumulated_alpha += (1.0 - accumulated_alpha) * a
        
        t += dt
        step_count += 1
        
    # 5. Final Output
    if accumulated_alpha < 0.004:
        return vec4(0.0, 0.0, 0.0, 0.0)
        
    return vec4(accumulated_color.rgb, accumulated_alpha)
```

## Subtopics

### Main Rendering Loop (GLSL Fragment Shader)
A variant that coordinates ray generation, antialiasing, refinement, and shading using GLSL subroutines. It retrieves depth ranges, antialiases the ray, refines the intersection, and computes ambient occlusion and shadow before shading [S10, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of pixels and $S$ is the number of steps per ray. Performance depends on resolution and step count, with frame rates dropping as steps increase [S9, unofficial].
*   **Memory Complexity:** $O(V)$, where $V$ is the volume of the 3D texture. The method stores the entire volume in GPU memory [S6, unofficial].
*   **Measured Performance:** On a 3.8GHz Pentium 4 with two nVidia GeForce FX7950 GX2 512Mb GPUs, rendering a 512x512x73 voxel Knee Model at 500 steps yielded 44 fps, compared to 134 fps for Shear-Warp at s=1 [S9, unofficial]. For a Skull Model, GPU Ray Marching achieved 308 fps at 50 steps, dropping to 44 fps at 500 steps [S9, unofficial]. Ray Marching at 400 steps (48 fps) was faster than Shear-Warp at sampling rate 10 (10 fps) [S9, unofficial].
*   **Strengths:** Single-pass implementation in fragment shaders; supports complex transfer functions and lighting; early ray termination improves performance for transparent volumes; avoids CPU-GPU data transfer bottlenecks when using GPGPU modes [S7, S9, unofficial].
*   **Limitations:** Aliasing artifacts appear when sampling rate is too low [S9, unofficial]; visible slice artifacts if interpolation is poor; performance degrades significantly with high step counts or large volumes compared to hierarchical methods [S9, unofficial].
*   **When to Use:** Real-time visualization of dense volumes on standard PC graphics hardware [S4, S9, unofficial].
*   **When Not to Use:** Sparse volumes where empty space skipping is critical (use [Volumetric Raycasting](3462-volumetric-raycasting.md)); extremely large datasets that exceed GPU memory [S9, unofficial].

## Background
Ray marching volume rendering on the GPU emerged in the early 2000s with the advent of programmable graphics hardware, leveraging 3D textures and fragment shaders for real-time visualization [S4, unofficial]. It was popularized for medical imagery and scientific visualization as a simpler alternative to Shear-Warp, offering better quality with early termination [S9, unofficial]. The technique evolved to include GPGPU modes, allowing direct sampling from GPU textures without CPU readback, further improving performance [S7, unofficial].

## Sources
[S1] jaanonim/volume-rendering, https://github.com/jaanonim/volume-rendering, fetched 2026-10-26 (unofficial)
[S2] blackears/godot_volume_layers, https://github.com/blackears/godot_volume_layers, fetched 2026-10-26 (unofficial)
[S3] jimpelton/subvol, https://github.com/jimpelton/subvol, fetched 2026-10-26 (unofficial)
[S4] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S5] rbaravalle/webgl-volumetric, https://github.com/rbaravalle/webgl-volumetric, fetched 2026-10-27 (unofficial)
[S6] sunjianxin/rendner_webgl, https://github.com/sunjianxin/rendner_webgl, fetched 2026-10-27 (unofficial)
[S7] dueyama/gray-scott-3d, https://github.com/dueyama/gray-scott-3d, fetched 2026-10-27 (unofficial)
[S8] ZephirFXEC/HNanoSolver, https://github.com/ZephirFXEC/HNanoSolver, fetched 2026-10-27 (unofficial)
[S9] GPU-Based Volume Rendering for Medical Imagery, https://scholarly.org/pdf/display/gpu-based-volume-rendering-for-medical-imagery, fetched 2026-10-28 (unofficial)
[S10] Csabix/Interactive-SDF-Renderer, https://github.com/Csabix/Interactive-SDF-Renderer, fetched 2026-10-27 (unofficial)
