# Ray Marching Volume Rendering with Geometry Occlusion

Also called: GPU Ray Marching

## Overview
A front-to-back ray marching technique that renders a 3D volume texture by stepping along rays from the camera, compositing color and opacity, and using pre-rendered opaque geometry to occlude the volume and adjust sampling rates [S1, unofficial]. It solves the problem of self-occlusion in volume rendering by decoupling the occlusion estimation from the ray step, using spatial averaging of a pre-rendered occlusion texture to modulate the current slice's contribution [S1, unofficial]. Unlike standard front-to-back ray casting which integrates opacity along the ray, this method stops the volume march at opaque geometry surfaces, preventing the volume from rendering "through" solid objects [S1, unofficial]. It differs from its sibling [Volumetric Raycasting](3462-volumetric-raycasting.md) by explicitly handling geometry occlusion via depth buffer checks, and from [Image-space Volume Ray Marching](20131-image-space-volume-ray-marching.md) by relying on explicit bounding box intersection rather than screen-space ray reconstruction [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D volume texture (`volume_tex`), 2D colormap texture (`colormap_tex`), camera position (`eye_pos`), camera orientation matrices, opaque geometry depth buffer (`depth_tex`), and scene color buffer [S1, unofficial].
*   **Outputs:** Final composited color and opacity buffer [S1, unofficial].

**Data Structures:**
*   **Render Targets:** Two textures created via `gl.texStorage2D` [S1, unofficial].
    *   Target 0: `gl.RGBA8` format, size `WIDTH x HEIGHT` [S1, unofficial].
    *   Target 1: `gl.DEPTH_COMPONENT32F` format, size `WIDTH x HEIGHT` [S1, unofficial].
*   **Framebuffers:**
    *   `depthColorFbo`: Attaches Target 0 to `COLOR_ATTACHMENT0` and Target 1 to `DEPTH_ATTACHMENT` [S1, unofficial].
    *   `colorFbo`: Attaches Target 0 to `COLOR_ATTACHMENT0` only [S1, unofficial].
*   **Colormap Texture:** 2D texture `gl.SRGB8_ALPHA8` format, size 180x1, loaded from `colormaps/cool-warm-paraview.png`, filtered with `LINEAR` [S1, unofficial].
*   **Volume Dimensions:** `volume_dims` (width, height, depth) as `ivec3` [S1, unofficial].

**Parameters:**
*   `dt_scale`: A scalar multiplier for the base step size, controlling sampling density, used as `uniform float dt_scale` [S1, unofficial].
*   `volume_dims`: The dimensions (width, height, depth) of the 3D volume texture [S1, unofficial].

**Algorithm Steps:**

1.  **Ray Direction Calculation:** In the vertex shader, calculate the ray direction: `vray_dir = pos - transformed_eye` [S1, unofficial]. Normalize this vector in the fragment shader [S1, unofficial].
2.  **Ray-Box Intersection:** Intersect the ray with the unit box `[0,1]³` using the slab method to get entry (`t_entry`) and exit (`t_exit`) distances [S1, unofficial].
    *   Formula:
        $$t_{min} = \frac{box_{min} - orig}{dir}$$
        $$t_{max} = \frac{box_{max} - orig}{dir}$$
        $$t_{entry} = \max(\min(t_{min}.x, t_{max}.x), \min(t_{min}.y, t_{max}.y), \min(t_{min}.z, t_{max}.z))$$
        $$t_{exit} = \min(\max(t_{min}.x, t_{max}.x), \max(t_{min}.y, t_{max}.y), \max(t_{min}.z, t_{max}.z))$$
    *   If `t_entry > t_exit`, discard the pixel [S1, unofficial].
3.  **Step Size Calculation:** Calculate the base step size `dt` [S1, unofficial]:
    $$dt = dt\_scale \times \min\left(\frac{1.0}{volume\_dims.x \times |ray\_dir.x|}, \frac{1.0}{volume\_dims.y \times |ray\_dir.y|}, \frac{1.0}{volume\_dims.z \times |ray\_dir.z|}\right)$$
4.  **Jitter Offset:** Add a jitter offset to `t_entry` to reduce banding artifacts [S1, unofficial]. The offset is calculated using a hash function and added to `t_entry` [S1, unofficial].
5.  **Geometry Occlusion Check:** Check for opaque geometry intersection via the depth buffer `z` [S1, unofficial].
    *   If geometry exists (`z < 1.0`), reconstruct the geometry position in world space [S1, unofficial].
    *   Calculate the distance to the geometry surface, `geom_t` [S1, unofficial].
    *   Adjust `dt` and `t_exit` to stop the volume march at the geometry surface. Specifically, set `t_exit = geom_t` [S1, unofficial].
    *   If no geometry is present (`z >= 1.0`), the ray marches through the entire box (`t_exit` remains the exit point of the unit box) [S1, unofficial].
6.  **Volume Marching Loop:** Loop from `t_entry` to `t_exit` with step `dt` [S1, unofficial].
    *   Sample the volume texture at the current ray position [S1, unofficial].
    *   Lookup the color from the colormap texture using the sampled value [S1, unofficial].
    *   Apply opacity correction:
        $$a_{corrected} = 1.0 - (1.0 - a_{sample})^{dt_{correction}}$$
        where `dt_correction` scales the sample opacity based on step size relative to a reference, ensuring consistent appearance regardless of step count [S1, unofficial].
    *   Accumulate color and alpha using front-to-back compositing:
        $$C_{out} = C_{in} + (1.0 - C_{in}.a) \times C_{sample}.a \times C_{sample}.rgb$$
        $$A_{out} = A_{in} + (1.0 - A_{in}.a) \times C_{sample}.a$$
    *   Break if `color.a >= 0.99` [S1, unofficial].
7.  **Final Composite:** If geometry exists, take a final sample at `t_exit` (the geometry surface) and composite it [S1, unofficial]. The code composites volume data at the surface location, implying the geometry is just an occluder for the volume march, or the volume data at the surface is used to color the geometry [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_marching_volume_with_geometry_occlusion(eye_pos, ray_dir, volume_tex, colormap_tex, depth_tex, volume_dims, dt_scale, proj_inv, view_inv):
    # 1. Ray-Box Intersection (Robust slab method)
    box_min = vec3(0.0)
    box_max = vec3(1.0)
    
    t_min = (box_min - eye_pos) / ray_dir
    t_max = (box_max - eye_pos) / ray_dir
    
    t_entry = max(min(t_min.x, t_max.x), min(t_min.y, t_max.y), min(t_min.z, t_max.z))
    t_exit = min(max(t_min.x, t_max.x), max(t_min.y, t_max.y), max(t_min.z, t_max.z))
    
    if t_entry > t_exit:
        return vec4(0.0, 0.0, 0.0, 0.0)
    
    # 2. Step Size Calculation
    dt = dt_scale * min(1.0 / (volume_dims[0] * abs(ray_dir[0])), 
                        1.0 / (volume_dims[1] * abs(ray_dir[1])), 
                        1.0 / (volume_dims[2] * abs(ray_dir[2])))
    
    # 3. Jitter Offset
    jitter = wang_hash(eye_pos.xy) * dt
    t_entry += jitter
    
    # 4. Geometry Occlusion Check
    # Standard depth reconstruction [G]
    z_ndc = 2.0 * depth_tex_read() - 1.0
    clip_pos = vec4(2.0 * depth_tex_uv().x - 1.0, 2.0 * depth_tex_uv().y - 1.0, z_ndc, 1.0)
    world_pos = proj_inv * clip_pos
    world_pos /= world_pos.w
    geom_t = length(world_pos - eye_pos)
    
    if geom_t < t_exit and geom_t > t_entry:
        t_exit = geom_t
    
    # 5. Volume Marching Loop
    color_out = vec4(0.0, 0.0, 0.0, 0.0)
    t = t_entry
    
    while t < t_exit:
        # Sample volume
        vol_sample = texture(volume_tex, t * ray_dir + eye_pos)
        
        # Lookup color
        col_sample = texture(colormap_tex, vec2(vol_sample.r, 0.5))
        
        # Opacity Correction
        dt_correction = dt # Standard scaling [G]
        a_corrected = 1.0 - pow(1.0 - col_sample.a, dt_correction)
        
        # Front-to-Back Compositing
        color_out.rgb += (1.0 - color_out.a) * a_corrected * col_sample.rgb
        color_out.a += (1.0 - color_out.a) * a_corrected
        
        # Break if opaque enough
        if color_out.a >= 0.99:
            break
        
        t += dt
    
    # 6. Final Composite
    if t_exit < 1.0: # Assuming 1.0 is the max t for the box
        final_vol_sample = texture(volume_tex, t_exit * ray_dir + eye_pos)
        final_col_sample = texture(colormap_tex, vec2(final_vol_sample.r, 0.5))
        final_a_corrected = 1.0 - pow(1.0 - final_col_sample.a, dt)
        color_out.rgb += (1.0 - color_out.a) * final_a_corrected * final_col_sample.rgb
        color_out.a += (1.0 - color_out.a) * final_a_corrected
        
    return color_out

def wang_hash(p):
    # Standard integer hash [G]
    p = vec3(p[0] * 159.165, p[1] * 159.165, 0.0)
    return fract(sin(dot(p, vec3(12.9898, 78.233, 45.164))) * 43758.5453)
```

**Edge Cases and Pitfalls:**
*   **Non-uniform volume scaling:** Requires translation adjustment [S1, unofficial]. The code calculates `volume_translation = vec3(0.5) - volume_scale * 0.5` to center the volume in the `[-0.5, 0.5]` or `[0,1]` space depending on interpretation, ensuring correct ray origin transformation [S1, unofficial].
*   **Geometry occlusion handling:** If no geometry is present (`z >= 1.0`), the ray marches through the entire box [S1, unofficial]. If geometry is present, the ray stops at the geometry surface (`t_exit = geom_t`) and a final sample is taken at that surface point to composite the geometry color/opacity if needed (though the code composites volume data at the surface location, implying the geometry is just an occluder for the volume march, or the volume data at the surface is used to color the geometry) [S1, unofficial].
*   **Precision:** Floating-point precision issues may arise when `t_entry` and `t_exit` are very close, or when `dt` is very small [S1, unofficial]. Jittering helps mitigate banding but may introduce noise [S1, unofficial].

## Subtopics

### [Direct Volume Rendering with Precomputed Occlusion (DOS)](4566-direct-volume-rendering-with-precomputed-occlusion-dos.md)
Direct Volume Rendering with Precomputed Occlusion (DOS) is a single-pass, image-order ray marching technique that approximates volumetric attenuation from behind the current sample using precomputed 2D occlusion maps. It solves the problem of self-occlusion in volume rendering without requiring full volumetric integration or multiple rendering passes. Unlike standard front-to-back ray casting which integrates opacity along the ray, DOS decouples the occlusion estimation from the ray step, using spatial averaging of a pre-rendered occlusion texture to modulate the current slice's contribution.

### [Image-space Volume Ray Marching](20131-image-space-volume-ray-marching.md)
Image-space Volume Ray Marching renders 3D volumetric data (such as nebulae or aurorae) by executing a fragment shader for every pixel on a full-screen quad, rather than using an in-scene geometric primitive like a box to encapsulate the volume. This approach decouples the volume rendering from the scene geometry pipeline, allowing the volume to be treated as a post-processing effect that interacts with the existing frame buffer and depth buffer. It differs from its parent method, [Ray Marching Volume Rendering with Geometry Occlusion](2066-ray-marching-volume-rendering-with-geometry-occlusion.md), by bypassing the explicit bounding box intersection and geometry occlusion steps, relying instead on image-space depth testing and screen-space ray reconstruction.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples per ray, which is determined by the step size `dt` and the length of the ray segment within the volume [S1, unofficial]. The step size is inversely proportional to the volume dimensions and ray direction magnitude [S1, unofficial].
*   **Memory Complexity:** Proportional to the size of the 3D volume texture and the 2D colormap texture [S1, unofficial]. The render targets and framebuffers add overhead proportional to the screen resolution [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Performance scales with the resolution of the volume texture and the screen resolution [S1, unofficial]. Higher `dt_scale` values (smaller steps) increase accuracy but reduce performance [S1, unofficial].
*   **Strengths:** Handles geometry occlusion efficiently by stopping the volume march at opaque surfaces [S1, unofficial]. Simple to implement on the GPU [S1, unofficial].
*   **Limitations:** Requires pre-rendered geometry depth buffer [S1, unofficial]. May suffer from banding artifacts if jittering is not used [S1, unofficial]. Precision issues may arise with very small or large volumes [S1, unofficial].
*   **When to use:** When rendering volumetric data that needs to be occluded by opaque geometry, and when performance is a concern [S1, unofficial].
*   **When not to use:** When high accuracy is required and the volume is complex, or when the geometry is not available or changes frequently [S1, unofficial].

## Background
Origin: The method is described in the context of the `webgl-marching-cubes` project by Twinklebear [S1, unofficial]. The specific implementation details are derived from the code and notes provided in the source [S1, unofficial].

## Sources
[S1] Twinklebear/webgl-marching-cubes, https://github.com/Twinklebear/webgl-marching-cubes, fetched 2026-10-26 (unofficial)
