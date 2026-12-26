# Volume Ray Casting with Marching

Also called: Marching along the point of view, Ray Casting with Adaptive Step Size and Early Ray Termination, Volume Rendering via Ray Casting, Volume ray tracing

## Overview
Volume Ray Casting with Marching is an image-order rendering technique that integrates color and opacity along rays cast from the camera through a scalar field volume [S2, S3, unofficial]. It solves the problem of visualizing 3D volumetric data by accumulating light contribution from front to back [S2, S3, unofficial]. It is distinguished from splatting and 3D texture mapping by its explicit integration along ray paths [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume texture (scalar field), a camera position $\mathbf{o}$ and direction $\mathbf{d}$ for each pixel, a transfer function (often a 2D colormap), and volume bounds ($\mathbf{box}_{min}, \mathbf{box}_{max}$) [S2, S3, unofficial].
*   **Output:** A 2D image with accumulated color and opacity per pixel [S2, S3, unofficial].

**Data Structures:**
*   **Volume Texture:** A 3D texture sampled along the ray to retrieve scalar density values [S2, unofficial].
*   **Colormap:** A 2D texture mapping scalar values to RGBA [S2, unofficial].
*   **Bounding Box:** Defines volume extent with minimum and maximum coordinates [S2, unofficial].

**Parameters:**
*   `dt_scale`: A multiplier for the base step size [S2, unofficial].
*   `ert_threshold`: Early Ray Termination threshold for accumulated opacity, typically 0.95 [S2, unofficial].

**Algorithm Steps:**

1.  **Ray-Box Intersection:**
    Calculate the entry ($t_0$) and exit ($t_1$) distances of the ray $r(t) = \mathbf{o} + t\mathbf{d}$ with the volume bounding box [S2, unofficial]. If $t_0 > t_1$, discard the ray [S2, unofficial]. Clamp the entry distance to be non-negative: $t_{hit.x} = \max(t_{hit.x}, 0.0)$ [S2, unofficial].

2.  **Step Size Calculation:**
    Compute the step size $dt$ based on the volume dimensions ($\mathbf{V}_{dims}$), ray direction ($\mathbf{d}$), and scaling factor $dt_{scale}$ [S2, unofficial]:
    $$ dt = dt_{scale} \times \min \left( \frac{1}{|d_x| \cdot V_{dims,x}}, \frac{1}{|d_y| \cdot V_{dims,y}}, \frac{1}{|d_z| \cdot V_{dims,z}} \right) $$
    [S2, unofficial]

3.  **Jittering (Optional but Recommended):**
    To reduce aliasing artifacts (e.g., "wood grain"), generate a random offset for the starting position within the first voxel [S2, unofficial]. This can be calculated using a hash function on fragment coordinates, such as `wang_hash` [S2, unofficial]. Note: Jittering may cause artifacts on flat surfaces [S2, unofficial].

4.  **Initialization:**
    Initialize the sample position $\mathbf{p}$ at the entry point plus the jittered offset:
    $$ \mathbf{p} = \mathbf{o} + (t_{hit.x} + \text{offset} \cdot dt) \cdot \mathbf{d} $$
    [S2, unofficial]
    Initialize accumulated color $C_{out} = (0,0,0,0)$ [G].

5.  **Marching Loop:**
    Iterate from $t = t_{hit.x}$ to $t = t_{hit.y}$ with step $dt$:
    a. **Sample:** Read the scalar value $v$ from the volume texture at $\mathbf{p}$ [S2, unofficial].
    b. **Transfer Function:** Map $v$ to color and opacity using the colormap [S2, unofficial]. For 16-bit data, normalize $v$ by 65536.0 [S2, unofficial].
       $$ \mathbf{c}_{sample} = \text{texture}(\text{colormap}, (v, 0.5)) $$
       $$ \alpha_{sample} = v \cdot \mathbf{c}_{sample}.a $$
       $$ \mathbf{C}_{sample} = \mathbf{c}_{sample}.rgb $$
       [S2, unofficial]
    c. **Opacity Correction:** Correct the sample opacity for the step size to approximate the integral of absorption:
       $$ \alpha_{corrected} = 1 - (1 - \alpha_{sample})^{dt_{scale}} $$
       [S2, unofficial]
    d. **Compositing:** Accumulate color and opacity using front-to-back compositing:
       $$ C_{out}.rgb += (1.0 - C_{out}.a) \cdot \alpha_{corrected} \cdot \mathbf{C}_{sample} $$
       $$ C_{out}.a += (1.0 - C_{out}.a) \cdot \alpha_{corrected} $$
       [S2, unofficial]
    e. **Advance:** Update position $\mathbf{p} += \mathbf{d} \cdot dt$ [S2, unofficial].
    f. **Early Ray Termination (ERT):** If accumulated opacity $C_{out}.a \ge 0.95$, break the loop [S2, unofficial].

6.  **Final Output:**
    The final pixel color is $C_{out}$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_ray_casting(ray_origin, ray_dir, volume_tex, colormap_tex, box_min, box_max, volume_dims, dt_scale, is_16bit=False, ert_threshold=0.95, frag_coord=None):
    # 1. Ray-Box Intersection (slab method)
    t0 = (box_min - ray_origin) / ray_dir
    t1 = (box_max - ray_origin) / ray_dir
    t_enter = max(min(t0.x, t1.x), min(t0.y, t1.y), min(t0.z, t1.z))
    t_exit = min(max(t0.x, t1.x), max(t0.y, t1.y), max(t0.z, t1.z))
    if t_enter > t_exit:
        return vec4(0.0, 0.0, 0.0, 0.0)
    t_hit_x = max(t_enter, 0.0)
    t_hit_y = t_exit

    # 2. Step Size Calculation
    dt_vec = vec3(1.0) / (volume_dims * abs(ray_dir))
    dt = dt_scale * min(dt_vec.x, dt_vec.y, dt_vec.z)

    # 3. Jittering
    def wang_hash(n):
        n = (n << 13) ^ n
        return 1.0 - ((n * (n * n * 15731 + 789221) + 1376312589) & 0x7fffffff) / 2147483648.0

    offset = wang_hash(int(frag_coord.x + 640.0 * frag_coord.y))

    # 4. Initialization
    p = ray_origin + (t_hit_x + offset * dt) * ray_dir
    color = vec4(0.0, 0.0, 0.0, 0.0)

    # 5. Marching Loop
    t = t_hit_x
    while t < t_hit_y:
        # Sample Volume
        val_raw = volume_tex.sample(p).r
        val = val_raw / 65536.0 if is_16bit else val_raw

        # Transfer Function
        trans_sample = colormap_tex.sample(vec2(val, 0.5))
        alpha_sample = val * trans_sample.a
        color_sample = trans_sample.rgb

        # Opacity Correction
        alpha_corrected = 1.0 - pow(1.0 - alpha_sample, dt_scale)

        # Compositing
        color.rgb += (1.0 - color.a) * alpha_corrected * color_sample
        color.a += (1.0 - color.a) * alpha_corrected

        # Early Ray Termination
        if color.a >= ert_threshold:
            break

        # Advance
        p += ray_dir * dt
        t += dt

    return color
```

## Subtopics

### [Shadow Occlusion via Occlusion Camera](16371-shadow-occlusion-via-occlusion-camera.md)
This method uses a dedicated child camera (the "Occlusion Camera") to render a depth map from the light's perspective, allowing scene geometry to block volumetric light beams. Unlike standard URP shadows which depend on the light's Shadow Type and global URP shadow settings, this occlusion map operates independently, enabling volumetric shadows even when the light casts no regular geometric shadows. It is integrated into the ray marching shader, which computes shadow coordinates at the ray's entry and exit points from the volume.

### [Basic Volumetric Cone Lighting](17756-basic-volumetric-cone-lighting.md)
Basic Volumetric Cone Lighting is a post-processing technique that renders a volumetric light beam shaped like a cone originating from a light position and pointing in a specific direction, using screen-space raymarching. It solves the problem of rendering visible light shafts in real-time by accumulating light density along rays cast from the camera into the scene.

### Neural Asset Shader
A technique to convert a neural radiance field model into efficient GLSL or HLSL shader code, enabling real-time volumetric raycasting that blends with existing engine subsystems [S4, unofficial]. It transpiles the optimized model architecture (grid features + MLPs) into pixel shader code, executes volumetric raycasting in the pixel shader, and blends the rendered neural asset result with the background consisting of other mesh- or volume-based objects [S4, unofficial].

### Raymarched Anisotropic Scattering with Soft Shadows
Enhanced raymarching for volumetric media that supports configurable dual-lobe anisotropic scattering, soft screen-space penumbrae, and spatial step jitter [S5, unofficial]. It packs shadow steps and anisotropy values into a single uniform slot for compatibility, applies spatial step jitter during raymarching to reduce aliasing and banding artifacts, modulates density based on height for natural atmospheric effects, generates coherent wisps and axis-weighted dust patterns for visual detail, and calculates soft screen-space penumbrae for shadows cast by volumetric objects [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Reduces aliasing artifacts (e.g., "wood grain") via jittering; saves computation via Early Ray Termination (ERT) [S2, unofficial].
*   **Limitations:** Jittering can cause artifacts on flat surfaces; requires careful step size calculation to avoid banding [S2, unofficial].
*   **When to use:** When explicit front-to-back integration and transfer function mapping are needed [S2, S3, unofficial].
*   **When not to use:** Avoid jittering on flat surfaces to prevent artifacts [S2, unofficial].

## Background
Volume Ray Casting was introduced as one of the three primary volume rendering techniques alongside Splatting and 3D Texture Mapping [S3, unofficial]. It is based on the direct integration of the Radiative Transfer Equation along rays [S2, S3, unofficial]. The method has been widely implemented in visualization software and real-time engines, often optimized with techniques like Early Ray Termination and adaptive step sizes [S2, unofficial]. Recent developments include the integration of neural radiance fields into raycasting shaders [S4, unofficial] and enhanced scattering models for real-time graphics [S5, unofficial].

## Sources
[S1] WebGL for Numerical PDEs (Session 11): Volume Ray Casting, https://www.youtube.com/watch?v=X095f9QzSBo, fetched 2026-10-27 (unofficial)
[S2] johanna-b/VisWeb, https://github.com/johanna-b/VisWeb, fetched 2026-10-27 (unofficial)
[S3] Visualization, https://www.cs.cmu.edu/~jkh/462_s07/24_visualization.pdf, fetched 2026-10-27 (unofficial)
[S4] Neural Assets: Volumetric Object Capture and Rendering for Interactive Environments, https://core.ac.uk/download/552466290.pdf, fetched 2026-10-30 (unofficial)
[S5] Improve volumetric lighting and emissive glow proxies, https://github.com/EVEngine/EVEngine/pull/462, fetched 2026-10-26 (unofficial)
