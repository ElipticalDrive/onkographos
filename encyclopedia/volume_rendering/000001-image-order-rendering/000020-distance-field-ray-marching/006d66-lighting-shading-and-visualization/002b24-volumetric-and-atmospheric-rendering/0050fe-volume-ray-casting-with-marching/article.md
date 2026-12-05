# Volume Ray Casting with Marching

Also called: Marching along the point of view, Ray Casting with Adaptive Step Size and Early Ray Termination, Volume Rendering via Ray Casting, Volume ray tracing

## Overview
Volume Ray Casting with Marching is an image-order rendering technique that casts rays from the camera through a volumetric scalar field, sampling the field at discrete intervals to accumulate color and opacity using front-to-back compositing [S2, unofficial]. It solves the problem of visualizing 3D scalar data (such as medical CT scans or atmospheric density) by projecting it onto a 2D screen while preserving depth cues and transparency [S2, unofficial]. It integrates color and opacity along a ray [S3, unofficial]. Builds on [Volumetric and Atmospheric Rendering](4968-volumetric-and-atmospheric-rendering.md).

## How it works
The method computes the final pixel color by integrating light contribution along a ray $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera origin and $\mathbf{d}$ is the normalized direction vector [G]. The integration proceeds from the camera outward (front-to-back) through the volume bounds [G].

### Inputs and Outputs
*   **Inputs**:
    *   Camera origin $\mathbf{o}$ and normalized direction $\mathbf{d}$ [G].
    *   Volume 3D texture with dimensions $V_{dims} = (V_x, V_y, V_z)$ and bounding box $[box_{min}, box_{max}]$ [S2, unofficial].
    *   2D colormap texture for the transfer function [S2, unofficial].
    *   Parameters: step size scale $dt_{scale}$, early termination threshold (default 0.95 opacity) [S2, unofficial].
*   **Outputs**:
    *   Final pixel color and accumulated opacity [G].

### Data Structures
*   **Volume Texture**: 3D texture storing scalar values; 16-bit data is normalized by 65536.0 [S2, unofficial].
*   **Colormap Texture**: 2D texture mapping normalized scalar values (x-axis) to RGBA, with y-axis fixed at 0.5 [S2, unofficial].
*   **Ray State**: Tracks entry/exit distances ($t_{entry}, t_{exit}$), current position $p$, and accumulators $C, A$ [S2, unofficial].

### Numbered Steps

1.  **Calculate Back Plate Position**: Determine the position of the back of the volume bounding box relative to the camera to establish the maximum ray extent [S1, unofficial].
2.  **Calculate Ray Direction**: Normalize the view ray direction vector $\mathbf{d}$ [S2, unofficial].
3.  **Calculate Front Plate Position**: Determine the position of the front of the volume bounding box [S1, unofficial].
4.  **Intersect Ray with Volume Bounds**: Compute the entry distance $t_0$ and exit distance $t_1$ where the ray intersects the bounding box defined by $box_{min}$ and $box_{max}$ [S2, unofficial].
    *   If $t_0 > t_1$, discard the ray (the ray does not intersect the volume) [S2, unofficial].
    *   Clamp the entry distance to non-negative values: $t_{entry} = \max(t_0, 0.0)$ [S2, unofficial].
5.  **Calculate Step Size**: Determine the step size $\Delta t$ based on the volume dimensions, ray direction, and a scaling factor $dt_{scale}$ [S2, unofficial]. The base step is derived from the voxel traversal rates:
    $$ \Delta t = dt_{scale} \times \min \left( \frac{1}{|d_x| \cdot V_x}, \frac{1}{|d_y| \cdot V_y}, \frac{1}{|d_z| \cdot V_z} \right) $$
    [S2, unofficial]. Note: In implementation, this is often computed as `1.0 / (vec3(volume_dims) * abs(ray_dir))` [S2, unofficial].
6.  **Generate Jitter Offset**: To reduce aliasing artifacts (specifically "wood grain" patterns), generate a random offset for the starting position within the first voxel [S2, unofficial]. The offset is calculated using a hash function (e.g., `wang_hash`) on the fragment coordinates:
    $$ \text{offset} = \text{wang\_hash}(\text{int}(gl\_FragCoord.x + 640.0 \cdot gl\_FragCoord.y)) $$
    [S2, unofficial].
7.  **Initialize Sample Position**: Set the initial sample position $p$ at the entry point plus the jittered offset:
    $$ p = \mathbf{o} + (t_{entry} + \text{offset} \cdot \Delta t) \cdot \mathbf{d} $$
    [S2, unofficial].
8.  **Marching Loop**: Iterate along the ray from $t_{entry}$ to $t_{exit}$ with step $\Delta t$ [S2, unofficial]. In each iteration:
    a. **Sample Volume Value**: Sample the scalar value $v$ from the volume texture at position $p$ [S2, unofficial].
        *   For 16-bit data: $v = \text{texture}(\text{volume}, p).r / 65536.0$ [S2, unofficial].
        *   For 8-bit/float data: $v = \text{texture}(\text{volume}, p).r$ [S2, unofficial].
    b. **Map to Color**: Sample the colormap texture using the normalized value $v$ to get the transfer function output [S2, unofficial]:
        $$ \text{trans\_sample} = \text{texture}(\text{colormap}, \text{vec2}(v, 0.5)) $$
        [S2, unofficial].
    c. **Combine Color and Opacity**: Construct the sample color $C_{sample}$ and opacity $A_{sample}$ [S2, unofficial]:
        $$ C_{sample} = \text{trans\_sample}.rgb $$
        $$ A_{sample} = v \cdot \text{trans\_sample}.a $$
        [S2, unofficial].
    d. **Apply Opacity Correction**: Correct the sample opacity for the step size to approximate the integral of absorption over the segment [S2, unofficial]:
        $$ A_{corrected} = 1 - (1 - A_{sample})^{dt_{scale}} $$
        [S2, unofficial].
    e. **Front-to-Back Compositing**: Accumulate the color and opacity into the running totals $C$ and $A$ [S2, unofficial]:
        $$ C \leftarrow C + (1.0 - A) \cdot A_{corrected} \cdot C_{sample} $$
        $$ A \leftarrow A + (1.0 - A) \cdot A_{corrected} $$
        [S2, unofficial].
    f. **Advance Position**: Move to the next sample point:
        $$ p \leftarrow p + \mathbf{d} \cdot \Delta t $$
        [S2, unofficial].
    g. **Early Ray Termination (ERT)**: If the accumulated opacity $A \ge 0.95$, break the loop [S2, unofficial].
9.  **Update Controller and View Matrix**: After the marching pass, update the controller and view matrix based on the previous state, applying rescaling if necessary [S1, unofficial].
10. **Draw Frame and Generate Color Maps**: Render the frame around the volume and generate any necessary color maps for the current frame [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __rmul__(self, s): return self.__mul__(s)
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __truediv__(self, s): return Vec3(self.x/s, self.y/s, self.z/s)
    def abs(self): return Vec3(abs(self.x), abs(self.y), abs(self.z))
    def min(self): return min(self.x, self.y, self.z)
    def max(self): return max(self.x, self.y, self.z)

def volume_ray_casting(camera_origin, camera_direction, volume_texture, colormap_texture, volume_dims, box_min, box_max, dt_scale, t_thresh, is_16bit, frag_coord):
    # 1. Intersect ray with bounding box [box_min, box_max]
    t0, t1 = intersect_box(camera_origin, camera_direction, box_min, box_max)
    if t0 is None or t1 is None:
        return Vec3(0.0, 0.0, 0.0), 0.0

    t_entry = max(t0, 0.0)
    t_exit = t1

    # 2. Calculate step size
    dt_vec = Vec3(1.0, 1.0, 1.0) / (volume_dims * camera_direction.abs())
    dt = dt_scale * dt_vec.min()

    # 3. Generate jitter offset
    offset = wang_hash(int(frag_coord.x + 640.0 * frag_coord.y))

    # 4. Initialize position and accumulators
    p = camera_origin + (t_entry + offset * dt) * camera_direction
    acc_color = Vec3(0.0, 0.0, 0.0)
    acc_alpha = 0.0
    t = t_entry + offset * dt

    # 5. Marching loop
    while t < t_exit:
        val_raw = texture(volume_texture, p).r
        val = val_raw / 65536.0 if is_16bit else val_raw

        trans_sample = texture(colormap_texture, (val, 0.5))
        sample_color = trans_sample.rgb
        sample_alpha = val * trans_sample.a

        corrected_alpha = 1.0 - (1.0 - sample_alpha) ** dt_scale

        acc_color += (1.0 - acc_alpha) * corrected_alpha * sample_color
        acc_alpha += (1.0 - acc_alpha) * corrected_alpha

        if acc_alpha >= t_thresh:
            break

        t += dt
        p = camera_origin + t * camera_direction

    return acc_color, acc_alpha

def intersect_box(origin, direction, box_min, box_max):
    t_min = Vec3(-float('inf'), -float('inf'), -float('inf'))
    t_max = Vec3(float('inf'), float('inf'), float('inf'))
    for i, (o, d, bmin, bmax) in enumerate(zip(origin, direction, box_min, box_max)):
        if abs(d) > 1e-8:
            t_min[i] = (bmin - o) / d
            t_max[i] = (bmax - o) / d
        else:
            if o < bmin or o > bmax:
                return None, None
    t0 = t_min.min()
    t1 = t_max.max()
    if t0 > t1:
        return None, None
    return t0, t1

def wang_hash(n):
    n = (n >> 16) ^ n
    n = n * 0x45d9f3b
    n = (n >> 16) ^ n
    return (n & 0x7fffffff) / 2147483647.0
```

### Parameters
*   `dt_scale`: A uniform float parameter controlling the step size multiplier. It scales the base voxel traversal step. Typical value not specified in sources [S2, unofficial].
*   `t_thresh`: Early termination threshold. Default value is 0.95 opacity [S2, unofficial].

### Edge Cases and Pitfalls
*   **Aliasing**: Not jittering the starting position causes "wood grain" aliasing artifacts [S2, unofficial]. However, jittering can cause artifacts on flat surfaces ("with offset is bad for flat surfaces") [S2, unofficial].
*   **Double Launch**: Calculating the front and back plate positions separately may require launching the process twice. It is recommended to calculate the front plate and start marching in the same shader pass to avoid redundant computation [S1, unofficial].
*   **Precision**: Ensure correct normalization of volume texture data (e.g., dividing by 65536.0 for 16-bit data) to prevent incorrect density interpretation [S2, unofficial].
*   **Zero Direction Components**: Ray-box intersection must handle zero components in the direction vector to avoid division by zero; rays parallel to slab faces are handled by checking if the origin lies within the slab bounds [G].

## Subtopics

### [Shadow Occlusion via Occlusion Camera](16371-shadow-occlusion-via-occlusion-camera.md)
This method uses a dedicated child camera (the "Occlusion Camera") to render a depth map from the light's perspective, allowing scene geometry to block volumetric light beams. Unlike standard URP shadows which depend on the light's Shadow Type and global URP shadow settings, this occlusion map operates independently, enabling volumetric shadows even when the light casts no regular geometric shadows.

### [Basic Volumetric Cone Lighting](17756-basic-volumetric-cone-lighting.md)
Basic Volumetric Cone Lighting is a post-processing technique that renders a volumetric light beam shaped like a cone originating from a light position and pointing in a specific direction, using screen-space raymarching. It solves the problem of rendering visible light shafts (god rays) in real-time by accumulating light density along rays cast from the camera into the scene. It is distinguished from sibling methods like [Shadow Occlusion via Occlusion Camera](16371-shadow-occlusion-via-occlusion-camera.md) by its reliance on a single depth buffer for culling rather than a secondary camera pass, and from [Volume Ray Casting with Marching](14353-volume-ray-casting-with-marching.md) by its specific application to spotlight-shaped volumetric effects rather than general volume density integration.

### Neural Asset Shader
A technique to convert a neural radiance field model into efficient GLSL or HLSL shader code, enabling real-time volumetric raycasting that blends with existing engine subsystems [S4, unofficial]. It transpiles the optimized model architecture (grid features + MLPs) into pixel shader code, executes volumetric raycasting in the pixel shader by aggregating sample points to compute the final color, and blends the rendered neural asset result with the background consisting of other mesh- or volume-based objects [S4, unofficial].

### Raymarched Anisotropic Scattering with Soft Shadows
Enhanced raymarching for volumetric media that supports configurable dual-lobe anisotropic scattering, soft screen-space penumbrae, and spatial step jitter [S5, unofficial]. It packs shadow steps and anisotropy values into a single uniform slot for compatibility, applies spatial step jitter during raymarching to reduce aliasing and banding artifacts, modulates density based on height for natural atmospheric effects, generates coherent wisps and axis-weighted dust patterns for visual detail, and calculates soft screen-space penumbrae for shadows cast by volumetric objects [S5, unofficial].

## Operating characteristics
*   **Time Complexity**: Linear with respect to the number of samples along the ray [G].
*   **Memory Complexity**: Depends on the size of the 3D volume texture and the 2D colormap texture [S2, unofficial].
*   **Performance**: Computationally intensive due to many texture samples. ERT reduces average samples for opaque regions [S2, unofficial].
*   **Strengths**: High-quality, physically-based volume rendering with accurate transparency and depth cues. Flexible for any scalar field [S2, unofficial].
*   **Limitations**: Susceptible to aliasing artifacts ("wood grain") if not jittered; jittering causes artifacts on flat surfaces [S2, unofficial].

## Background
The technique is a fundamental method in volume rendering, rooted in the discretization of the Radiative Transfer Equation (RTE) along rays [G]. It is widely used in medical imaging, scientific visualization, and computer graphics for rendering 3D scalar data [S3, unofficial]. Specific implementation details like jittering and early termination are common optimizations to improve visual quality and performance [S2, unofficial].

## Sources
[S1] WebGL for Numerical PDEs (Session 11): Volume Ray Casting, https://www.youtube.com/watch?v=X095f9QzSBo, fetched 2026-10-27 (unofficial)
[S2] johanna-b/VisWeb, https://github.com/johanna-b/VisWeb, fetched 2026-10-27 (unofficial)
[S3] Visualization, https://www.cs.cmu.edu/~jkh/462_s07/24_visualization.pdf, fetched 2026-10-27 (unofficial)
[S4] Neural Assets: Volumetric Object Capture and Rendering for Interactive Environments, https://core.ac.uk/download/552466290.pdf, fetched 2026-10-30 (unofficial)
[S5] Improve volumetric lighting and emissive glow proxies, https://github.com/EVEngine/EVEngine/pull/462, fetched 2026-10-26 (unofficial)
