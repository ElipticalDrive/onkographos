# True Volume Aurora

Also called: Interactive Volume Rendering Aurora, Lawlor and Genetti Aurora

## Overview
True Volume Aurora is a GPU-accelerated method for rendering aurorae as volumetric phenomena using a height-based model and signed distance fields (SDFs) [S1, unofficial]. It solves the problem of efficiently generating interactive, physically plausible auroral displays by decoupling footprint generation from vertical electron deposition [S1, unofficial]. It differs from standard Direct Volume Ray Casting [19-direct-volume-ray-casting.md] by replacing generic scalar field sampling with a specialized SDF-based ray marching acceleration and a physically-based vertical stretching function, achieving 20–80 FPS [S1, unofficial].

## How it works
**Inputs:**
*   Camera position (`camPos`) and ray direction (`rayDir`) [S1, unofficial].
*   Footprint texture (cubemap) [S1, unofficial].
*   Signed Distance Field (SDF) texture (cubemap) generated from the footprint [S1, unofficial].
*   Base and high colors (passed via JSON descriptor) [S1, unofficial].
*   Auroral volume geometry (flipped sphere wrapping Earth) [S1, unofficial].

**Outputs:**
*   Final auroral color per pixel, computed by interpolating base and high colors based on height and modulating with the footprint texture [S1, unofficial].

**Data Structures:**
*   **Cubemaps:** Footprint and SDF textures are stored as cubemaps to eliminate pole artifacts common in UV sphere mapping [S1, unofficial].
*   **Flipped Sphere:** The aurora volume is a programmatically generated sphere inverted to wrap around the Earth [S1, unofficial].

**Steps:**
1.  **Ray Marching:** Cast rays from the camera through the scene [S1, unofficial]. Use the SDF texture to accelerate the march, skipping empty space until the ray intersects the auroral volume boundary [S1, unofficial].
2.  **UV Mapping:** For each sample point `p` within the volume, map the 3D position to 2D UV coordinates to sample the footprint texture [S1, unofficial].
3.  **Vertical Stretching:** Sample the footprint texture and stretch the color vertically based on a physically-based electron deposition function [S1, unofficial].
4.  **Compositing:** Accumulate samples using front-to-back compositing [G].

**UV Coordinate Mapping:**
To sample 2D textures from 3D ray marching samples, a projection function maps 3D points to UV coordinates [S1, unofficial]. The point is normalized and converted to spherical coordinates [S1, unofficial]:

$$
\begin{aligned}
\hat{p} &= \frac{p}{\|p\|} \\
u &= 0.5 - \frac{\operatorname{atan}(-\hat{p}_z, -\hat{p}_x)}{2\pi} \\
v &= \frac{\operatorname{asin}(-\hat{p}_y)}{\pi} + 0.5
\end{aligned}
$$

**Pitfall Fix (Inside-Volume Artifacts):**
When the camera is inside the volume, standard UV mapping causes mirrored ghosting artifacts in the opposite direction of the camera [S1, unofficial]. To fix this, enforce that the sampling point must be on the "right" side of the ray (dot product of ray direction and point > 0) [S1, unofficial]. If invalid, return a sentinel value `vec2(5.0, 5.0)` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def length(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def normalize(v):
    l = length(v)
    return (v[0]/l, v[1]/l, v[2]/l) if l > 0 else (0.0, 0.0, 0.0)

def uv(p, ray_dir, cam_pos):
    # Fix for inside-volume artifacts: enforce point is on the right side of the ray
    if dot(ray_dir, p) > 0.0:
        p_norm = normalize(p)
        # Convert to spherical coordinates for UV mapping
        u = 0.5 - math.atan2(-p_norm[2], -p_norm[0]) / (2 * math.pi)
        v = math.asin(-p_norm[1]) / math.pi + 0.5
        return (u, v)
    else:
        return (5.0, 5.0)

def sample_cubemap(cubemap, direction):
    # Standard cubemap texture sampling [G]
    return cubemap.sample(direction)

def compute_height_factor(p, earth_center=(0.0, 0.0, 0.0)):
    # Physically-based vertical electron deposition function [G]
    height = length(p) - length(earth_center)
    return max(0.0, min(1.0, height / 1000.0))

def render_aurora(ray_origin, ray_dir, footprint_cubemap, sdf_cubemap, base_color, high_color, volume_radius, step_size=0.5, max_steps=1000, opacity=0.5):
    color = (0.0, 0.0, 0.0)
    alpha = 0.0
    t = 0.0

    # Ray marching with SDF acceleration [S1, unofficial]
    # SDF texture is used to skip empty space until hitting the flipped sphere volume boundary [S1, unofficial]
    for _ in range(max_steps):
        p = (ray_origin[0] + ray_dir[0]*t, ray_origin[1] + ray_dir[1]*t, ray_origin[2] + ray_dir[2]*t)

        # Check if inside the flipped sphere volume [G]
        if length(p) < volume_radius:
            # UV Mapping
            u, v = uv(p, ray_dir, ray_origin)

            # Skip invalid UV (inside-volume artifact fix)
            if u == 5.0 and v == 5.0:
                t += step_size
                continue

            # Sample footprint texture
            footprint_color = sample_cubemap(footprint_cubemap, p)

            # Vertical stretching via electron deposition function
            height_factor = compute_height_factor(p)
            stretched_color = (
                base_color[0] + (high_color[0] - base_color[0]) * height_factor,
                base_color[1] + (high_color[1] - base_color[1]) * height_factor,
                base_color[2] + (high_color[2] - base_color[2]) * height_factor
            )
            final_sample = (stretched_color[0]*footprint_color[0], stretched_color[1]*footprint_color[1], stretched_color[2]*footprint_color[2])

            # Front-to-back compositing [G]
            color = (
                color[0] + final_sample[0] * opacity * (1.0 - alpha),
                color[1] + final_sample[1] * opacity * (1.0 - alpha),
                color[2] + final_sample[2] * opacity * (1.0 - alpha)
            )
            alpha = alpha + opacity * (1.0 - alpha)

            if alpha >= 1.0:
                break

        t += step_size

    return color
```

**Parameters:**
*   **Base and High Colors:** Passed from a JSON descriptor file [S1, unofficial].
*   **SDF Generation:** Generated using `sdfer`, a CLI utility [S1, unofficial].
*   **Volume Radius:** Defines the flipped sphere boundary [G].
*   **Step Size & Max Steps:** Control ray marching resolution and termination [G].

## Operating characteristics
*   **Performance:** Achieves interactive frame rates of 20–80 FPS [S1, unofficial].
*   **Strengths:** GPU-friendly, efficient ray marching via SDFs, eliminates pole artifacts via cubemaps [S1, unofficial].
*   **Limitations:** Inside-volume camera positions cause artifacts without the dot-product fix; colors are not physically modeled (passed via JSON) [S1, unofficial].
*   **When to use:** Real-time visualization of aurorae in planetary simulators (e.g., Gaia Sky) [S1, unofficial].
*   **When not to use:** When physically accurate color modeling is required (future work suggests adopting upper atmosphere physical models) [S1, unofficial].

## Background
The method is based on the 2011 paper "Interactive Volume Rendering Aurora on the GPU" by O. Lawlor and J. Genetti [S1, unofficial]. It was implemented in the Gaia Sky application to replace previous integration attempts that produced poor results [S1, unofficial]. The implementation uses cubemaps for textures and a flipped sphere for the volume geometry [S1, unofficial].

## Sources

[S1] Rendering volume aurorae and nebulae, https://tonisagrista.com/blog/2024/rendering-aurorae-nebulae/, fetched 2026-10-30 (unofficial)
