# Image-space Volume Ray Marching

Also called: Image-space volume rendering, Post-processing Volume Rendering, Screen-space Volume Rendering

## Overview
Image-space Volume Ray Marching renders 3D volumetric data (such as nebulae or aurorae) by executing a fragment shader for every pixel on a full-screen quad, rather than using an in-scene geometric primitive like a box to encapsulate the volume [S1, unofficial]. This approach treats the volume as a post-processing effect that interacts with the existing frame buffer and depth buffer [S1, unofficial]. It differs from its parent method by using a full-screen quad instead of an in-scene model to encapsulate the volume [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** The current scene frame buffer (color), the current depth buffer, additional textures (e.g., noise textures), and uniform variables for camera position, object position, and orientation [S1, unofficial].
*   **Outputs:** The final composited color for each pixel, blending the volumetric contribution with the background scene [S1, unofficial].

**Data Structures:**
*   **Ray:** Defined by origin (camera position) and direction (computed per-pixel).
*   **Bounding Volume:** Typically a sphere defined by center and radius [S1, unofficial].
*   **Depth Buffer:** A 2D texture sampled to recover the depth for the current fragment [S1, unofficial].

**Steps:**

1.  **Setup:**
    *   Compute the ray origin as the camera position [S1, unofficial].
    *   Compute the ray direction for the current fragment by mapping screen coordinates to a view-space direction, accounting for the camera's projection matrix and the object's position in the world [S1, unofficial].
    *   Recover the depth of the existing scene geometry at the current pixel from the depth buffer texture [S1, unofficial].

2.  **Intersection Check:**
    *   Perform a ray-sphere intersection test between the computed ray and the volume's bounding sphere [S1, unofficial].
    *   The function returns the near and far intersection distances if a hit occurs, or indicates no intersection if the ray misses the sphere [S1, unofficial].
    *   If no intersection, the ray misses the volume, and the shader outputs the background color from the frame buffer [S1, unofficial].

3.  **Main Loop (Ray Marching):**
    *   Loop over a maximum number of iterations [S1, unofficial].
    *   Advance position through the ray by a given step distance [S1, unofficial].
    *   At each step, compute the world position and sample the volume density [S1, unofficial].
    *   Accumulate density at every step [S1, unofficial].
    *   Compute the color contribution based on density and lighting [S1, unofficial].
    *   Apply front-to-back compositing [G]:
        $$ \alpha_{new} = \alpha_{acc} + (1 - \alpha_{acc}) \cdot (1 - e^{-\rho \cdot \Delta t}) $$
        $$ C_{new} = C_{acc} + C_{step} \cdot (1 - \alpha_{acc}) $$
        $$ \alpha_{acc} = \alpha_{new} $$
        $$ C_{acc} = C_{new} $$
    *   [G] If $\alpha_{acc}$ exceeds a threshold (e.g., 0.99), break the loop to save computation [G].

4.  **Blending:**
    *   Blend the accumulated volumetric color $C_{acc}$ and opacity $\alpha_{acc}$ with the background color $C_{bg}$ retrieved from the frame buffer [S1, unofficial].
    *   Standard alpha blending is used:
        $$ C_{final} = C_{acc} + C_{bg} \cdot (1 - \alpha_{acc}) $$
    *   Additive blending is also supported for specific effects (e.g., emissive nebulae) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def add(a, b):
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])

def scale(a, s):
    return (a[0]*s, a[1]*s, a[2]*s)

def ray_sphere_intersect(origin, direction, sphere_center, radius):
    oc = (origin[0]-sphere_center[0], origin[1]-sphere_center[1], origin[2]-sphere_center[2])
    a = dot(direction, direction)
    half_b = dot(oc, direction)
    c = dot(oc, oc) - radius*radius
    disc = half_b*half_b - a*c
    if disc < 0:
        return False, 0.0, 0.0
    sqrt_disc = math.sqrt(disc)
    t1 = (-half_b - sqrt_disc) / a
    t2 = (-half_b + sqrt_disc) / a
    if t1 > t2:
        t1, t2 = t2, t1
    if t2 < 0:
        return False, 0.0, 0.0
    if t1 < 0:
        t1 = t2
    if t1 < 0:
        return False, 0.0, 0.0
    return True, t1, t2

def sample_3d_noise(pos):
    # Standard 3D noise evaluation at pos [G]
    return 0.5

def compute_volume_color(pos, density):
    # Simplified emissive color based on density [G]
    return (density, density, density, 1.0)

def compute_ray_direction_for_pixel(screen_uv, camera_pos, object_pos):
    # Standard perspective projection direction calculation [G]
    return (0.0, 0.0, 1.0)

def sample_depth_buffer(screen_uv):
    # Standard depth buffer sampling at screen_uv [G]
    return 0.0

def sample_frame_buffer(screen_uv):
    # Standard frame buffer sampling at screen_uv [G]
    return (0.0, 0.0, 0.0, 1.0)

def image_space_volume_ray_marching(camera_pos, object_pos, object_radius,
                                    depth_buffer, frame_buffer, noise_texture,
                                    step_size, max_steps, screen_uv):
    # 1. Setup
    ray_origin = camera_pos
    ray_direction = compute_ray_direction_for_pixel(screen_uv, camera_pos, object_pos)
    scene_depth = sample_depth_buffer(screen_uv)

    # 2. Intersection Check
    hit, t_near, t_far = ray_sphere_intersect(ray_origin, ray_direction, object_pos, object_radius)
    if not hit:
        return sample_frame_buffer(screen_uv)

    # 3. Main Loop
    acc_color = (0.0, 0.0, 0.0, 0.0)
    acc_alpha = 0.0
    t = t_near
    for i in range(max_steps):
        if t > t_far:
            break
        pos = add(ray_origin, scale(ray_direction, t))
        density = sample_3d_noise(pos)
        alpha_step = 1.0 - math.exp(-density * step_size)
        step_color = compute_volume_color(pos, density)
        acc_color = (
            acc_color[0] + step_color[0] * (1.0 - acc_alpha),
            acc_color[1] + step_color[1] * (1.0 - acc_alpha),
            acc_color[2] + step_color[2] * (1.0 - acc_alpha),
            acc_color[3]
        )
        acc_alpha = acc_alpha + alpha_step * (1.0 - acc_alpha)
        if acc_alpha >= 0.99:
            break
        t += step_size

    # 4. Blending
    bg_color = sample_frame_buffer(screen_uv)
    final_color = (
        acc_color[0] + bg_color[0] * (1.0 - acc_alpha),
        acc_color[1] + bg_color[1] * (1.0 - acc_alpha),
        acc_color[2] + bg_color[2] * (1.0 - acc_alpha),
        acc_color[3]
    )
    return final_color
```

**Parameters:**
*   `step_size`: Distance between samples. Not given in the sources.
*   `max_steps`: Maximum number of iterations. Not given in the sources.
*   `object_radius`: Radius of the bounding sphere. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Grounding:** The model must be correctly grounded in the 3D world. Since rendering occurs on a flat 2D canvas, incorrect coordinate system selection or ray direction construction will result in the volume appearing detached or misaligned [S1, unofficial].
*   **Depth Buffer Interaction:** The volume must be occluded by closer objects, and opaque parts of the volume must occlude further scene parts. This is handled by sampling the depth buffer at every pixel to determine visibility against existing geometry [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Simple implementation as a post-processing pass; no need for explicit bounding box geometry; easy integration with existing rendering pipelines [S1, unofficial].
*   **Limitations:** Limited to screen-space volumes; cannot render volumes outside the current view frustum; performance depends heavily on resolution and step count [S1, unofficial].
*   **When to use:** Ideal for atmospheric effects, nebulae, and aurorae that are viewed from a fixed camera perspective and do not require complex geometric occlusion beyond standard depth testing [S1, unofficial].

## Background
This technique was popularized in the context of space simulation software, specifically for rendering nebulae and aurorae in Gaia Sky [S1, unofficial]. It draws inspiration from shader-based ray marching examples found on platforms like Shadertoy, such as "Dusty Nebula 4" and "Supernova Remnant" by Duke [S1, unofficial]. The method addresses the challenge of rendering large-scale volumetric phenomena without the overhead of in-scene geometry encapsulation [S1, unofficial].

## Sources
[S1] Rendering volume aurorae and nebulae, https://tonisagrista.com/blog/2024/rendering-aurorae-nebulae/, fetched 2026-10-30 (unofficial)
