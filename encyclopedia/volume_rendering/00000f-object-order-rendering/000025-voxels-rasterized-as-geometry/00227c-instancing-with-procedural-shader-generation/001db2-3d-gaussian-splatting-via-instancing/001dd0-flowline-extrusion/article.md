# Flowline Extrusion
## Overview
Flowline Extrusion is a technique to extrude a path of positions into a velocity field by looping over positions, computing velocity vectors, and splatting them using instanced rendering [S1, unofficial]. It converts discrete path points into a continuous volumetric representation of flow, building on [3D Gaussian Splatting via Instancing](1586-3d-gaussian-splatting-via-instancing.md) [G]. It sets itself apart from [Volumetric Spot Noise Rendering](2360-volumetric-spot-noise-rendering.md) by explicitly computing velocity vectors from positional differences rather than procedural noise, and from [Stream Tube Generation](2707-stream-tube-generation.md) by generating a volumetric texture field rather than explicit geometric primitives [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A list of 3D positions (`PointList`) representing a flow path [S1, unofficial].
*   **Output:** A 3D texture (`GL_TEXTURE_3D`) storing the accumulated velocity field [S1, unofficial].

**Data Structures:**
*   **Volume Texture:** A 3D texture of type `GL_RGB16F` with dimensions `width`, `height`, `depth` [S1, unofficial].
    *   Internal format: `GL_RGB16F`.
    *   Base format: `GL_RGB`.
    *   Type: `GL_HALF_FLOAT`.
    *   Wrap modes: `GL_CLAMP_TO_EDGE` for S, T, and R [S1, unofficial].
    *   Filters: `GL_LINEAR` for min and mag [S1, unofficial].
*   **Renderbuffer:** A single renderbuffer attached to `GL_COLOR_ATTACHMENT0` of a framebuffer, linked to the volume texture [S1, unofficial].

**Parameters:**
*   **Blend Function:** `GL_ONE`, `GL_ONE` (additive blending) [S1, unofficial].
*   **Primitive:** `GL_TRIANGLE_STRIP` [S1, unofficial].
*   **Vertices per instance:** 4 [S1, unofficial].
*   **Instance count:** `Size` (depth of the splat) [S1, unofficial].

**Steps:**
1. Initialize the 3D texture and framebuffer as described in the data structures [S1, unofficial].
2. Enable blending and set blend function to `GL_ONE`, `GL_ONE` [S1, unofficial].
3. Iterate through each position `i` in the `PointList` [S1, unofficial].
4. Determine the next position `next` in the path; if `i` is the last element, wrap around to the beginning [S1, unofficial].
5. Compute the velocity vector: $v = \text{next} - i$ [S1, unofficial].
6. Set the shader uniform `Center` to the current position $(x, y, z, 0)$ [S1, unofficial].
7. Set the shader uniform `Color` to the computed velocity vector $v$ [S1, unofficial].
8. Draw the splat using instanced rendering with `GL_TRIANGLE_STRIP`, 4 vertices, and `Size` instances [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard operations replacing OpenGL API calls
def enable_blending(): pass
def set_blend_factors(src, dst): pass
def set_uniform_4f(program, name, x, y, z, w): pass
def set_uniform_3f(program, name, r, g, b): pass
def draw_instanced(primitive_type, first, vertex_count, instance_count): pass

def flowline_extrusion(positions, splat_program, Size):
    enable_blending()
    set_blend_factors(ONE, ONE)
    for i in range(len(positions)):
        next_idx = (i + 1) % len(positions)
        current_pos = positions[i]
        next_pos = positions[next_idx]
        velocity = next_pos - current_pos
        set_uniform_4f(splat_program, "Center", current_pos.x, current_pos.y, current_pos.z, 0.0)
        set_uniform_3f(splat_program, "Color", velocity.x, velocity.y, velocity.z)
        draw_instanced("TRIANGLE_STRIP", first=0, vertex_count=4, instance_count=Size)
```

**Edge Cases and Pitfalls:**
*   **Wrap-around:** The loop must handle the transition from the last point to the first point to maintain continuity if the path is closed [S1, unofficial].
*   **Precision:** Using `GL_HALF_FLOAT` may introduce precision issues for very small or very large velocity vectors [S1, unofficial].
*   **Additive Blending:** Overlapping splats sum their values, which is intended for velocity accumulation but may cause overflow if not clamped or if magnitudes are too high [S1, unofficial].
*   **Distance Field Alternative:** For a true distance field instead of a velocity field, use `GL_MAX` blending and a linear falloff in the fragment shader instead of Gaussian and additive blending [S1, unofficial].

## Subtopics

### [Stream Tube Generation](2707-stream-tube-generation.md)
Stream Tube Generation is a technique for visualizing 3D vector fields by integrating seed points into streamlines and extruding them into volumetric tube geometry. It solves the ambiguity of line position and orientation in still images by inflating thin stream lines with volume, allowing for shading and better spatial perception. It sets itself apart from Flow Volumes by generating explicit geometric primitives (triangles) rather than volume textures, and from [Fabric Tube Rendering](10641-fabric-tube-rendering.md) by constructing actual 3D mesh geometry rather than relying on image-space post-processing.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Efficiently generates a continuous velocity field from discrete path data using GPU instancing [S1, unofficial].
*   **Limitations:** Relies on additive blending which may lead to accumulation artifacts; precision depends on the texture format [S1, unofficial].
*   **When to use:** When visualizing flow fields as volumetric data is required, and the path is known [G].
*   **When not to use:** When explicit geometric tubes are preferred over volumetric textures, or when a distance field is needed instead of a vector field [S1, unofficial].

## Background
Flowline Extrusion is described in the context of volumetric splatting techniques, specifically for generating velocity fields from path data [S1, unofficial]. It is part of the broader family of techniques that use instanced rendering to generate volumetric data, building on the principles of 3D Gaussian Splatting via Instancing [G].

## Sources
[S1] Volumetric Splatting at The Little Grasshopper, https://prideout.net/blog/old/blog/index.html%40p%3D60.html, fetched 2026-10-28 (unofficial)
