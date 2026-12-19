# Fullscreen Triangle Rendering

Also called: Fullscreen Quad Geometry, Fullscreen Texture Blit, Post-Process Quad, Screen Quad Texture Display, full-screen quad, gl_VertexID fullscreen quad

## Overview
Fullscreen Triangle Rendering replaces a standard fullscreen quad with a single oversized triangle to cover the screen, avoiding duplicated ray tracing or shading along the diagonal edge [S1, S4, unofficial]. It solves the redundant pixel processing inherent in quad-based rendering, where pixels along the diagonal are shaded twice [S4, unofficial]. This method is slightly more efficient than using two triangles because the rasterizer discards off-screen pixels for free, while a quad requires explicit handling or results in double-shading [S4, unofficial], contrasting with standard screen quad rendering [Screen Quad Rendering](2435-screen-quad-rendering.md) and screen-space blit operations [Screen-space blit / Resample copy](2563-screen-space-blit-resample-copy.md).

## How it works
**Inputs and Outputs:**
*   **Input:** Screen resolution (width, height), camera parameters (position, forward/right/up vectors, field of view), and volume/density function definitions [S4, unofficial].
*   **Output:** A color buffer (framebuffer) containing the rendered image [S4, unofficial].

**Data Structures:**
Two primary approaches exist for defining the geometry:

1.  **Explicit Vertex Buffer (VAO/VBO):**
    *   **Layout:** An array of 6 vertices, each containing 4 floats (x, y, u, v) [S2, unofficial].
    *   **Vertex Data:** `(-1, -1, 0, 0)`, `(1, -1, 1, 0)`, `(1, 1, 1, 1)`, `(-1, -1, 0, 0)`, `(1, 1, 1, 1)`, `(-1, 1, 0, 1)` [S2, unofficial].
    *   **Attributes:** Attribute 0 (Position) at offset 0, size 2, stride $4 \times \text{itemsize}$. Attribute 1 (Texcoord) at offset $2 \times \text{itemsize}$, size 2, stride $4 \times \text{itemsize}$ [S2, unofficial].
    *   **Draw Call:** `GL_TRIANGLE_STRIP` with 4 vertices for a minimal strip, or the full 6-vertex array for two independent triangles [S2, S3, unofficial].

2.  **Procedural Generation via `gl_VertexID`:**
    *   No vertex buffer is required. The vertex shader generates positions based on `gl_VertexID` [S5, unofficial].
    *   **UV Calculation:**
        $$ uv = \text{vec2}((\text{gl\_VertexID} \ll 1) \& 2, \text{gl\_VertexID} \& 2) $$
        [S5, unofficial]
    *   **Clip Space Position:**
        $$ \text{gl\_Position} = \text{vec4}(uv \times 2.0 - 1.0, 0.0, 1.0) $$
        [S5, unofficial]

**Numbered Steps:**
1.  **Setup Geometry:** Create a Vertex Array Object (VAO) and Vertex Buffer Object (VBO) if using explicit vertices. Bind the VBO and upload data with `GL_STATIC_DRAW` [S2, unofficial]. If using procedural generation, skip this step [G].
2.  **Configure Attributes:** Set vertex attribute pointers for position and texture coordinates as defined in the layout section [S2, unofficial].
3.  **Bind Framebuffer:** Bind the default framebuffer (ID 0) or a target render texture. Clear the color buffer [S3, unofficial].
4.  **Bind Shader:** Use a dedicated shader program that accepts screen coordinates or vertex IDs [S3, S5, unofficial].
5.  **Set Uniforms:** Pass necessary uniforms such as screen width, screen height, and camera parameters [S3, S5, unofficial].
6.  **Draw:** Issue a draw call for a triangle strip [S2, S3, unofficial].
7.  **Pixel Shader Execution:** For each pixel covered by the triangle, the shader receives screen coordinates [S4, unofficial]. Construct a ray through the volume using the screen coordinates and camera parameters [S4, S5, unofficial]. Evaluate density functions or perform ray marching along the ray [S4, unofficial]. Output the final color [S5, unofficial].

**Formulas:**
*   **UV to Clip Space:**
    $$ \text{gl\_Position}.xy = uv \times 2.0 - 1.0 $$
    [S5, unofficial]
*   **Ray Construction:**
    $$ uv = (vUv \times 2.0 - 1.0) $$
    $$ uv.x *= \frac{\text{resolution}.x}{\text{resolution}.y} $$
    $$ \text{rayOrigin} = \text{cameraPos} $$
    $$ \text{rayDirection} = \text{normalize}(\text{cameraForward} + \text{FOV\_SCALE} \times (uv.x \times \text{cameraRight} + uv.y \times \text{cameraUp})) $$
    [S5, unofficial]

**Parameters:**
*   **FOV_SCALE:** Field of view scaling factor, dependent on camera FOV [S5, unofficial].
*   **Resolution:** Screen width and height [S3, S5, unofficial].

**Edge Cases and Pitfalls:**
*   **Off-screen Pixels:** The triangle covers more than the screen area. The GPU rasterizer discards these pixels for free, so no explicit culling logic is needed in the shader [S4, unofficial].
*   **Shader Input Types:** Shaders do not support string types. Arbitrary function strings cannot be passed directly; shader code must be generated dynamically in the main application code and compiled at runtime [S4, unofficial].
*   **Diagonal Double-Shading:** Using a standard quad (two triangles) shades pixels along the diagonal twice. The single triangle approach avoids this duplication [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Vertex Shader (Procedural Approach)
def vertex_shader(gl_VertexID):
    # Generate UV coordinates for a fullscreen triangle covering the screen
    uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2)
    # Convert to clip space [-1, 1]
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0)
    # Pass UV to fragment shader
    return uv

# Fragment Shader
def fragment_shader(uv):
    # Aspect-correct UVs to maintain correct field of view
    aspect = screenWidth / screenHeight
    uv_corrected = vec2(uv.x * aspect, uv.y)

    # Construct ray from camera parameters
    ray_origin = camera_position
    ray_direction = normalize(
        camera_forward + 
        fov_scale * (uv_corrected.x * camera_right + uv_corrected.y * camera_up)
    )

    # Evaluate density functions along the ray for each pixel [G]
    # (Ray marching or volume evaluation logic is implementation-specific)
    color = evaluate_volume(ray_origin, ray_direction)

    # Tone mapping and gamma correction [G]
    color = tone_map_aces(color)
    color = pow(color, vec3(1.0 / 2.2))

    return color

# Helper definitions
def evaluate_volume(origin, direction):
    # Volume density evaluation and ray marching [G]
    return vec3(0.0)

def tone_map_aces(color):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return clamp((color * (a * color + b)) / (color * (c * color + d) + e), 0.0, 1.0)
```

## Subtopics

### [Fullscreen Actor Pass](18329-fullscreen-actor-pass.md)
The Fullscreen Actor Pass renders a single selected 3D actor to a fullscreen quad using an internal rendering resolution when single fullscreen actor mode is enabled. It differs from the Multisampled 3-D Actors Pass by rendering only one actor instead of all enabled actors.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of pixels covered by the triangle (approximately screen resolution) [S4, unofficial].
*   **Memory Complexity:** $O(1)$ for geometry storage if using procedural generation; $O(V)$ for explicit vertex buffers where $V$ is the number of vertices (typically 6) [S2, unofficial].
*   **Performance:** Theoretically more optimal than a quad due to reduced pixel shading, but measurable performance differences may be negligible depending on the granularity of the workload and hardware [S1, unofficial].
*   **Strengths:** Avoids diagonal double-shading; simple to implement; leverages standard rasterization pipeline; efficient for post-processing and ray marching [S4, unofficial].
*   **Limitations:** Requires careful handling of aspect ratio in the shader; off-screen pixels are discarded but still processed by the rasterizer (though efficiently) [S4, unofficial].
*   **When to Use:** Real-time graphics, post-processing operations, rendering 3D scenes composed of mathematical functions (e.g., distance fields), and volumetric ray tracing [S4, unofficial].
*   **When Not to Use:** When precise control over quad-based rendering is required, or when using compute shaders for non-pixel-parallel tasks [S4, unofficial].

## Background
The technique is commonly used in real-time graphics for post-processing operations and rendering 3D scenes composed of mathematical functions [S4, unofficial]. It was popularized in the context of ray marching and distance field rendering, notably described in "Rendering Worlds with Two Triangles" by Iñigo Quílez [S4, unofficial]. The specific optimization of using a single triangle to avoid diagonal double-shading has been documented in voxel raytracer development logs [S1, unofficial].

## Sources
[S1] Voxel Raytracer Devlog // My thought repository, https://nelari.us/post/voxel-ray-tracing/, fetched 2026-10-24 (unofficial)
[S2] xwghua/clearvolume-plus, https://github.com/xwghua/clearvolume-plus, fetched 2026-10-26 (unofficial)
[S3] EmaMaker/voxel-engine, https://github.com/EmaMaker/voxel-engine, fetched 2026-10-26 (unofficial)
[S4] How can I use the graphics pipeline to render volumetric data based on a density function?, https://gamedev.stackexchange.com/questions/81241/how-can-i-use-the-graphics-pipeline-to-render-volumetric-data-based-on-a-density, fetched 2026-10-27 (unofficial)
[S5] PIGJET/neon-raymarcher, https://github.com/PIGJET/neon-raymarcher, fetched 2026-10-27 (unofficial)
