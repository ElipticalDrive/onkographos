# Bounding Box Raymarching

Also called: Back-face ray casting, Raycasting via Bounding Box Rendering, Two-pass ray casting, WebGL Two-Pass Volume Ray Casting with Back-Face Culling, PRISM Two-Pass Ray Casting, PRISM ray integration, vtkPRISMVolumeMapper algorithm

## Overview
Bounding Box Raymarching is a GPU-accelerated volume rendering technique that determines ray segment endpoints by rasterizing the back faces of the volume's bounding box into a texture, then performing front-to-back ray marching in a second pass using those endpoints [S1, unofficial][S2][S4, unofficial]. It solves the problem of efficiently identifying which pixels correspond to rays intersecting the volume and correctly defining the ray start and end positions in world or texture space, thereby avoiding the computational waste of marching rays through empty space outside the volume [S1, unofficial][S2][S3, unofficial][S8, unofficial]. It sets itself apart from standard texture slicing by performing integration along rays completely inside a fragment shader rather than in the vertex stage [S9, unofficial], and from [Entry Point Buffer with Back-to-Front Projection](13565-entry-point-buffer-with-back-to-front-projection.md) by explicitly storing the back-face coordinates in a dedicated texture buffer during a pre-pass rather than relying solely on depth buffer comparisons or entry-point buffers [S2][S8, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A 3D volume dataset (stored as a 3D texture or 2D texture atlas), a bounding box geometry (typically a unit cube or axis-aligned box), camera matrices (Model-View-Projection), and rendering parameters (number of steps, transfer function) [S2].
*   **Outputs:** A 2D color buffer containing the rendered volume image with front-to-back compositing [S2][S8, unofficial].

**Data Structures:**
1.  **Bounding Box Geometry:** Defined by 8 vertices and 12 triangles (6 faces) [S5, unofficial]. For a unit cube, vertices are at coordinates $(0,0,0)$ to $(1,1,1)$ [S5, unofficial]. Indices define the triangles in counter-clockwise order [S5, unofficial].
2.  **Back-Face Texture (Exit Points):** A 2D texture (e.g., 512x512 RGBA) attached to a Framebuffer Object (FBO) [S5, unofficial]. It stores the world-space or texture-space coordinates of the back-face intersection points [S1, unofficial][S4, unofficial]. Internal format is often `GL_RGBA16F` or `GL_RGBA` [S5, unofficial].
3.  **Volume Texture:** A 3D texture (`sampler3D`) or a 2D texture atlas acting as a 3D volume [S2][S5, unofficial]. If a 2D atlas is used, it maps 3D coordinates to 2D UVs using tile indices [S2][S5, unofficial].
4.  **Transfer Function:** A 1D texture (`sampler1D`) mapping scalar density values to RGBA color and opacity [S4, unofficial][S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bounding_box_raymarching(back_face_tex, front_face_coords, volume_tex, steps, uOpacityVal, uColorVal, MAX_STEPS=512, resolution=vec2(512, 512)):
    accumulated_color = vec3(0.0)
    accumulated_alpha = 0.0
    current_pos = front_face_coords
    
    # Compute screen coordinates from fragment position (0 to 1)
    screen_coords = vec2(gl_FragCoord.xy) / resolution  # Standard graphics operation [G]
    
    # Retrieve exit point from Pass 1 texture using screen coordinates
    back_pos = back_face_tex.sample(screen_coords).xyz
    
    dir = back_pos - current_pos
    ray_length = length(dir)
    delta = 1.0 / steps
    delta_direction = normalize(dir) * delta
    
    for i in range(MAX_STEPS):
        sample = volume_tex.sample(current_pos)
        sample_alpha = sample.a * uOpacityVal
        sample_rgb = sample.rgb * uColorVal
        
        accumulated_color += (1.0 - accumulated_alpha) * sample_rgb
        accumulated_alpha += sample_alpha
        
        current_pos += delta_direction
        
        if accumulated_alpha >= 1.0 or length(current_pos - front_face_coords) >= ray_length:
            break
            
    return accumulated_color
```

**Numbered Steps:**
1.  **Initialization:** Create a Framebuffer Object (FBO) with a 2D color attachment texture (for back-face coordinates) and a depth buffer [S1, unofficial][S4, unofficial]. Load the volume data into a 3D texture or 2D texture atlas [S1, unofficial][S2][S5, unofficial]. Load the transfer function into a 1D texture [S4, unofficial][S5, unofficial]. Define the bounding box geometry (vertices and indices) [S4, unofficial][S5, unofficial].
2.  **Pass 1: Back-Face Rasterization (Coordinate Generation):** Bind the FBO [S1, unofficial][S4, unofficial]. Enable depth testing and back-face culling [S1, unofficial][S3, unofficial]. Configure culling to discard front-facing polygons (`gl.CULL_FACE` with `gl.FRONT`) so that only the back faces of the bounding box are rendered [S1, unofficial][S3, unofficial][S5, unofficial]. This ensures that for each pixel, we capture the entry point of the ray into the volume (from the camera's perspective, the "back" of the box is the far boundary) [S1, unofficial][S3, unofficial][S8, unofficial]. Render the bounding box geometry. The fragment shader outputs the world-space (or texture-space) coordinates of the back-facing fragments [S1, unofficial][S2][S3, unofficial][S8, unofficial]. Store these coordinates in the FBO's color texture [S1, unofficial][S2][S3, unofficial][S5, unofficial].
3.  **Pass 2: Ray Marching and Compositing:** Bind the default framebuffer (screen) [S1, unofficial][S4, unofficial]. Render the front faces of the bounding box to the screen, which triggers the fragment shader for pixels inside the volume projection [S1, unofficial][S8, unofficial][S9, unofficial].
    *   **Vertex Shader:** Pass the current fragment's world-space (or texture-space) coordinates as a varying attribute [S3, unofficial][S8, unofficial]. This represents the ray origin (entry point) [S3, unofficial][S8, unofficial].
    *   **Fragment Shader:**
        a.  **Retrieve Endpoints:** Sample the back-face texture using the current pixel's screen coordinates (or projected texture coordinates) to get the ray destination (exit point) [S1, unofficial][S2][S5, unofficial][S8, unofficial].
            *   *Formula:* $backPos = texture2D(backFaceTexture, texCoord).xyz$ [S2][S5, unofficial].
            *   *Front Position:* $frontPos = varyingWorldCoords$ [S2][S5, unofficial].
        b.  **Compute Ray Parameters:**
            *   Calculate ray direction: $dir = backPos - frontPos$ [S2][S5, unofficial][S8, unofficial].
            *   Calculate ray length: $rayLength = length(dir)$ [S2][S5, unofficial].
            *   Calculate step size: $delta = 1.0 / steps$ (if using normalized texture space) or $stepSize = rayLength / steps$ [S2][S4, unofficial][S5, unofficial][S8, unofficial].
            *   Calculate direction vector per step: $deltaDirection = normalize(dir) * delta$ [S2][S5, unofficial][S8, unofficial].
        c.  **Initialize Accumulators:**
            *   $accumulatedColor = vec3(0.0)$ [S3, unofficial].
            *   $accumulatedAlpha = 0.0$ [S2].
            *   $currentPosition = frontPos$ [S2][S8, unofficial].
        d.  **Ray Marching Loop:** Iterate for a fixed number of steps ($MAX\_STEPS$) or until the ray exits the volume [S2][S5, unofficial][S8, unofficial].
            *   Sample the volume at $currentPosition$: $dataSample = sampleVolume(currentPosition)$ [S2][S5, unofficial][S8, unofficial].
            *   Extract color and alpha from the sample (using transfer function if necessary) [S2][S5, unofficial][S8, unofficial].
            *   **Front-to-Back Compositing:**
                *   *Standard/Absorption Mode:*
                    $$sample.a = dataSample.a \times uOpacityVal$$
                    $$sample.rgb = dataSample.rgb \times uColorVal$$
                    $$accumulatedColor += (1.0 - accumulatedAlpha) * sample.rgb$$
                    $$accumulatedAlpha += sample.a$$
                *   *MIP Mode:* Track the maximum density value and replace accumulation [S5, unofficial].
            *   **Termination Conditions:** Break if:
                *   $accumulatedAlpha \ge 1.0$ (opaque) [S2][S5, unofficial][S8, unofficial].
                *   $accumulatedLength \ge rayLength$ (reached back face) [S2][S5, unofficial].
                *   $currentPosition$ is outside volume bounds (if not using bounding box endpoints) [S5, unofficial][S8, unofficial].
            *   **Advance Ray:** $currentPosition += deltaDirection$ [S2][S5, unofficial][S8, unofficial].
        e.  **Output:** Write $accumulatedColor$ to the screen [S2][S8, unofficial].

**Formulas:**
*   Ray Direction: $dir = backPos - frontPos$ [S2][S5, unofficial].
*   Step Size (Normalized): $delta = 1.0 / steps$ [S2][S8, unofficial].
*   Step Size (World/Texture Space): $stepSize = length(dir) / steps$ [S4, unofficial][S7].
*   Compositing (Front-to-Back): $C_{out} = C_{in} + (1 - \alpha_{in}) \times C_{sample} \times \alpha_{sample}$ [S2][S8, unofficial].
*   Texture Atlas Mapping (if applicable):
    $$nTiles = dataDims.z$$
    $$tileWidth = 1.0 / nTiles$$
    $$p = pos.y \times tileWidth + pos.x / nTiles$$
    $$q = pos.z$$
    $$sample = texture2D(tex, vec2(p, q))$$ [S2].

**Parameters:**
*   `steps` / `uSteps`: Number of samples per ray [S1, unofficial].
*   `alphaCorrection` / `uOpacityVal`: Opacity multiplier per sample [S3, unofficial].
*   `MAX_STEPS`: Hard limit for loop iterations. Value: 512 [S3, unofficial] or 4095 [S6, unofficial].
*   `g_stepSize`: Fixed step size for marching. Value: 0.001f [S4, unofficial].
*   `volExtentMin` / `volExtentMax`: Volume bounds in texture space [S9, unofficial].
*   `camera`: Camera position in texture space. Calculated as $(worldCameraPosition - volExtentMin) / (volExtentMax - volExtentMin)$ [S9, unofficial].

**Edge Cases and Pitfalls:**
*   **Texture Loading:** If the voxel texture is not loaded before the render pass, the render function may return early [S1, unofficial].
*   **Accumulator Type:** Using `vec4` for `accumulatedColor` and multiplying by `alphaSample` (which includes the alpha channel) causes incorrect blending because the alpha channel is treated as color data. Use `vec3` for color accumulation [S3, unofficial].
*   **Camera Clipping:** If the camera is inside the volume, the near plane can clip the view. Minimize by using a smaller near plane value, but avoid excessive smallness due to floating-point precision artifacts [S3, unofficial].
*   **Warping Artifacts:** If the volume texture wrapping mode is not set correctly (e.g., `GL_CLAMP`), warping artifacts can occur at corners during rotation. A one-pixel empty margin should be present in the volume texture [S9, unofficial].
*   **Matrix Order:** Transformation order must be Identity -> Rotate -> Translate. Applying translation before rotation causes the object to orbit the origin instead of rotating in place [S4, unofficial].
*   **Depth Texture Support:** Requires `WEBGL_depth_texture` extension for some implementations [S1, unofficial].
*   **Ray Direction Logic:** If only the front or back surface is rendered incorrectly, check the ray direction and start point relative to the camera [S2].

## Subtopics

### [Volume Ray Casting with RayData Texture](3077-volume-ray-casting-with-raydata-texture.md)
Precomputes ray entry points and marching distances into a 2D "RayData" texture during a geometry prepass, allowing the fragment shader to sample these values directly rather than recalculating intersections. Chosen when explicit ray segment encoding is needed for early termination or occlusion checks.

### [Multi-pass GPU Ray Casting on Virtual Globe](19573-multi-pass-gpu-ray-casting-on-virtual-globe.md)
Renders 3D volumetric data stored in spherical coordinates onto a virtual globe by transforming bounding box positions to Cartesian space, generating rays in Cartesian coordinates, and sampling the spherical texture front-to-back. Chosen when dealing with irregular spherical coordinate systems that require explicit Cartesian transformation for ray generation and texture sampling.

## Operating characteristics
*   **Time Complexity:** $O(P \times S)$, where $P$ is the number of pixels inside the volume projection and $S$ is the number of steps per ray [G]. The two-pass approach adds a constant overhead for the back-face rasterization [G].
*   **Memory Complexity:** $O(W \times H)$ for the back-face coordinate texture, plus memory for the volume texture and transfer function [G].
*   **Performance:** Performance is heavily dependent on the number of steps and the density of the volume. Early termination (when alpha reaches 1.0) can significantly reduce average step count for opaque volumes [S2][S5, unofficial][S8, unofficial].
*   **Strengths:**
    *   Efficiently culls pixels outside the volume by only rendering the bounding box faces [S1, unofficial][S3, unofficial][S8, unofficial].
    *   Handles zooming and rotation correctly by recalculating ray endpoints per frame [S1, unofficial][S2][S8, unofficial].
    *   Simple implementation using standard GPU rasterization and fragment shaders [S1, unofficial][S4, unofficial][S8, unofficial].
*   **Limitations:**
    *   Fixed step size may lead to aliasing or slow convergence if not adaptive [S4, unofficial][S7].
    *   Requires two render passes, increasing overhead compared to single-pass methods if the volume is small or sparse [S1, unofficial][S2][S8, unofficial].
    *   Precision issues can arise with very small near planes or large view distances [S2][S7].

## Background
Bounding Box Raymarching, also known as back-face ray casting, originated as a method to leverage the GPU's rasterization pipeline for volume rendering, avoiding the need for explicit ray-triangle intersection calculations in shaders [S1, unofficial][S4, unofficial][S8, unofficial]. It was popularized in WebGL implementations for browser-based volume visualization, where hardware acceleration is critical [S1, unofficial][S2][S5, unofficial]. The technique builds on the concept of using the depth buffer and back-face culling to determine ray boundaries, a principle also used in [Entry Point Buffer with Back-to-Front Projection](13565-entry-point-buffer-with-back-to-front-projection.md) [S1, unofficial][S2][S8, unofficial]. It is widely used in educational demos and lightweight web-based medical imaging viewers [S1, unofficial][S2][S3, unofficial][S4, unofficial][S5, unofficial][S8, unofficial].

## Sources
[S1] chloearluck/volume_rendering, https://github.com/chloearluck/volume_rendering, fetched 2026-10-24 (unofficial)
[S2] PRISM: An open source framework for the interactive design of GPU volume rendering shaders., https://doi.org/10.1371/journal.pone.0193636, fetched 2026-10-26
[S3] Volume rendering is more transparent from one direction that another, https://stackoverflow.com/questions/28369626/volume-rendering-is-more-transparent-from-one-direction-that-another, fetched 2026-10-26 (unofficial)
[S4] WebGL for Numerical PDEs (Session 11): Volume Ray Casting, https://www.youtube.com/watch?v=X095f9QzSBo, fetched 2026-10-27 (unofficial)
[S5] Volume_Rendering_Using_GLSL, https://github.com/toolchainX/Volume_Rendering_Using_GLSL, fetched 2026-10-26 (unofficial)
[S6] Volume rendering in WebGL, https://stackoverflow.com/questions/26588568/volume-rendering-in-webgl, fetched 2026-10-27 (unofficial)
[S7] Optimized volume raycasting for graphics-hardware-based cluster systems, https://doi.org/10.2312/EGPGV/EGPGV06/059-066, fetched 2026-10-27
[S8] OKaluza/sharevol, https://github.com/OKaluza/sharevol, fetched 2026-10-27 (unofficial)
[S9] volume renderer - gpu raycast - OpenGL: Advanced Coding, https://community.khronos.org/t/volume-renderer-gpu-raycast/39262, fetched 2026-10-27 (unofficial)
