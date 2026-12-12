# Back-face rasterized volume rendering

Also called: Back-Face Entry Point Method, Backface Rendering for Ray Casting, Backface Culling for Ray Casting Entry Points, Two-Pass Ray Setup, Two-Pass WebGL Volume Ray Casting, Two-Pass Volume Ray Casting with Back-Face Coordinate Buffer

## Overview
Back-face rasterized volume rendering is a GPU-accelerated technique that determines ray entry and exit points by rasterizing the back face of the volume's bounding box into a texture in a first pass, followed by rasterizing the front face and performing front-to-back ray marching in a fragment shader in a second pass [S2, S7, S8, unofficial]. It solves the problem of efficiently identifying which pixels correspond to rays intersecting the volume and correctly defining the ray start and end positions in world or texture space, thereby avoiding the computational waste of marching rays through empty space outside the volume [S1, unofficial][S2, unofficial][S3, unofficial][S8, unofficial]. It sets itself apart from standard texture slicing by performing integration along rays completely inside a fragment shader rather than in the vertex stage, and from [Entry Point Buffer with Back-to-Front Projection](13565-entry-point-buffer-with-back-to-front-projection.md) by explicitly storing the back-face coordinates in a dedicated texture buffer during a pre-pass rather than relying solely on depth buffer comparisons or entry-point buffers [S1, unofficial][S2, unofficial][S6, unofficial][S8, unofficial].

## How it works
The method uses a two-pass rendering pipeline to compute ray boundaries and perform volume integration [S7, unofficial].

**Inputs and Outputs:**
*   **Inputs:** 3D volume texture (`sampler3D`) or 2D texture array of slices (`sampler2DArray`), transfer function texture (`sampler1D` or `sampler2D`), camera view/projection matrices, bounding box geometry (unit cube or scaled), number of steps (`uSteps`), minimum/maximum volume value thresholds, and alpha correction scalar [S2, S3, S4, S7, unofficial].
*   **Outputs:** Final color and opacity per pixel in the default framebuffer [S2, S7, unofficial].

**Data Structures:**
1.  **Bounding Box Geometry:** A cube defined by 8 vertices in object coordinates (typically $[0,1]^3$) and 36 indices defining 12 triangles [S6, S7, unofficial].
2.  **Back-Face Coordinate Texture (`uBackCoord` or `g_bfTexObj`):** A 2D texture (e.g., `GL_RGBA16F`) with resolution matching the viewport (width $W$, height $H$). It stores the vertex position of the back-face intersection for each pixel, typically in object coordinates or transformed world/texture space depending on the vertex shader implementation [S2, S7, unofficial].
3.  **Volume Texture:** A 3D texture storing scalar field data, or a 2D texture array containing pre-packaged volume slices [S2, S4, S7, S8, unofficial].
4.  **Transfer Function:** A 1D or 2D texture mapping scaled scalar values to RGBA color and opacity [S3, S7, S8, unofficial].

**Numbered Steps:**

1.  **Pass 1: Back-Face Coordinate Buffer Setup**
    1.  Create a Framebuffer Object (FBO) attached to a 2D texture (`g_bfTexObj`) with format `GL_RGBA16F` and a depth renderbuffer [S7, unofficial].
    2.  Bind the FBO.
    3.  Enable face culling and set `glCullFace` to `GL_FRONT` to render only the back faces of the bounding box [S2, S7, unofficial].
    4.  Draw the volume bounding box using a vertex shader that transforms vertices to clip space and a fragment shader that outputs the vertex position as color into the 2D texture [S2, S7, unofficial].
    5.  Unbind the FBO.

2.  **Pass 2: Ray Casting and Compositing**
    1.  Bind the default framebuffer.
    2.  Bind the texture from Pass 1 (`uBackCoord`) as a uniform sampler in the ray-casting shader [S2, S7, unofficial].
    3.  Enable face culling and set `glCullFace` to `GL_BACK` to render only the front faces of the bounding box [S2, S7, unofficial].
    4.  Draw the volume bounding box (or a full-screen quad) using the ray-casting vertex/fragment shaders [S2, S7, unofficial].
        *   *Vertex Shader:* Outputs the front-face position (entry point) as a varying color or coordinate [S2, S4, unofficial].
        *   *Fragment Shader:*
            1.  Retrieve the back-face coordinate (exit point) by sampling `uBackCoord` at the current fragment's normalized texture coordinates (e.g., `gl_FragCoord.st / u_Resolution`) [S7, S4, unofficial].
            2.  Retrieve the front-face coordinate (entry point) from the vertex shader output [S2, S4, S8, unofficial].
            3.  Calculate ray direction: $\vec{d} = \vec{P}_{back} - \vec{P}_{front}$ [S2, S4, S8, unofficial].
            4.  Calculate ray length: $L = \|\vec{d}\|$ [S8, unofficial].
            5.  If $L \approx 0$ (ray misses or is tangent), discard the fragment [S7, unofficial].
            6.  Normalize direction: $\vec{v} = \vec{d} / L$ [S2, S8, unofficial].
            7.  Initialize accumulated color $C_{acc} = (0,0,0,0)$ and accumulated alpha $\alpha_{acc} = 0$ [S2, S4, S8, unofficial].
            8.  Initialize current position $\vec{p} = \vec{P}_{front}$ [S2, S4, S8, unofficial].
            9.  Calculate step vector: $\Delta \vec{p} = \vec{v} / N$ where $N$ is `uSteps` [S2, S8, unofficial]. Alternatively, calculate step size based on voxel dimensions to ensure at least one sample per voxel [S3, unofficial].
            10. **Marching Loop:** For $i$ from 0 to $N$:
                a.  Sample volume value $V$ at $\vec{p}$ using 3D interpolation or slice-array mapping [S2, S7, S8, unofficial].
                b.  Apply transfer function to get color $C_{sample}$ and opacity $\alpha_{sample}$ [S2, S7, S8, unofficial].
                c.  If $\alpha_{sample} > 0$:
                    *   Update accumulated color: $C_{acc} = C_{acc} + (1 - \alpha_{acc}) \cdot \alpha_{sample} \cdot C_{sample}$ [S2, unofficial][S5][S8, unofficial].
                    *   Update accumulated alpha: $\alpha_{acc} = \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha_{sample}$ [S2, unofficial][S5][S8, unofficial].
                d.  Advance position: $\vec{p} = \vec{p} + \Delta \vec{p}$ [S2, S7, S8, unofficial].
                e.  **Termination:** Break if $\alpha_{acc} \ge 1.0$ (Early Ray Termination) or if the accumulated length exceeds $L$ (or a heuristic like $1.8 \cdot L$) [S2, S7, S8, unofficial].
            11. Output final color $C_{acc}$ and alpha $\alpha_{acc}$ [S2, S7, unofficial].

**Formulas:**
*   Ray Direction: $\vec{d} = \vec{P}_{back} - \vec{P}_{front}$ [S2, S4, S8, unofficial].
*   Normalized Direction: $\vec{v} = \frac{\vec{d}}{\|\vec{d}\|}$ [S2, S8, unofficial].
*   Step Vector: $\Delta \vec{p} = \frac{\vec{v}}{N}$ [S2, S8, unofficial].
*   Front-to-Back Compositing:
    $$C_{acc} = C_{acc} + (1 - \alpha_{acc}) \cdot \alpha_{sample} \cdot C_{sample}$$ [S2, unofficial][S5][S8, unofficial]
    $$\alpha_{acc} = \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha_{sample}$$ [S2, unofficial][S5][S8, unofficial]
*   Number of Steps: $N = \frac{\|\vec{P}_{back} - \vec{P}_{front}\|}{\text{step\_size}}$ [S5].

**Parameters:**
*   `uSteps`: Number of sampling steps along the ray. Typical values: 256, 320, 512 [S2, S4, S8, unofficial].
*   `alpha_correction`: Scalar multiplier for alpha values. Typical value: 0.15 [S4, unofficial].
*   `u_AlphaCorrection`: Scalar multiplier for alpha. Typical value: 0.5 [S8, unofficial].
*   `threshold`: Minimum sample value to contribute. Typical value: 0.5 [S4, unofficial].
*   `min_value`/`max_value`: Range for scaling sample values to $[0,1]$ [S4, unofficial].
*   `channel_multiplier`: Vector selecting color channel (e.g., `vec3(1,0,0)` for red) [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision/Interpolation Error:** Points along the ray may not align with texel centers, requiring 3D interpolation to avoid artifacts [S4, unofficial].
*   **Zero Ray Length:** If the entry point equals the exit point (ray misses or is tangent), the ray length is zero. The shader must discard the fragment to avoid division by zero [S7, unofficial].
*   **Loop Termination Mismatch:** Using a constant `MAX_STEPS` in the loop condition while calculating step size based on `uSteps` can lead to mismatches if the constants differ [S8, unofficial].
*   **Zooming Issues:** Rendering only front faces causes clipping when the user zooms in, as front faces project behind the camera. Rendering back faces avoids this [S3, unofficial].
*   **Boundary Checks:** The loop must break if the current position goes outside the volume bounds $[0,1]$ to prevent out-of-bounds texture access [S2, unofficial].

## Subtopics

### [Bounding Box Raymarching](2071-bounding-box-raymarching.md)
Bounding Box Raymarching is a GPU-accelerated volume rendering technique that determines ray segment endpoints by rasterizing the back faces of the volume's bounding box into a texture, then performing front-to-back ray marching in a second pass using those endpoints. It solves the problem of efficiently identifying which pixels correspond to rays intersecting the volume and correctly defining the ray start and end positions in world or texture space, thereby avoiding the computational waste of marching rays through empty space outside the volume. It sets itself apart from standard texture slicing by performing integration along rays completely inside a fragment shader rather than in the vertex stage, and from [Entry Point Buffer with Back-to-Front Projection](13565-entry-point-buffer-with-back-to-front-projection.md) by explicitly storing the back-face coordinates in a dedicated texture buffer during a pre-pass rather than relying solely on depth buffer comparisons or entry-point buffers.

### [Entry Point Buffer with Back-to-Front Projection](13565-entry-point-buffer-with-back-to-front-projection.md)
This method determines the first intersection of each viewing ray with the visible volume to skip transparent data during raycasting. It establishes an entry point buffer storing depth values and block indices, populated by projecting non-transparent blocks back-to-front. It sets itself apart from standard bounding box raymarching by using block-level visibility culling and hidden surface removal to initialize rays precisely at the volume surface rather than the bounding box.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** $O(W \cdot H)$ for the back-face coordinate texture (and optionally front-face texture). $O(V)$ for the volume data [S7, S8, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Efficiently culls pixels outside the volume [S3, unofficial]. Avoids explicit ray-box intersection math in the fragment shader by leveraging rasterization [S4, S6, S7, unofficial].
*   **Limitations:** Requires two render passes and additional texture memory for coordinate buffers [S7, S8, unofficial]. Fixed step size may lead to aliasing or inconsistent sampling density across different viewing angles [S4, unofficial][S5]. Not suitable for adaptive step sizes or complex traversal algorithms like SVO without modification [S1, unofficial].
*   **When to use:** Real-time volume rendering on GPUs with limited shader complexity support (e.g., older WebGL/OpenGL versions) or when simple bounding box culling is sufficient [S1, unofficial].
*   **When not to use:** When high-quality adaptive sampling is required, or when the volume has complex internal structures that benefit from traversal algorithms like SVO [S1, unofficial].

## Background
The method originated as a practical approach for implementing volume ray casting on early programmable GPUs (Shader Model 2.0/3.0 era) where explicit ray-box intersection was computationally expensive or unsupported [S1, unofficial]. It leverages the graphics pipeline's rasterization hardware to determine ray bounds, a technique popularized in WebGL tutorials and educational resources for volume rendering [S3, S4, unofficial]. It is often cited in the context of direct volume rendering (DVR) implementations that prioritize simplicity and compatibility over advanced traversal optimizations [S1, unofficial].

## Sources
[S1] Any fast voxel rendering algorithms? - GameDev.net, https://gamedev.net/forums/topic/597410-any-fast-voxel-rendering-algorithms/4785388/, fetched 2026-10-26 (unofficial)
[S2] levl-dev/VolumeRayCasting_0, https://github.com/levl-dev/VolumeRayCasting_0, fetched 2026-10-26 (unofficial)
[S3] Volume Rendering with WebGL, https://www.willusher.io/webgl/2019/01/13/volume-rendering-with-webgl, fetched 2026-10-26 (unofficial)
[S4] WebGL for Numerical PDEs (Session 11): Volume Ray Casting, https://www.youtube.com/watch?v=X095f9QzSBo, fetched 2026-10-27 (unofficial)
[S5] Real-Time Isosurface Extraction Using the GPU Programmable Geometry Pipeline, https://doi.org/10.1145/1281500.1361219, fetched 2026-11-03
[S6] fargiolas/qvrc, https://github.com/fargiolas/qvrc, fetched 2026-10-26 (unofficial)
[S7] thePZH/VolumeRendering-OpenGL, https://github.com/thePZH/VolumeRendering-OpenGL, fetched 2026-10-26 (unofficial)
[S8] yngve-sk/Volume-Rendering-WebGL, https://github.com/yngve-sk/Volume-Rendering-WebGL, fetched 2026-10-27 (unofficial)
[S9] GPU-accelerated single-pass volumetric raycasting in Qt ..., https://martinopilia.com/posts/2018/09/17/volume-raycasting.html, fetched 2026-10-27 (unofficial)
[S10] Volume Rendering, https://docslib.org/doc/4315965/volume-rendering, fetched 2026-10-28 (unofficial)
