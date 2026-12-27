# Two-Pass Ray Marching Volume Rendering

Also called: INTMeshVolumeRendering, Multi-pass Raycasting with OpenGL FBOs, Multi-pass raycasting - OpenGL, Two-Pass Raycasting

## Overview
Two-Pass Ray Marching Volume Rendering is a GPU-based direct volume rendering technique that decouples the determination of ray entry and exit points from the actual volume integration (ray marching) [S1, unofficial][S2, unofficial]. It solves the problem of efficiently computing ray-volume intersections without requiring complex ray-triangle intersection logic in the main rendering pass by rasterizing the volume's bounding box faces into offscreen textures [S3, unofficial]. Unlike single-pass raycasting, which must compute intersections within the fragment shader, this method uses hardware rasterization for boundary detection, reducing fragment shader complexity at the cost of an additional render pass and texture memory overhead [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D volume dataset (scalar field), camera parameters (position, orientation, projection), volume bounding box dimensions, number of marching steps, and a transfer function mapping scalar values to RGBA [S1, unofficial][S2, unofficial].
*   **Outputs:** 2D image with accumulated color and opacity.

**Data Structures:**
1.  **Bounding Box Geometry:** A box geometry defined by dimensions passed as a `THREE.Vector3` (e.g., `size.x, size.y, size.z`) or explicit min/max coordinates (`boxMin`, `boxMax`) [S2, unofficial][S3, unofficial].
2.  **Offscreen Render Targets (FBOs):** Two 2D textures (`FrontfaceTexture`, `BackfaceTexture`) storing the 3D world coordinates of the ray entry and exit points for each screen pixel [S3, unofficial].
    *   **Format:** `GL_RGBA16F_ARB` in OpenGL implementations [S3, unofficial] or `FloatType` with `RGBAFormat` in WebGL [S2, unofficial].
    *   **Dimensions:** Match the screen resolution (`window.innerWidth` × `window.innerHeight`) [S2, unofficial].
    *   **Wrapping/Filtering:** `ClampToEdgeWrapping`, `LinearFilter` [S2, unofficial].
3.  **Volume Data Texture:** A 3D texture (`volumeTex`) storing the scalar field [S1, unofficial].
    *   **Format:** `RedFormat` or `AlphaFormat` with `FloatType` [S1, unofficial][S2, unofficial].
    *   **Layout:** If the data length does not fit a rectangular texture, it is padded with zeros to the next rectangular dimension [S2, unofficial].
4.  **Transfer Function Texture:** A 1D texture (`transferFuncTex`) mapping scalar values to RGBA [S1, unofficial].
    *   **Size:** $8 \times 256$ pixels [S2, unofficial].
    *   **Format:** `RGBAFormat` [S2, unofficial].
    *   **Content:** Linear gradient where the x-axis represents the normalized scalar value and the single row stores the interpolated color and opacity [S2, unofficial].

**Numbered Steps:**

1.  **Initialization:**
    *   Create an OpenGL Framebuffer Object (FBO) or WebGL `WebGLRenderTarget` [S2, unofficial][S3, unofficial].
    *   Generate two 2D textures (`FrontfaceTexture`, `BackfaceTexture`) attached to the FBO color attachments [S3, unofficial].
    *   Load the 3D volume data into a 3D texture [S1, unofficial]. Compute `dataMin` and `dataMax` if not provided, and normalize voxel values to $[0, 1]$ [S1, unofficial][S2, unofficial].
    *   Generate the 1D transfer function texture from user-defined control points (color and opacity stops) [S1, unofficial][S2, unofficial].

2.  **First Pass (Boundary Rasterization):**
    *   Bind the FBO [S3, unofficial].
    *   **Render Back Face:** Enable face culling to cull `GL_FRONT` faces [S3, unofficial]. Render the bounding box geometry. The fragment shader outputs the world position of the back-facing surface intersection for each pixel [S3, unofficial]. Store this in `BackfaceTexture` [S3, unofficial].
    *   **Render Front Face:** Enable face culling to cull `GL_BACK` faces [S3, unofficial]. Render the same bounding box geometry. The fragment shader outputs the world position of the front-facing surface intersection [S3, unofficial]. Store this in `FrontfaceTexture` [S3, unofficial].
    *   *Note:* The vertex shader transforms the box vertices to world space, and the fragment shader interpolates the position [G]. Since the box is convex and viewed from outside, the front face gives the entry point and the back face gives the exit point [S3, unofficial].

3.  **Second Pass (Ray Marching and Compositing):**
    *   Unbind the FBO (render to screen/default framebuffer) [G].
    *   Render a fullscreen quad using a raycasting fragment shader [S1, unofficial][S3, unofficial].
    *   **Shader Logic:**
        *   For each pixel, sample `FrontfaceTexture` at the current texture coordinate to get `startPos` (entry point) [S3, unofficial].
        *   Sample `BackfaceTexture` at the current texture coordinate to get `endPos` (exit point) [S3, unofficial].
        *   Calculate the ray vector: $\vec{r} = \text{endPos} - \text{startPos}$ [S3, unofficial].
        *   Calculate the ray length: $L = \|\vec{r}\|$ [S3, unofficial].
        *   Calculate the step vector: $\Delta \vec{s} = \text{stepInc} \cdot \frac{\vec{r}}{\|\vec{r}\|}$ (where `stepInc` is a uniform, typically $L/\text{steps}$) [S2, unofficial][S3, unofficial].
        *   Initialize accumulated color $C_{acc} = (0,0,0,0)$ and opacity $A_{acc} = 0$ [S3, unofficial].
        *   Initialize offset vector $\vec{o} = (0,0,0)$ [S3, unofficial].
        *   **Loop** for $i = 0$ to $\text{steps}-1$:
            *   Sample the volume texture at $\text{endPos} - \vec{o}$ to get scalar value $v$ [S3, unofficial].
            *   Sample the transfer function texture at $v$ to get color $C_{src}$ and opacity $\alpha_{src}$ [S3, unofficial].
            *   Apply **Back-to-Front Compositing**:
                $$ C_{acc} = \text{mix}(C_{acc}, C_{src}, \alpha_{src}) $$
                $$ A_{acc} = \text{mix}(A_{acc}, 1.0, \alpha_{src}) $$
                *(Equivalent to $C_{new} = C_{old}(1-\alpha) + C_{src}\alpha$ and $A_{new} = A_{old}(1-\alpha) + \alpha$) [S3, unofficial].*
            *   Check for **Early Ray Termination (ERT):** If $A_{acc} > 0.99$, set $A_{acc} = 1.0$ and break [S3, unofficial].
            *   Check for **Boundary Exit:** If $\|\vec{o}\| \ge L$, break [S3, unofficial].
            *   Increment offset: $\vec{o} = \vec{o} + \Delta \vec{s}$ [S3, unofficial].
        *   Output $C_{acc}$ as the final fragment color [S3, unofficial].

**Parameters:**
*   `steps`: Number of marching steps per ray. Default: 50 [S2, unofficial]. Higher values improve quality but reduce performance [S2, unofficial].
*   `alphaCorrection`: Opacity correction factor applied during compositing. Default: 0.2 [S2, unofficial].
*   `resolution`: Resolution of the 1D transfer function texture. Typical value: 255 [S1, unofficial].
*   `dataMin` / `dataMax`: Min/max of the volume dataset for normalization [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The first pass textures must use high-precision formats (e.g., `GL_RGBA16F_ARB` or `FloatType`) to preserve coordinate precision [S3, unofficial][S2, unofficial].
*   **Culling:** Correct face culling (`GL_FRONT` vs `GL_BACK`) is critical to correctly determine entry and exit points [S3, unofficial].
*   **Cutting Planes:** If cutting planes are used, the bounding box rasterization must be modified or additional logic added to clip the ray segment [S1, unofficial]. The `u_enableCut` uniform and plane parameters must be updated before rendering [S1, unofficial].
*   **Auto-Clear:** If rendering additional elements (like cutting plane visuals) after the raycaster, `renderer.autoClear` must be set to `false` to prevent the framebuffer from being cleared between passes or elements [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_two_pass_volume(screen_width, screen_height, volume_data, transfer_function, steps=50):
    # Initialization
    frontface_tex = allocate_2d_texture(screen_width, screen_height, format="RGBA16F")
    backface_tex = allocate_2d_texture(screen_width, screen_height, format="RGBA16F")
    volume_tex = allocate_3d_texture(volume_data, format="RED", type="FLOAT")
    tf_tex = allocate_1d_texture(transfer_function, size=(8, 256), format="RGBA")

    # Pass 1: Boundary Rasterization
    bind_framebuffer(frontface_tex, backface_tex)
    set_cull_mode(GL_FRONT)
    rasterize_bounding_box(output=backface_tex)
    set_cull_mode(GL_BACK)
    rasterize_bounding_box(output=frontface_tex)
    unbind_framebuffer()

    # Pass 2: Ray Marching
    for y in range(screen_height):
        for x in range(screen_width):
            start_pos = sample_2d(frontface_tex, x, y)
            end_pos = sample_2d(backface_tex, x, y)
            ray_vec = end_pos - start_pos
            ray_len = length(ray_vec)
            step_vec = (ray_vec / ray_len) * (ray_len / steps)

            acc_color = vec4(0.0)
            acc_alpha = 0.0
            offset = vec3(0.0)

            for i in range(steps):
                sample_pos = end_pos - offset
                vol_val = sample_3d(volume_tex, sample_pos)
                tf_sample = sample_1d(tf_tex, vol_val)
                src_color = tf_sample.rgb
                src_alpha = tf_sample.a

                acc_color.rgb = mix(acc_color.rgb, src_color, src_alpha)
                acc_color.a = mix(acc_color.a, 1.0, src_alpha)

                if acc_color.a > 0.99:
                    acc_color.a = 1.0
                    break
                if length(offset) >= ray_len:
                    break
                offset += step_vec

            write_pixel(x, y, acc_color)
```

## Subtopics

### [Two-Pass GPU Volume Ray Casting for Light Field Displays](6523-two-pass-gpu-volume-ray-casting-for-light-field-displays.md)
Specialized for light field displays, decoupling 3D ray-casting from 2D post-processing for optical distortion correction.

### [Volume Ray Casting and Clipping](11519-volume-ray-casting-and-clipping.md)
Supports arbitrary clip regions by assembling valid clip intervals in the first pass and integrating only over remaining segments in the second pass.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of pixels and $S$ is the number of marching steps [G]. The two-pass structure adds a constant overhead of one full-screen rasterization pass [G].
*   **Memory Complexity:** $O(W \times H)$ for the two offscreen textures (entry/exit points) plus $O(V)$ for the 3D volume texture and $O(T)$ for the transfer function texture, where $W \times H$ is the screen resolution, $V$ is the volume data size, and $T$ is the transfer function resolution [S3, unofficial][S2, unofficial].
*   **Performance:** Reduces fragment shader complexity compared to single-pass raycasting by offloading intersection tests to the rasterizer [S3, unofficial]. However, it incurs the cost of two render passes and texture memory bandwidth for reading/writing the intermediate textures [S3, unofficial].
*   **Strengths:** Simple implementation, leverages hardware rasterization for robust boundary detection, supports early ray termination effectively [S3, unofficial].
*   **Limitations:** Fixed number of steps may lead to aliasing or slow convergence; high-precision textures increase memory usage; not suitable for dynamic volumes that change every frame without careful texture management [S2, unofficial][S3, unofficial].
*   **When to Use:** Static or slowly changing volumes where simplicity and robustness of boundary detection are prioritized over maximum performance or adaptive step sizes [G].
*   **When Not to Use:** Real-time applications with very large volumes requiring adaptive step sizes or sparse data structures (consider [Half-angle slicing](1255-half-angle-slicing.md) or [Multi-pass GPU Ray-Casting with Early Ray Termination](7009-multi-pass-gpu-ray-casting-with-early-ray-termination.md) for more advanced optimizations) [G].

## Background
The method originates from the work of Krüger and Westermann (2003), who introduced a two-pass GPU-based volume rendering technique using OpenGL Framebuffer Objects (FBOs) to store ray start and end positions [S3, unofficial]. It is implemented in the NVIDIA CUDA SDK and WebGL implementations (e.g., INTMeshVolumeRendering in Three.js) [S2, unofficial][S3, unofficial]. It builds on the principles of image-order rendering and direct volume ray casting, adapting them to the constraints of GPU rasterization pipelines [S1, unofficial][S2, unofficial].

## Sources
[S1] SubairProject1/Volume-Rendering-Visualization-Project, https://github.com/SubairProject1/Volume-Rendering-Visualization-Project, fetched 2026-10-26 (unofficial)
[S2] pyx61198/volume_rendering, https://github.com/pyx61198/volume_rendering, fetched 2026-10-27 (unofficial)
[S3] PDF Slide 1, https://www.nvidia.com/content/GTC/documents/1102_GTC09.pdf, fetched 2026-10-29 (unofficial)
