# WebGPU 3D Gaussian Splatting Rendering Pipeline

Also called: 3D Gaussian Splatting Rendering Pipeline, Real-Time Radiance Field Rendering, Real-Time Radiance Field Rendering via WebGPU, WebGPU 3DGS, WebGPU Gaussian Splatting

## Overview
This method implements the core rendering loop for 3D Gaussian Splatting on the WebGPU API, serving as the execution engine for the [Web 3D Gaussian Splatting](18045-web-3d-gaussian-splatting.md) system [S1, unofficial]. It manages GPU command submission, uniform updates, and depth-sorted indexed drawing to project and rasterize 3D Gaussians into a 2D image [S1, unofficial]. It uses standard triangle rasterization via `drawIndexed` with six indices per Gaussian, avoiding compute-shader-based accumulation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians defined by position, log-scale, rotation quaternion, opacity logit, and spherical harmonics coefficients, stored in a GPU buffer [S1, unofficial]. Camera parameters including view matrix, projection matrix, focal lengths, and canvas dimensions [S1, unofficial].
*   **Output:** A color/alpha texture (the current canvas texture) containing the rendered splat image [S1, unofficial].

**Data Structures:**
The pipeline relies on specific buffer layouts and uniform structures [S1, unofficial].
1.  **Gaussian Point Input (`PointInput`):**
    *   `position`: `vec3<f32>` (x, y, z)
    *   `log_scale`: `vec3<f32>` (log of scale factors)
    *   `rot`: `vec4<f32>` (quaternion components)
    *   `opacity_logit`: `f32`
    *   `sh`: Spherical harmonics coefficients (array of `vec3<f32>`, size depends on degree) [S1, unofficial]
2.  **Uniforms (`Uniforms`):**
    *   `viewMatrix`: `mat4<f32>`
    *   `projMatrix`: `mat4<f32>`
    *   `cameraPosition`: `vec3<f32>`
    *   `tanHalfFovX`: `f32`
    *   `tanHalfFovY`: `f32`
    *   `focalX`: `f32`
    *   `focalY`: `f32`
    *   `scaleModifier`: `f32` [S1, unofficial]
3.  **Gaussian Point Output (`PointOutput`):**
    *   `position`: `vec4<f32>`
    *   `conic_and_opacity`: `vec4<f32>`
    *   `color`: `vec3<f32>`
    *   `uv`: `vec2<f32>` [S1, unofficial]
4.  **Buffers:**
    *   `uniformBuffer`: Stores the `Uniforms` struct.
    *   `gaussiansBuffer`: Stores the `PointInput` array.
    *   `drawIndexBuffer`: Stores the sorted indices for drawing. Size: `6 * 4 * nUnpadded` bytes (where `nUnpadded` is the number of Gaussians) [S1, unofficial].
    *   `depthSortBuffer`: Temporary buffer for GPU-based sorting (e.g., Bitonic Sort) [S1, unofficial].

**Numbered Steps:**
1.  Initialize the rendering loop by calling `animate(forceDraw?: boolean)` [S1, unofficial]. If `destroyCallback` is not null, call `destroyImpl()` and return [S1, unofficial]. If the interactive camera is not dirty and `forceDraw` is false, request the next animation frame and return [S1, unofficial].
2.  Retrieve the camera object via `this.interactiveCamera.getCamera()` and its position via `camera.getPosition()` [S1, unofficial].
3.  Calculate `tanHalfFovX = 0.5 * this.canvas.width / camera.focalX` and `tanHalfFovY = 0.5 * this.canvas.height / camera.focalY` [S1, unofficial].
4.  Set `this.depthSortMatrix` to the camera's view matrix converted to an array of arrays via `mat4toArrayOfArrays(camera.viewMatrix)` [S1, unofficial].
5.  Construct a `uniforms` object containing `viewMatrix`, `projMatrix`, `cameraPosition`, `tanHalfFovX`, `tanHalfFovY`, `focalX`, `focalY`, and `scaleModifier` [S1, unofficial].
6.  Write the `uniformsMatrixBuffer` to `this.uniformBuffer` at offset 0 with length `uniformsMatrixBuffer.byteLength` using `this.context.device.queue.writeBuffer` [S1, unofficial].
7.  Call `draw(nextFrameCallback)` to execute the rendering pass [S1, unofficial].
8.  Inside `draw()`, create a `commandEncoder` via `this.context.device.createCommandEncoder()` [S1, unofficial].
9.  Sort the draw order by calling `this.depthSorter.sort(this.depthSortMatrix)` which returns `indexBufferSrc` [S1, unofficial].
10. Copy the sorted indices from `indexBufferSrc` to `this.drawIndexBuffer` using `commandEncoder.copyBufferToBuffer`. The copy size is `6 * 4 * this.depthSorter.nUnpadded` bytes [S1, unofficial].
11. Get the current texture view via `this.contextGpu.getCurrentTexture().createView()` and create a `renderPassDescriptor` with a single color attachment clearing to `{ r: 0, g: 0, b: 0, a: 0 }` with `storeOp: 'store'` and `loadOp: 'clear'` [S1, unofficial].
12. Begin the render pass, set the pipeline to `this.drawPipeline`, bind `this.uniformsBindGroup` to bind group 0, and `this.pointDataBindGroup` to bind group 1 [S1, unofficial].
13. Set the index buffer to `this.drawIndexBuffer` with format `uint32` and execute `drawIndexed` with `count = this.numGaussians * 6`, `instanceCount = 1`, `firstIndex = 0`, `baseVertex = 0`, and `firstInstance = 0` [S1, unofficial].
14. End the render pass, finish the command encoder, and submit the command buffer via `this.context.device.queue.submit([commandEncoder.finish()])` [S1, unofficial].
15. Calculate FPS using `1000 / (now - this.lastDraw)`, update `this.lastDraw` to `now`, and update the DOM element `this.fpsCounter` with the formatted FPS string [S1, unofficial].
16. Request the next animation frame using `requestAnimationFrame(nextFrameCallback)` [S1, unofficial].
17. Vertex shader processing: For each vertex, determine `pointIndex = vertex_index / 6` and `quadIndex = vertex_index % 6` [S1, unofficial]. Get `quadOffset` from `quadVertices` array [S1, unofficial]. Compute `cov2d`, `conic`, `radius_ndc`, and opacity via `sigmoid(point.opacity_logit)` [S1, unofficial]. Compute projected position: `projPosition = uniforms.projMatrix * vec4(position, 1.0); projPosition /= projPosition.w` [S1, unofficial]. Set output position to `projPosition.xy + 2 * radius_ndc * quadOffset` [S1, unofficial]. Compute color from spherical harmonics [S1, unofficial]. Set `uv = radius_px * quadOffset` [S1, unofficial].
18. Fragment shader processing: Compute distance `d = -input.uv` [S1, unofficial]. Extract `conic` and `opacity` from `input.conic_and_opacity` [S1, unofficial]. Compute `power = -0.5 * (conic.x * d.x * d.x + conic.z * d.y * d.y) + conic.y * d.x * d.y` [S1, unofficial]. If `power > 0.0`, discard fragment [S1, unofficial]. Compute `alpha = min(0.99, opacity * exp(power))` [S1, unofficial]. Return `vec4(input.color * alpha, alpha)` [S1, unofficial].

**Formulas:**
1.  **Rotation Matrix from Quaternion:** Given quaternion $(r, x, y, z)$:
    $$ R = \begin{bmatrix} 1 - 2(y^2 + z^2) & 2(xy - rz) & 2(xz + ry) \\ 2(xy + rz) & 1 - 2(x^2 + z^2) & 2(yz - rx) \\ 2(xz - ry) & 2(yz + rx) & 1 - 2(x^2 + y^2) \end{bmatrix} $$ [S1, unofficial]
2.  **3D Covariance:** Let $S$ be a diagonal matrix with entries $\exp(\text{log\_scale}) \cdot \text{scale\_modifier}$ [S1, unofficial]. Let $R$ be the rotation matrix [S1, unofficial]. $M = S \cdot R$ [S1, unofficial]. $\Sigma = M^T \cdot M$ [S1, unofficial]. Extract the upper triangle: $[\Sigma_{00}, \Sigma_{01}, \Sigma_{02}, \Sigma_{11}, \Sigma_{12}, \Sigma_{22}]$ [S1, unofficial].
3.  **2D Covariance Projection:** Transform position to view space: $t = \text{viewMatrix} \cdot [x, y, z, 1]^T$ [S1, unofficial]. Clamp ratios to handle frustum edges: $l_x = \text{clamp}(t.x/t.z, -1.3 \cdot \tan(\text{fov}_x), 1.3 \cdot \tan(\text{fov}_x))$, $l_y = \text{clamp}(t.y/t.z, -1.3 \cdot \tan(\text{fov}_y), 1.3 \cdot \tan(\text{fov}_y))$ [S1, unofficial]. Compute Jacobian $J$: $J_{00} = f_x/t.z$, $J_{02} = -f_x \cdot t.x / t.z^2$, $J_{11} = f_y/t.z$, $J_{12} = -f_y \cdot t.y / t.z^2$ [S1, unofficial]. Compute $T = \text{viewMatrix}^T \cdot J$ [S1, unofficial]. Compute 2D covariance: $\Sigma_{2D} = T^T \cdot \Sigma \cdot T$ [S1, unofficial]. Apply low-pass filter to ensure minimum size: $\Sigma_{2D}[0][0] += 0.3$, $\Sigma_{2D}[1][1] += 0.3$ [S1, unofficial]. Return the upper triangle: $[\Sigma_{2D}[0][0], \Sigma_{2D}[0][1], \Sigma_{2D}[1][1]]$ [S1, unofficial].
4.  **Conic Matrix and Radius:** Let $\Sigma_{2D} = \begin{bmatrix} a & b \\ b & c \end{bmatrix}$ [S1, unofficial]. $\text{det} = a \cdot c - b^2$ [S1, unofficial]. $\text{det\_inv} = 1.0 / \text{det}$ [S1, unofficial]. $\text{conic} = [c \cdot \text{det\_inv}, -b \cdot \text{det\_inv}, a \cdot \text{det\_inv}]$ [S1, unofficial]. $\text{mid} = 0.5 \cdot (a + c)$ [S1, unofficial]. $\lambda_1 = \text{mid} + \sqrt{\max(0.1, \text{mid}^2 - \text{det})}$, $\lambda_2 = \text{mid} - \sqrt{\max(0.1, \text{mid}^2 - \text{det})}$ [S1, unofficial]. $\text{radius\_px} = \lceil 3.0 \cdot \sqrt{\max(\lambda_1, \lambda_2)} \rceil$ [S1, unofficial]. $\text{radius\_ndc} = [\text{radius\_px} / \text{canvas\_height}, \text{radius\_px} / \text{canvas\_width}]$ [S1, unofficial].
5.  **Fragment Shader Power Function:** Let $d = -\text{input.uv}$ [S1, unofficial]. Let $\text{conic} = [A, B, C]$ [S1, unofficial]. $\text{power} = -0.5 \cdot (A \cdot d.x^2 + C \cdot d.y^2) + B \cdot d.x \cdot d.y$ [S1, unofficial]. Discard fragment if $\text{power} > 0.0$ [S1, unofficial]. Compute $\alpha = \min(0.99, \text{opacity} \cdot \exp(\text{power}))$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_pipeline(context, camera, canvas, next_frame_callback):
    # 1. Initialization and Culling
    if context.destroy_callback is not None:
        context.destroy_impl()
        return
    if not context.interactive_camera.is_dirty and not context.force_draw:
        # Standard browser API: requestAnimationFrame(callback)
        next_frame_callback(lambda: render_pipeline(context, camera, canvas, next_frame_callback))
        return

    # 2. Camera and Uniform Update
    cam = context.interactive_camera.get_camera()
    position = cam.get_position()
    tan_half_fov_x = 0.5 * canvas.width / cam.focal_x
    tan_half_fov_y = 0.5 * canvas.height / cam.focal_y
    
    depth_sort_matrix = mat4_to_array_of_arrays(cam.view_matrix)
    
    uniforms = {
        'viewMatrix': mat4_to_array_of_arrays(cam.view_matrix),
        'projMatrix': mat4_to_array_of_arrays(cam.get_proj_matrix()),
        'cameraPosition': list(position),
        'tanHalfFovX': tan_half_fov_x,
        'tanHalfFovY': tan_half_fov_y,
        'focalX': cam.focal_x,
        'focalY': cam.focal_y,
        'scaleModifier': cam.scale_modifier
    }
    
    uniforms_buffer = context.uniforms_matrix_buffer
    context.device.queue.write_buffer(context.uniform_buffer, 0, uniforms_buffer, 0, uniforms_buffer.byte_length)

    # 3. Depth Sorting
    index_buffer_src = context.depth_sorter.sort(depth_sort_matrix)
    
    # 4. Command Encoding
    command_encoder = context.device.create_command_encoder()
    copy_size = 6 * 4 * context.depth_sorter.n_unpadded
    command_encoder.copy_buffer_to_buffer(index_buffer_src, 0, context.draw_index_buffer, 0, copy_size)
    
    current_texture_view = context.context_gpu.get_current_texture().create_view()
    render_pass_descriptor = {
        'color_attachments': [{
            'view': current_texture_view,
            'load_op': 'clear',
            'store_op': 'store',
            'clear_value': {'r': 0.0, 'g': 0.0, 'b': 0.0, 'a': 0.0}
        }]
    }
    
    render_pass = command_encoder.begin_render_pass(render_pass_descriptor)
    render_pass.set_pipeline(context.draw_pipeline)
    render_pass.set_bind_group(0, context.uniforms_bind_group, [], 0)
    render_pass.set_bind_group(1, context.point_data_bind_group, [], 0)
    render_pass.set_index_buffer(context.draw_index_buffer, 'uint32')
    
    render_pass.draw_indexed(
        count=context.num_gaussians * 6,
        instance_count=1,
        first_index=0,
        base_vertex=0,
        first_instance=0
    )
    
    render_pass.end()
    context.device.queue.submit([command_encoder.finish()])
    
    # 5. Post-Render
    import time
    now = time.time() * 1000
    fps = 1000.0 / (now - context.last_draw)
    context.last_draw = now
    context.fps_counter.set_text(f"{fps:.1f} FPS")
    
    # Standard browser API: requestAnimationFrame(callback)
    next_frame_callback(lambda: render_pipeline(context, camera, canvas, next_frame_callback))

def mat4_to_array_of_arrays(mat4):
    """Converts a 4x4 matrix to a list of lists."""
    return [list(row) for row in mat4]
```

**Pitfalls and Edge Cases:**
*   **Numerical instability in determinant calculation:** The code uses `max(0.1, mid * mid - det)` inside the square root for eigenvalue calculation to prevent negative values due to floating-point errors [S1, unofficial].
*   **Gaussian too small:** A low-pass filter adds 0.3 to the diagonal elements of the 2D covariance matrix to ensure every Gaussian is at least one pixel wide/high [S1, unofficial].
*   **Clipping near frustum boundaries:** The $x/z$ and $y/z$ ratios are clamped to $\pm 1.3 \cdot \tan(\text{fov})$ to handle points near the edge of the view frustum [S1, unofficial].

## Subtopics

### [WebGPU Gaussian Splatting Rasterization](18925-webgpu-gaussian-splatting-rasterization.md)
Renders 3D Gaussian splats by mapping them to standard triangle rasterization, converting each Gaussian into a flat rectangle (quad) facing the camera, and drawing these quads with a fragment shader. It avoids compute shaders to achieve substantially better framerates on WebGPU. It builds on [WebGPU 3D Gaussian Splatting Rendering Pipeline](18792-webgpu-3d-gaussian-splatting-rendering-pipeline.md).

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] WebGPU Viewer for 3D Gaussian Splatting Real-Time Radiance Field Rendering, https://github.com/cvlab-epfl/gaussian-splatting-web, fetched 2026-10-26 (unofficial)
