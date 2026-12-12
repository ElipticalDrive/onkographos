# WebGPU Gaussian Splatting Rasterization

Also called: Gaussian Splatting via Quad Rasterization, WebGPU Gaussian Viewer

## Overview
This method renders 3D Gaussian splats by mapping them to standard triangle rasterization, converting each Gaussian into a flat rectangle (quad) facing the camera, and drawing these quads with a fragment shader [S1, unofficial]. It avoids compute shaders to achieve substantially better framerates on WebGPU [S1, unofficial].

## How it works
**Inputs:**
- Gaussian attributes: mean $\mu$, covariance $\Sigma$ (or rotation $R$ and scale $S$), opacity $\alpha$, spherical harmonic coefficients for color.
- Camera parameters: view matrix $V$, projection matrix $P$, camera position, focal lengths $f_x, f_y$, half-field-of-view tangents $\tan(\theta_x/2), \tan(\theta_y/2)$, and a scale modifier.
- Number of Gaussians $N$.

**Outputs:**
- A 2D image with accumulated color and alpha in `rgba16float` format [S1, unofficial].

**Data Structures:**
1. **Uniform Buffer (`uniformLayout`):** `viewMatrix` (`mat4x4`), `projMatrix` (`mat4x4`), `cameraPosition` (`vec3`), `tanHalfFovX` (`f32`), `tanHalfFovY` (`f32`), `focalX` (`f32`), `focalY` (`f32`), `scaleModifier` (`f32`) [S1, unofficial].
2. **Index Buffer:** Size $6 \times 4 \times N$ bytes, storing indices for drawing triangles [S1, unofficial].
3. **Render Target:** Presentation format `rgba16float` [S1, unofficial].

**Numbered Steps:**
1. **Quad Generation:** Convert each Gaussian into a quad facing the camera using a vertex shader [S1, unofficial].
2. **Depth Sorting:** Sort the quads by depth on the CPU [S1, unofficial].
3. **Index Buffer Update:** Copy the sorted indices into the GPU index buffer [S1, unofficial].
4. **Rasterization and Blending:** Draw the sorted quads using a `triangle-list` topology with specific blending settings to accumulate colors [S1, unofficial].

**Formula:**
Blending equation: $color_{new} = src.color \times src.alpha + dst.color \times (1 - src.alpha)$, achieved by setting blend factors to `srcFactor: "one-minus-dst-alpha"` and `dstFactor: "one"` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_gaussians(gaussians, view_matrix, proj_matrix, camera_position,
                     tan_half_fov_x, tan_half_fov_y, focal_x, focal_y,
                     scale_modifier, num_gaussians):
    # Step 1: Generate quads and compute depth for sorting
    quad_depths = []
    for i in range(num_gaussians):
        # Vertex shader transforms Gaussian to a camera-facing quad
        # Extract camera-space Z for depth sorting
        center_cam = view_matrix * vec4(gaussians[i].mean, 1.0)
        quad_depths.append((center_cam.z, i))

    # Step 2: Sort quads by depth on CPU (back-to-front)
    quad_depths.sort(key=lambda x: x[0], reverse=True)

    # Step 3: Prepare index buffer data
    # Each quad uses 4 vertices and 2 triangles (6 indices)
    index_buffer = []
    for depth, original_index in quad_depths:
        base_vertex = original_index * 4
        # Two triangles forming a quad: (0,1,2) and (0,2,3)
        indices = [
            base_vertex, base_vertex + 1, base_vertex + 2,
            base_vertex, base_vertex + 2, base_vertex + 3
        ]
        index_buffer.extend(indices)

    # Step 4 & 5: Rasterization and Blending setup
    # Upload index buffer to GPU memory
    gpu_index_buffer = allocate_gpu_buffer(index_buffer, usage="INDEX")

    # Configure blend state for accumulation
    blend_state = {
        "color": {"src_factor": "one-minus-dst-alpha", "dst_factor": "one", "operation": "add"},
        "alpha": {"src_factor": "one-minus-dst-alpha", "dst_factor": "one", "operation": "add"}
    }

    # Encode draw commands
    encoder = create_command_encoder()
    render_pass = encoder.begin_render_pass(
        color_attachments=[{
            "view": target_texture_view,
            "load_op": "clear",
            "store_op": "store",
            "clear_value": (0.0, 0.0, 0.0, 0.0),
            "blend_state": blend_state
        }]
    )
    render_pass.set_pipeline(rasterization_pipeline)
    render_pass.set_bind_group(0, uniform_buffer, gaussians_attributes_buffer)
    render_pass.set_index_buffer(gpu_index_buffer, format="uint32")
    render_pass.draw_indexed(6 * num_gaussians, 1, 0, 0, 0)
    render_pass.end()

    # Submit and read back
    command_buffer = encoder.finish()
    queue.submit([command_buffer])
    return read_texture(target_texture)
```

**Edge Cases and Pitfalls:**
- **Sorting Performance:** Sorting quads by depth on the CPU is a significant performance bottleneck compared to GPU-based sorting [S1, unofficial]. It could be replaced by a compute shader sort [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Dominated by the CPU sorting step, which is $O(N \log N)$ where $N$ is the number of Gaussians [S1, unofficial].
- **Memory Complexity:** $O(N)$ for storing Gaussian parameters and index buffers [S1, unofficial].
- **Measured Performance:** Yields substantially better framerates than compute-shader-based implementations on WebGPU [S1, unofficial].
- **Strengths:** Leverages standard rasterization hardware, which is highly optimized [S1, unofficial].
- **Limitations:** CPU sorting is slow [S1, unofficial].
- **When to Use:** When targeting WebGPU and prioritizing simplicity and compatibility [S1, unofficial].
- **When Not to Use:** When high performance is critical and GPU-based sorting is available [S1, unofficial].

## Background
This method was developed as part of the "WebGPU Viewer for 3D Gaussian Splatting Real-Time Radiance Field Rendering" project [S1, unofficial]. It was created to enable real-time rendering of 3D Gaussian Splatting in web browsers using WebGPU, avoiding the limitations of compute shaders for this specific use case [S1, unofficial].

## Sources
[S1] WebGPU Viewer for 3D Gaussian Splatting Real-Time Radiance Field Rendering, https://github.com/cvlab-epfl/gaussian-splatting-web, fetched 2026-10-26 (unofficial)
