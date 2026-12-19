# CUDA-OpenGL Interop Pipeline

Also called: CUDA GL interop rendering, CUDA-OpenGL Interop Volume Rendering Pipeline

## Overview
The CUDA-OpenGL Interop Pipeline executes volume ray-casting computations in CUDA kernels while utilizing OpenGL for display and interaction [S1, unofficial]. It solves CPU-GPU transfer latency by mapping OpenGL resources directly into CUDA address space, allowing the CUDA kernel to write final pixel colors directly to a pixel unpack buffer [S1, unofficial]. This approach bypasses intermediate CPU-side accumulation, differing from pure OpenGL fragment shader implementations by offloading the heavy ray-marching loop to CUDA [G].

## How it works
The method integrates CUDA compute capabilities with the OpenGL rendering pipeline through resource sharing [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- Volume data: Passed as a CUDA device array (`m_volumeArray`) [S1, unofficial].
- Transfer function: Stored in a 1D texture/array mapping scalars to RGBA values [S1, unofficial].
- Camera parameters: View/projection matrices, origin, and direction vectors passed as kernel arguments [S1, unofficial].
- Rendering parameters: Resolution scale factor, shading mode, and slice visualization settings [S1, unofficial].

**Outputs:**
- Rendered image: Written to an OpenGL `GL_PIXEL_UNPACK_BUFFER` (`resultBuffer`) and displayed via a `GL_TEXTURE_2D` (`resultTexture`) [S1, unofficial].

### Data Structures
1.  **Result Buffer (`resultBuffer`)**:
    -   Type: `GL_PIXEL_UNPACK_BUFFER` [S1, unofficial].
    -   Size: `width * height * 4 * sizeof(GLubyte) / (resolutionScale * resolutionScale)` [S1, unofficial].
2.  **Result Texture (`resultTexture`)**:
    -   Type: `GL_TEXTURE_2D` [S1, unofficial].
    -   Dimensions: `width / resolutionScale` $\times$ `height / resolutionScale` [S1, unofficial].
    -   Internal Format: `GL_RGBA8` [S1, unofficial].
    -   Pixel Format: `GL_BGRA` [S1, unofficial].
    -   Type: `GL_UNSIGNED_BYTE` [S1, unofficial].
3.  **Volume Texture (`texVolume`)**:
    -   Type: CUDA 3D texture object wrapping `m_volumeArray` with `cudaReadModeNormalizedFloat` [S1, unofficial].
    -   Layout: Normalized float read mode converts 8-bit unsigned integers to $[0.0, 1.0]$ [S1, unofficial].
4.  **Transfer Function Texture (`transferTexture`)**:
    -   Type: CUDA 1D texture object mapping scalars to `float4` [S1, unofficial].

### Steps
1.  **Resource Registration**: In `resizeGL`, allocate `resultBuffer` and `resultTexture`. Register them with CUDA via `registerCudaResources` to enable direct access [S1, unofficial].
2.  **CUDA Execution**: If `renderingDirty` is true, invoke `runCuda(width/resolutionScale, height/resolutionScale, sliceParams, cameraParams, shadingParams, m_volumeArray)` to render into the pixel unpack buffer [S1, unofficial].
3.  **Ray Marching & Compositing**: For each pixel, compute ray origin and direction from camera matrices [G]. Iterate along the ray, sampling `texVolume` and applying the transfer function. Update accumulated color $C'$ and opacity $\alpha'$ using front-to-back compositing:
    $$
    C'_{i} = C'_{i-1} + (1 - \alpha'_{i-1}) \alpha_i C_i
    $$
    $$
    \alpha'_{i} = \alpha'_{i-1} + (1 - \alpha'_{i-1}) \alpha_i
    $$
    Terminate early when $\alpha' \ge 0.95$ [G]. Apply Phong shading if enabled by sampling neighboring voxels for normals [S1, unofficial].
4.  **OpenGL Display**: Copy CUDA buffer contents to `resultTexture` using `glTexSubImage2D` with a NULL data pointer. Bind the `screen` shader, set the texture uniform, clear buffers, and draw a full-screen quad [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def run_cuda_pipeline(width, height, resolution_scale, volume_array, transfer_func, camera_params, shading_enabled):
    # 1. Resource Registration (handled in resizeGL)
    # result_buffer and result_texture are allocated and registered with CUDA [S1, unofficial]
    scaled_w = width // resolution_scale
    scaled_h = height // resolution_scale

    # 2. CUDA Execution
    if rendering_dirty:
        launch_kernel(run_cuda_kernel, (scaled_w, scaled_h), volume_array, transfer_func, camera_params, shading_enabled)

    # 3. OpenGL Display
    # Copy buffer to texture using NULL pointer [S1, unofficial]
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, scaled_w, scaled_h, GL_RGBA, GL_UNSIGNED_BYTE, None)
    bind_screen_shader()
    set_texture_uniform(result_texture)
    clear_buffers()
    draw_full_screen_quad()

def run_cuda_kernel(scaled_w, scaled_h, volume_array, transfer_func, camera_params, shading_enabled):
    x = get_thread_x()
    y = get_thread_y()
    if x >= scaled_w or y >= scaled_h:
        return

    # Compute ray parameters [G]
    ray_origin = compute_ray_origin(x, y, scaled_w, scaled_h, camera_params)
    ray_dir = compute_ray_direction(x, y, scaled_w, scaled_h, camera_params)
    step_size = compute_step_size(ray_dir, volume_array)

    accum_color = [0.0, 0.0, 0.0]
    accum_alpha = 0.0
    t = 0.0

    # Ray marching loop [G]
    while accum_alpha < 0.95 and t < max_distance:
        pos = add_vectors(ray_origin, scale_vector(ray_dir, t))
        
        # Bounds check [G]
        if not in_bounds(pos, volume_array):
            break

        # Sample volume (standard texture fetch) [S1, unofficial]
        scalar = sample_volume(volume_array, pos)
        
        # Transfer function lookup [S1, unofficial]
        idx = clamp(int(scalar * 255), 0, 255)
        tf_color = transfer_func[idx]

        alpha = tf_color[3]
        color = tf_color[:3]

        # Compositing [G]
        weight = (1.0 - accum_alpha) * alpha
        accum_color[0] += weight * color[0]
        accum_color[1] += weight * color[1]
        accum_color[2] += weight * color[2]
        accum_alpha += weight

        t += step_size

    # Write to result buffer [S1, unofficial]
    idx = y * scaled_w + x
    result_buffer[idx * 4] = int(accum_color[0] * 255)
    result_buffer[idx * 4 + 1] = int(accum_color[1] * 255)
    result_buffer[idx * 4 + 2] = int(accum_color[2] * 255)
    result_buffer[idx * 4 + 3] = int(accum_alpha * 255)
```

### Parameters
-   `resolutionScale`: Integer scaling factor for CUDA render resolution. Default value is 3. Reduces CUDA workload by rendering at 1/3rd width and height [S1, unofficial].
-   `filterOutput`: Boolean flag controlling texture filtering. Default is true. When true, uses `GL_LINEAR`; when false, uses `GL_NEAREST` [S1, unofficial].

### Edge Cases and Pitfalls
-   **Texture Format Mismatch**: The result texture is defined with `GL_BGRA` format, but `glTexSubImage2D` is called with `GL_RGBA`. This relies on implicit driver conversion or specific CUDA GL interop behavior. For strict compliance, `GL_BGRA` should be used in the sub-image call [S1, unofficial].
-   **Precision**: Using `unsigned char` for volume data and normalized float read mode limits precision to 8-bit [S1, unofficial].
-   **Boundary Checks**: Ensure ray marching loop includes bounds checking to prevent out-of-bounds texture access [G].

## Operating characteristics
-   **Time Complexity**: $O(W \cdot H \cdot D / \text{resolutionScale}^2)$, where $W, H$ are screen dimensions, $D$ is ray steps, and `resolutionScale` reduces pixel count [G].
-   **Memory Complexity**: $O(W \cdot H \cdot 4 / \text{resolutionScale}^2)$ bytes for the result buffer, plus volume texture memory [S1, unofficial].
-   **Performance**: Rendering at 1/3rd resolution (`resolutionScale=3`) significantly reduces CUDA workload, improving frame rates at the cost of visual sharpness [S1, unofficial].
-   **Strengths**: Low latency, high throughput, direct GPU-to-GPU data transfer [S1, unofficial].
-   **Limitations**: Requires CUDA-capable GPU and OpenGL interop support [G].
-   **When to Use**: Real-time volume rendering applications requiring high performance and interactive frame rates [G].

## Background
The CUDA-OpenGL Interop Pipeline is based on the NVIDIA CUDA OpenGL Interoperability API, which allows seamless integration of CUDA compute kernels with OpenGL rendering [G]. The provided implementation demonstrates volume visualization using Qt and CUDA [S1, unofficial].

## Sources
[S1] jacobstern/volume-viz, https://github.com/jacobstern/volume-viz, fetched 2026-10-27 (unofficial)
