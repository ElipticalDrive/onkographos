# CUDA-OpenGL Interop Pipeline

Also called: CUDA GL interop rendering, CUDA-OpenGL Interop Volume Rendering Pipeline

## Overview
The CUDA-OpenGL Interop Pipeline executes volume ray-casting computations in CUDA kernels while utilizing OpenGL for display and interaction [S1, unofficial]. It integrates CUDA compute capabilities with the OpenGL rendering pipeline through resource sharing [S1, unofficial]. This approach differs from pure OpenGL fragment shader implementations by offloading the heavy ray-marching loop to CUDA [G].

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
1.  **Resource Registration**: In `resizeGL`, allocate `resultBuffer` and `resultTexture` [S1, unofficial]. Register them with CUDA via `registerCudaResources(framebuffers[0]->texture(), framebuffers[1]->texture(), resultBuffer)` to enable direct access [S1, unofficial].
2.  **CUDA Execution**: If `renderingDirty` is true, call `runCuda(width/resolutionScale, height/resolutionScale, sliceParams, cameraParams, shadingParams, m_volumeArray)` to render directly into the pixel unpack buffer [S1, unofficial].
3.  **Ray Marching & Compositing**: For each pixel, compute ray origin and direction from camera matrices [G]. Iterate along the ray, sampling `texVolume` and applying the transfer function [S1, unofficial]. Update accumulated color $C'$ and opacity $\alpha'$ using front-to-back compositing:
    $$
    C'_{i} = C'_{i-1} + (1 - \alpha'_{i-1}) \alpha_i C_i
    $$
    $$
    \alpha'_{i} = \alpha'_{i-1} + (1 - \alpha'_{i-1}) \alpha_i
    $$
    Terminate early when $\alpha' \ge 0.95$ [G]. Apply Phong shading if enabled by sampling neighboring voxels for normals [S1, unofficial].
4.  **OpenGL Display**: Copy CUDA buffer contents to `resultTexture` using `glTexSubImage2D` with a NULL data pointer [S1, unofficial]. Bind the `screen` shader, set the texture uniform, clear buffers, and draw a full-screen quad [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard OpenGL/CUDA API stubs for self-containment [G]
GL_TEXTURE_2D = 0x0DE1
GL_BGRA = 0x860E
GL_UNSIGNED_BYTE = 0x1401
screen_shader = "screen_shader"

def allocate_pixel_unpack_buffer(w, h): return [0] * (w * h * 4)
def allocate_texture_2d(w, h, fmt, pix_fmt, typ): return {"w": w, "h": h, "fmt": fmt}
def register_cuda_resources(tex, buf): pass
def launch_kernel(func, grid, *args): func(*args)
def glTexSubImage2D(target, level, x, y, width, height, format, type, data): pass
def bind_shader(shader): pass
def set_uniform(shader, name, tex): pass
def clear_framebuffer(): pass
def draw_fullscreen_quad(): pass
def compute_ray_origin(x, y, w, h, params): return [0.0, 0.0, 0.0]
def compute_ray_direction(x, y, w, h, params): return [0.0, 0.0, 1.0]
def compute_step_size(dir, vol): return 1.0
def add_vectors(a, b): return [a[i] + b[i] for i in range(3)]
def scale_vector(v, s): return [v[i] * s for i in range(3)]
def in_bounds(pos, vol): return 0.0 <= pos[0] < 1.0 and 0.0 <= pos[1] < 1.0 and 0.0 <= pos[2] < 1.0
def sample_volume(vol, pos): return 0.5
def clamp(val, min_val, max_val): return max(min_val, min(val, max_val))

def run_cuda_pipeline(width, height, resolution_scale, volume_array, transfer_func, camera_params, shading_enabled):
    scaled_w = width // resolution_scale
    scaled_h = height // resolution_scale
    max_steps = 100  # Fixed iteration limit for ray marching [G]
    rendering_dirty = True  # Flag indicating render state change [G]

    # 1. Resource Registration: Allocate resultBuffer and resultTexture in resizeGL, then register with CUDA [S1, unofficial]
    result_buffer = allocate_pixel_unpack_buffer(scaled_w, scaled_h)
    result_texture = allocate_texture_2d(scaled_w, scaled_h, fmt="GL_RGBA8", pix_fmt="GL_BGRA", typ="GL_UNSIGNED_BYTE")
    register_cuda_resources(result_texture, result_buffer)

    # 2. CUDA Execution
    if rendering_dirty:
        # Launch CUDA kernel with grid/block dimensions matching scaled resolution [S1, unofficial]
        launch_kernel(run_cuda_kernel, (scaled_w, scaled_h), volume_array, transfer_func, camera_params, shading_enabled, max_steps, result_buffer)

    # 3. OpenGL Display: Copy CUDA buffer to GL texture using glTexSubImage2D with NULL pointer [S1, unofficial]
    glTexSubImage2D(target=GL_TEXTURE_2D, level=0, x=0, y=0, width=scaled_w, height=scaled_h, format=GL_BGRA, type=GL_UNSIGNED_BYTE, data=None)
    bind_shader(screen_shader)
    set_uniform(screen_shader, "texture", result_texture)
    clear_framebuffer()
    draw_fullscreen_quad()

def run_cuda_kernel(scaled_w, scaled_h, volume_array, transfer_func, camera_params, shading_enabled, max_steps, result_buffer):
    # Standard CUDA thread indexing [G]
    x = (blockIdx.x * blockDim.x) + threadIdx.x
    y = (blockIdx.y * blockDim.y) + threadIdx.y
    if x >= scaled_w or y >= scaled_h:
        return

    # Compute ray parameters from camera matrices [G]
    ray_origin = compute_ray_origin(x, y, scaled_w, scaled_h, camera_params)
    ray_dir = compute_ray_direction(x, y, scaled_w, scaled_h, camera_params)
    step_size = compute_step_size(ray_dir, volume_array)

    accum_color = [0.0, 0.0, 0.0]
    accum_alpha = 0.0
    t = 0.0

    # Ray marching loop [G]
    for _ in range(max_steps):
        if accum_alpha >= 0.95:
            break
        pos = add_vectors(ray_origin, scale_vector(ray_dir, t))

        # Bounds check [G]
        if not in_bounds(pos, volume_array):
            break

        # Sample volume (normalized float read mode converts 8-bit to [0.0, 1.0]) [S1, unofficial]
        scalar = sample_volume(volume_array, pos)

        # Transfer function lookup [S1, unofficial]
        idx = clamp(int(scalar * 255), 0, 255)
        tf_color = transfer_func[idx]

        alpha = tf_color[3]
        color = tf_color[:3]

        # Front-to-back compositing [G]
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
-   **Texture Format Mismatch**: The result texture is defined with `GL_BGRA` format, but `glTexSubImage2D` is called with `GL_RGBA` in the reference implementation [S1, unofficial]. This relies on implicit driver conversion or specific CUDA GL interop behavior [S1, unofficial]. For strict compliance, `GL_BGRA` should be used in the sub-image call [S1, unofficial].
-   **Precision**: Using `unsigned char` for volume data and normalized float read mode limits precision to 8-bit [S1, unofficial].
-   **Boundary Checks**: Ensure ray marching loop includes bounds checking to prevent out-of-bounds texture access [G].

## Operating characteristics
-   **Time Complexity**: $O(W \cdot H \cdot D / \text{resolutionScale}^2)$, where $W, H$ are screen dimensions, $D$ is ray steps, and `resolutionScale` reduces pixel count [G].
-   **Memory Complexity**: $O(W \cdot H \cdot 4 / \text{resolutionScale}^2)$ bytes for the result buffer, plus volume texture memory [S1, unofficial].
-   **Performance**: Rendering at 1/3rd resolution (`resolutionScale=3`) significantly reduces CUDA workload, improving frame rates at the cost of visual sharpness [S1, unofficial].
-   **Strengths**: Direct GPU-to-GPU data transfer via registered resources [S1, unofficial].
-   **Limitations**: Requires CUDA-capable GPU and OpenGL interop support [G].
-   **When to Use**: Real-time volume rendering applications requiring high performance and interactive frame rates [G].

## Background
The CUDA-OpenGL Interop Pipeline is based on the NVIDIA CUDA OpenGL Interoperability API, which allows seamless integration of CUDA compute kernels with OpenGL rendering [G]. The provided implementation demonstrates volume visualization using Qt and CUDA [S1, unofficial].

## Sources
[S1] jacobstern/volume-viz, https://github.com/jacobstern/volume-viz, fetched 2026-10-27 (unofficial)
