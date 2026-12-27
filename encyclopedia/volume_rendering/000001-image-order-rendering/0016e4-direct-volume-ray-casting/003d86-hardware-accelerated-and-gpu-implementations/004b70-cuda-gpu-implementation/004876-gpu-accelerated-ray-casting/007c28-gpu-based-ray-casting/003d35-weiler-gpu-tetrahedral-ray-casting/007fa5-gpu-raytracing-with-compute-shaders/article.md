# GPU Raytracing with Compute Shaders

Also called: Compute Shader Raytracing, OpenGL Compute Shader Raytracing

## Overview
This method implements a rendering pipeline that uses OpenGL Compute Shaders to perform raytracing on the GPU, writing results to a framebuffer texture, and then displaying it via a full-screen quad [S1, unofficial]. It differs from hardware-accelerated ray tracing by relying on explicit shader-based intersection logic rather than dedicated hardware traversal units [G]. It builds on [Weiler GPU Tetrahedral Ray Casting](9431-weiler-gpu-tetrahedral-ray-casting.md) by generalizing the traversal and compositing to arbitrary primitives and lighting models via compute shader dispatch.

## How it works
### Inputs and Outputs
*   **Inputs**: Scene data including objects (cubes), materials, and lights (point and directional); camera parameters (position, look direction, up vector, right vector, and tangent of FOV for X and Y axes) [S1, unofficial].
*   **Outputs**: A 2D framebuffer texture containing the final rendered image [S1, unofficial].

### Data Structures
Scene data is uploaded to the GPU using Storage Buffer Objects (SSBOs) with 16-byte alignment requirements [S1, unofficial]. The layout is defined by the following C++ structures:
1.  **PointLight**: `position` (`glm::vec4`), `color` (`glm::vec4`), `attenuation` (`glm::vec4`) [S1, unofficial].
2.  **DirectionalLight**: `direction` (`glm::vec4`), `color` (`glm::vec4`), `attenuation` (`glm::vec4`) [S1, unofficial].
3.  **Cube**: `transMat` (`glm::mat4`), `halfSize` (`float`) [S1, unofficial].
4.  **Material**: `diffuse` (`glm::vec4`), `specularity` (`glm::vec4`), `emission` (`glm::vec4`), `shininess` (`float`) [S1, unofficial].
5.  **Object**: `c` (`Cube`), `material_index` (`int[6]`), `mass` (`float`) [S1, unofficial].
6.  **Scene**: `objects` (`std::vector<Object>`), `pointLights` (`std::vector<PointLight>`), `directionalLights` (`std::vector<DirectionalLight>`), `materials` (`std::vector<Material>`) [S1, unofficial].

The framebuffer is a 2D texture with format `GL_RGBA32F`, dimensions `_width` × `_height`, used as a writable image in the compute shader [S1, unofficial].

### Parameters
*   `_maxRayDepth`: Maximum recursion depth for rays. Typical value: 5 [S1, unofficial].
*   `_bias`: Ray offset bias to prevent self-intersection. Typical value: $10^{-4}$ [S1, unofficial].

### Steps
1.  **Initialize Scene Data**: Upload objects, materials, and lights to the GPU storage buffers using alignment offsets for objects, materials, and lights [S1, unofficial].
2.  **Bind Compute Shader**: Bind the compute shader program and set camera uniforms (position, look direction, up vector, right vector, and tangent of FOV for X and Y axes) [S1, unofficial].
3.  **Bind Framebuffer Texture**: Bind the framebuffer texture as a writable image at binding point 0 using `glBindImageTexture(0, this->_tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F)` [S1, unofficial].
4.  **Calculate Work Group Dimensions**: Round up the image width and height to the next power of two using a `nextPowerOfTwo` utility function, then divide by the shader's work group size [S1, unofficial].
5.  **Dispatch Compute Shader**: Dispatch the compute shader with the calculated work group dimensions [S1, unofficial].
6.  **Memory Barrier**: Insert a memory barrier for shader image access using `glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)` [S1, unofficial].
7.  **Display Result**: Bind the framebuffer texture to a 2D texture unit, bind a full-screen quad VAO, and draw 6 triangles [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard OpenGL constants
GL_FALSE = 0
GL_WRITE_ONLY = 0x88B9
GL_RGBA32F = 0x8814
GL_SHADER_IMAGE_ACCESS_BARRIER_BIT = 0x00000004
GL_TEXTURE0 = 0x84C0
GL_TEXTURE_2D = 0x0DE1
GL_TRIANGLES = 0x0004

class GL:
    @staticmethod
    def use_program(shader_id): pass
    @staticmethod
    def set_uniform(shader_id, name, value): pass
    @staticmethod
    def bind_image_texture(binding, image, level, layered, layer, access, format): pass
    @staticmethod
    def dispatch_compute(x, y, z): pass
    @staticmethod
    def memory_barrier(mask): pass
    @staticmethod
    def active_texture(unit): pass
    @staticmethod
    def bind_texture(target, texture): pass
    @staticmethod
    def draw_arrays(mode, first, count): pass

def next_power_of_two(n):
    if n == 0:
        return 1
    p = 1
    while p < n:
        p <<= 1
    return p

def step(scene_data, camera, gl, compute_shader, quad_shader, framebuffer_texture, width, height, work_group_size_x, work_group_size_y):
    # 1. Bind compute shader and set camera uniforms
    gl.use_program(compute_shader)
    gl.set_uniform(compute_shader, "camera_position", camera.position)
    gl.set_uniform(compute_shader, "camera_look", camera.look_direction)
    gl.set_uniform(compute_shader, "camera_up", camera.up_vector)
    gl.set_uniform(compute_shader, "camera_right", camera.right_vector)
    gl.set_uniform(compute_shader, "fov_tan_x", camera.tan_fov_x)
    gl.set_uniform(compute_shader, "fov_tan_y", camera.tan_fov_y)

    # 2. Bind framebuffer texture as writable image at binding point 0
    gl.bind_image_texture(0, framebuffer_texture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F)

    # 3. Calculate work group dimensions
    worksize_x = next_power_of_two(width)
    worksize_y = next_power_of_two(height)
    num_groups_x = worksize_x // work_group_size_x
    num_groups_y = worksize_y // work_group_size_y

    # 4. Dispatch compute shader
    gl.dispatch_compute(num_groups_x, num_groups_y, 1)

    # 5. Memory barrier
    gl.memory_barrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)

    # 6. Render result
    gl.use_program(quad_shader)
    gl.active_texture(GL_TEXTURE0)
    gl.bind_texture(GL_TEXTURE_2D, framebuffer_texture)
    gl.draw_arrays(GL_TRIANGLES, 0, 6)
```

### Edge Cases and Pitfalls
*   **Precision**: The use of `GL_RGBA32F` ensures sufficient precision for color values, but ray intersection calculations must handle floating-point inaccuracies, mitigated by the `_bias` parameter [S1, unofficial].
*   **Boundaries**: Work group dimensions are calculated by rounding up to the next power of two, which may result in more work groups than strictly necessary for non-power-of-two resolutions [S1, unofficial].
*   **Self-Intersection**: The `_bias` parameter ($10^{-4}$) is critical to prevent rays from intersecting the primitive they just hit due to floating-point errors [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial].
*   **Measured Performance**: Not given in the sources [S1, unofficial].
*   **Scaling**: Performance scales linearly with image resolution and ray depth [S1, unofficial]. The use of power-of-two work group sizing may lead to inefficiencies for non-power-of-two resolutions [S1, unofficial].
*   **Strengths**: Flexible intersection logic; works on older GPUs without hardware ray tracing support; full control over the rendering pipeline [G].
*   **Limitations**: No hardware-accelerated BVH traversal; manual management of scene data alignment and buffer uploads; potential overhead from power-of-two work group sizing [S1, unofficial].
*   **When to use**: Educational purposes, custom rendering algorithms, or environments lacking dedicated ray tracing hardware [G].
*   **When not**: When maximum performance is required for large scenes with complex geometry; hardware ray tracing is preferred [G].

## Background
This method is described in the unofficial repository `rt_vox` by Tristan Deborde [S1, unofficial]. It represents a practical implementation of GPU ray tracing using OpenGL Compute Shaders, demonstrating the integration of scene data upload, compute shader dispatch, and framebuffer display [S1, unofficial]. It builds on the concepts of GPU-based ray casting but extends them to general primitives and lighting [S1, unofficial].

## Sources
[S1] tristandeborde/rt_vox, https://github.com/tristandeborde/rt_vox, fetched 2026-11-05 (unofficial)
