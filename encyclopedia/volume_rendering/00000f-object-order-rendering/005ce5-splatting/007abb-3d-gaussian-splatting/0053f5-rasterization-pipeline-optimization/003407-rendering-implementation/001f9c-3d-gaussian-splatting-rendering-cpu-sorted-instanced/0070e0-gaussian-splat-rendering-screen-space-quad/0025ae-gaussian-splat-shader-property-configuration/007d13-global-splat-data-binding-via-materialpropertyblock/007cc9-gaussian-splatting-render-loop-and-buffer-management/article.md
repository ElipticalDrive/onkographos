# Gaussian Splatting Render Loop and Buffer Management

Also called: GPU Buffer Updates, Renderer Loop

## Overview
The render loop orchestrates per-frame synchronization between the CPU and GPU for 3D Gaussian Splatting, managing camera tracking, updating global GPU buffers, and submitting the render pass [S1, unofficial]. It ensures view and projection matrices, lighting, and screen dimensions are updated before rasterization, and triggers index buffer updates when camera movement exceeds a threshold [S1, unofficial].

## How it works
**Inputs:** Camera parameters (position, orientation, FOV, aspect ratio, near/far planes), previous frame’s camera state, global bind group layout, GPU device, and command encoder [S1, unofficial].
**Outputs:** Submitted GPU commands for the current frame [S1, unofficial].

**Data Structures:**
* Light Data Buffer: `Float32Array` where each light occupies `FLOATS_PER_LIGHT` floats with layout `[x, y, z, padding]` [S1, unofficial].
* Screen Size Buffer: `Float32Array` of size 4 containing `[width, height, 0, 0]` [S1, unofficial].
* Staging Buffers: Temporary CPU-mappable buffers used to transfer data to GPU buffers [S1, unofficial].
* Basis Buffer: Stores transformed basis vectors for Gaussian splats, updated using view and projection matrices [S1, unofficial].
* Splat Index Buffer: Stores sorted order of splats, updated if camera position changes significantly [S1, unofficial].

**Steps:**
1. Calculate view matrix from camera position and orientation, and projection matrix using perspective FOV, aspect ratio, near plane, and far plane [S1, unofficial].
2. Check if camera position has changed significantly using `vec3.equalsApproximately` [S1, unofficial].
3. If the position has changed significantly, flag that the splat index order needs updating [S1, unofficial].
4. Write view, projection, light, and screen size data to staging buffers using `mapAsync`, set data, and `unmap` [S1, unofficial].
5. Copy data from staging buffers to actual GPU buffers using `copyBufferToBuffer` commands in a command encoder [S1, unofficial].
6. Update the basis buffer for Gaussian splats using projection and view matrices [S1, unofficial].
7. If camera tracking indicates order change, update the splat index buffer [S1, unofficial].
8. Begin render pass, call `gaussianSplats.render` with the render pass and global bind group, then end render pass [S1, unofficial].
9. Submit commands to the GPU queue and destroy temporary buffers (`basisUpdateBuffer`, `splatIndexBuffer`) after work submission [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_loop(device, camera, previous_camera, global_bind_group, command_encoder):
    # 1. Calculate view and projection matrices
    view_matrix = calculate_view_matrix(camera.position, camera.orientation)
    projection_matrix = calculate_projection_matrix(camera.fov, camera.aspect, camera.near, camera.far)

    # 2. Check camera position change
    camera_changed = not vec3_equals_approximately(camera.position, previous_camera.position)
    if camera_changed:
        flag_splat_order_update()

    # 3. Write data to staging buffers
    staging_view_buffer = create_staging_buffer(device, view_matrix)
    staging_proj_buffer = create_staging_buffer(device, projection_matrix)
    staging_light_buffer = create_staging_buffer(device, light_data_array)
    staging_screen_buffer = create_staging_buffer(device, [canvas.width, canvas.height, 0, 0])

    # 4. Copy staging buffers to GPU buffers
    command_encoder.copy_buffer_to_buffer(staging_view_buffer, 0, view_buffer, 0, view_buffer.size)
    command_encoder.copy_buffer_to_buffer(staging_proj_buffer, 0, proj_buffer, 0, proj_buffer.size)
    command_encoder.copy_buffer_to_buffer(staging_light_buffer, 0, light_buffer, 0, light_buffer.size)
    command_encoder.copy_buffer_to_buffer(staging_screen_buffer, 0, screen_buffer, 0, screen_buffer.size)

    # 5. Update basis buffer
    update_basis_buffer(device, command_encoder, view_matrix, projection_matrix)

    # 6. Update splat index buffer if camera changed
    if camera_changed:
        update_splat_index_buffer(device, command_encoder, view_matrix, projection_matrix)

    # 7. Render pass
    render_pass_descriptor = create_render_pass_descriptor()
    render_pass = command_encoder.begin_render_pass(render_pass_descriptor)
    gaussian_splats_render(render_pass, global_bind_group)
    render_pass.end()

    # 8. Submit and destroy temporary buffers
    command_encoder.submit()
    device.destroy_buffer(basisUpdateBuffer)
    device.destroy_buffer(splatIndexBuffer)

# Helper definitions [G]
def calculate_view_matrix(pos, orient):
    return standard_view_matrix(pos, orient)
def calculate_projection_matrix(fov, aspect, near, far):
    return standard_perspective_matrix(fov, aspect, near, far)
def vec3_equals_approximately(a, b, threshold=1e-6):
    return all(abs(a[i] - b[i]) < threshold for i in range(3))
def create_staging_buffer(device, data):
    buf = device.create_buffer(size=len(data) * 4, usage=GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC)
    buf.map_async()
    buf.set_data(data)
    buf.unmap()
    return buf
def create_render_pass_descriptor():
    return {'color_attachments': [], 'depth_stencil_attachment': None}
def gaussian_splats_render(render_pass, bind_group):
    render_pass.set_bind_group(0, bind_group)
    render_pass.draw(...)
```

**Parameters:**
* `FLOATS_PER_LIGHT`: Number of floats per light entry. Not given in the sources.
* `vec3.equalsApproximately` threshold: Not given in the sources.

**Edge Cases and Pitfalls:**
Not given in the sources.

## Operating characteristics
* Time Complexity: Not given in the sources.
* Memory Complexity: Not given in the sources.
* Measured Performance: Not given in the sources.
* Scaling: Not given in the sources.
* Strengths: Not given in the sources.
* Limitations: Not given in the sources.
* When to Use: Not given in the sources.
* When Not to Use: Not given in the sources.

## Background
The method is derived from an unofficial WebGPU implementation of 3D Gaussian Splatting that manages buffer synchronization and render submission [S1, unofficial]. Specific history or development timeline is not given in the sources.

## Sources
[S1] XxAdi101xX/3D-Gaussian-Splatting, https://github.com/XxAdi101xX/3D-Gaussian-Splatting, fetched 2026-12-26 (unofficial)
