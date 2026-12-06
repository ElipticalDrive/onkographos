# Gaussian Rasterization via OpenGL Interop

Also called: CUDA-GL Interop Rasterization, fast-gaussian-rasterization OpenGL backend

## Overview
This method rasterizes 3D Gaussians by uploading sorted Gaussian attributes to an OpenGL Vertex Buffer Object (VBO) via CUDA-OpenGL interop, rendering them as points using a custom GLSL program, and reading the resulting framebuffer back to CUDA memory [S1, unofficial]. It differs from sibling methods like [3D Gaussian Splatting Rasterization (GPU)](13469-3d-gaussian-splatting-rasterization-gpu.md) which implement the forward and backward passes entirely in CUDA; instead, this approach offloads the fragment processing to the GPU driver's OpenGL implementation, using CUDA only for data preparation and result retrieval [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `xyz3`: Tensor of shape $(N, 3)$, Gaussian centers in world space [S1, unofficial].
    *   `cov6`: Tensor of shape $(N, 6)$, Upper-triangular covariance matrix elements for each Gaussian [S1, unofficial].
    *   `rgb3`: Tensor of shape $(N, 3)$, RGB colors [S1, unofficial].
    *   `occ1`: Tensor of shape $(N, 1)$, Opacity values [S1, unofficial].
    *   `raster_settings`: A configuration object containing projection matrices, view matrices, image dimensions, and rendering flags [S1, unofficial].
*   **Outputs:**
    *   `out_color`: Tensor of shape $(H, W, 4)$, RGBA image [S1, unofficial].
    *   `out_depth`: Tensor of shape $(H, W)$, Depth buffer (if enabled) [S1, unofficial].

**Data Structures:**
*   **VBO (Vertex Buffer Object):** A CUDA-registered OpenGL buffer object [S1, unofficial]. Attributes are interleaved in a single contiguous tensor `data` [S1, unofficial]. The layout is defined by `self.attr_sizes` and `self.gl_attr_dtypes` [S1, unofficial]. The vertex buffer is bound with a stride of `attr_size * element_size` [S1, unofficial]. Attributes are assigned to generic vertex attribute indices $0, 1, 2, \dots$ based on the order in `self.attr_sizes` [S1, unofficial].
*   **FrameBuffer Object (FBO):** Contains attachments for color and depth [S1, unofficial].
    *   Color attachment 0: Renderbuffer `rbo_rgba` with internal format `gl_tex_dtype` (e.g., `GL_RGBA8`) [S1, unofficial].
    *   Depth attachment: Renderbuffer `rbo_atth` with internal format `GL_DEPTH_COMPONENT` [S1, unofficial].

**Steps:**
1.  **Concatenation:** Concatenate `xyz3`, `cov6`, `rgb3`, and `occ1` into a single contiguous tensor `data` on the GPU [S1, unofficial].
2.  **View Space Transformation:** Transform Gaussian centers `xyz3` to view space to compute depth for sorting [S1, unofficial]. Using the view matrix $W2C$ (world-to-camera):
    $$
    \text{view} = \text{xyz3} \cdot W2C_{[:3, :3]} + W2C_{[:3, 3]}
    $$
    where $W2C_{[:3, :3]}$ is the upper-left $3 \times 3$ rotation/scaling submatrix and $W2C_{[:3, 3]}$ is the translation vector [S1, unofficial].
3.  **Sorting:** Sort the Gaussian indices by view-space depth (z-component) in descending order (far to near) [S1, unofficial]:
    $$
    \text{idx} = \text{argsort}(\text{view}[:, 2], \text{descending}=\text{True})
    $$
    Reorder the `data` tensor according to `idx` and ensure it is contiguous:
    $$
    \text{data} = \text{data}[\text{idx}].\text{ravel}().\text{contiguous}()
    $$
    Note: Sorting is performed even in solid mode, as noted in the source code [S1, unofficial].
4.  **CUDA-GL Mapping:** Map the CUDA-GL registered VBO resource to obtain its device pointer:
    $$
    (\text{cu\_vbo\_ptr}, \text{cu\_vbo\_size}) = \text{cudaGraphicsResourceGetMappedPointer}(\text{self.cu\_vbo})
    $$
5.  **Data Upload:** Asynchronously copy the sorted `data` tensor to the mapped VBO pointer using `cudaMemcpyAsync` with stream synchronization [S1, unofficial].
6.  **Unmap VBO:** Unmap the VBO resource to allow OpenGL to access it [S1, unofficial].
7.  **Uniform Upload:** Upload rasterization settings (projection, view, focal length, principal point) to OpenGL uniforms [S1, unofficial].
    *   *Pitfall:* If `raster_settings` contains CUDA tensors, they must be detached and moved to CPU for upload, which may cause synchronization stalls [S1, unofficial].
    *   *Coordinate System:* If not in offline rendering, flip the Y and Z axes of the camera-to-world matrix ($C2W$) and adjust the projection matrix $K$ to handle OpenGL's coordinate system differences [S1, unofficial].
8.  **Rendering Setup:**
    *   Bind the Vertex Array Object (VAO) associated with the VBO [S1, unofficial].
    *   If rendering to an offscreen framebuffer (different size or offline mode), bind the FBO, clear buffers, and set viewport/scissor [S1, unofficial].
    *   If rendering to a different viewport, blit the rendered texture to the default framebuffer using `glBlitFramebuffer` with linear filtering [S1, unofficial].
9.  **Draw Call:** Draw the Gaussians as points:
    $$
    \text{glDrawArrays}(\text{GL\_POINTS}, 0, N)
    $$
    where $N$ is the number of Gaussians [S1, unofficial].
10. **Result Retrieval (Offline/Offscreen):**
    *   If offline rendering, map the CUDA-GL registered texture resource [S1, unofficial].
    *   Get the mapped array pointer [S1, unofficial].
    *   Copy the RGBA image data back to a PyTorch tensor using `cudaMemcpy2DFromArrayAsync` [S1, unofficial].

**Parameters:**
*   `raster_settings.image_width`: Width of the output image in pixels [S1, unofficial].
*   `raster_settings.image_height`: Height of the output image in pixels [S1, unofficial].
*   `raster_settings.tanfovx`: Tangent of the horizontal field of view [S1, unofficial].
*   `raster_settings.tanfovy`: Tangent of the vertical field of view [S1, unofficial].
*   `raster_settings.viewmatrix`: 4x4 view matrix (world to camera) [S1, unofficial].
*   `raster_settings.projmatrix`: 4x4 projection matrix [S1, unofficial].
*   `raster_settings.use_depth`: Boolean flag enabling depth rendering [S1, unofficial].
*   `raster_settings.solid_mode`: Boolean flag enabling solid mode rendering [S1, unofficial].
*   `raster_settings.edge_mode`: Boolean flag enabling edge mode rendering [S1, unofficial].

**Pitfalls:**
*   **Synchronization:** Moving CUDA tensors to CPU for OpenGL uniform uploads causes stalls [S1, unofficial].
*   **Coordinate Systems:** OpenGL uses a different coordinate system than typical computer vision pipelines; Y and Z axes must be flipped, and projection matrices adjusted [S1, unofficial].
*   **Interop Failure:** If CUDA-GL interop is unsupported, the method raises a `RuntimeError` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import OpenGL.GL as gl
import pycuda.driver as cuda
import pycuda.gl as cuda_gl

def gaussian_rasterization_opengl(xyz3, cov6, rgb3, occ1, raster_settings):
    """
    Rasterize 3D Gaussians using OpenGL via CUDA-GL interop.
    
    Args:
        xyz3: Tensor (N, 3)
        cov6: Tensor (N, 6)
        rgb3: Tensor (N, 3)
        occ1: Tensor (N, 1)
        raster_settings: Object with attributes: image_width, image_height, 
                         tanfovx, tanfovy, viewmatrix, projmatrix, use_depth, 
                         solid_mode, edge_mode, offline, current_width, current_height,
                         cu_vbo, cu_tex, fbo, vao, shader_program.
                         
    Returns:
        out_color: Tensor (H, W, 4)
        out_depth: Tensor (H, W) or None
    """
    N = xyz3.shape[0]
    w2cT = raster_settings.viewmatrix

    # 1. Concatenate input tensors into a single contiguous tensor
    data = torch.cat([xyz3, cov6, rgb3, occ1], dim=1).contiguous()

    # 2. Transform Gaussian centers to view space for depth sorting
    view = torch.matmul(xyz3, w2cT[:3, :3]) + w2cT[:3, 3]

    # 3. Sort indices by view-space depth (z) descending (far to near)
    idx = torch.argsort(view[:, 2], descending=True)
    data = data[idx].ravel().contiguous()

    # 4. Map the CUDA-GL registered VBO resource to get its device pointer
    cu_vbo_ptr, cu_vbo_size = cuda_gl.cudaGraphicsResourceGetMappedPointer(raster_settings.cu_vbo)

    # 5. Asynchronously copy sorted data to the mapped VBO pointer
    stream = cuda.Stream()
    cuda.cudaMemcpyAsync(cu_vbo_ptr, data.data_ptr(), data.numel() * data.element_size(), cuda.cudaMemcpyKind.cudaMemcpyDeviceToDevice, stream)
    stream.synchronize()

    # 6. Unmap the VBO resource to allow OpenGL access
    cuda_gl.cudaGraphicsUnmapResources(raster_settings.cu_vbo)

    # 7. Upload rasterization settings to OpenGL uniforms
    # Detach and move CUDA tensors to CPU to avoid synchronization stalls
    proj = raster_settings.projmatrix.detach().cpu().numpy()
    view_mat = raster_settings.viewmatrix.detach().cpu().numpy()
    fx = raster_settings.tanfovx * raster_settings.image_width / 2.0
    fy = raster_settings.tanfovy * raster_settings.image_height / 2.0
    px = raster_settings.image_width / 2.0
    py = raster_settings.image_height / 2.0

    gl.glUseProgram(raster_settings.shader_program)
    gl.glUniformMatrix4fv(gl.glGetUniformLocation(raster_settings.shader_program, "proj"), 1, gl.GL_FALSE, proj)
    gl.glUniformMatrix4fv(gl.glGetUniformLocation(raster_settings.shader_program, "view"), 1, gl.GL_FALSE, view_mat)
    gl.glUniform1f(gl.glGetUniformLocation(raster_settings.shader_program, "focal_x"), fx)
    gl.glUniform1f(gl.glGetUniformLocation(raster_settings.shader_program, "focal_y"), fy)
    gl.glUniform1f(gl.glGetUniformLocation(raster_settings.shader_program, "pp_x"), px)
    gl.glUniform1f(gl.glGetUniformLocation(raster_settings.shader_program, "pp_y"), py)

    # 8. Setup offscreen framebuffer if needed
    if raster_settings.offline or (raster_settings.image_width != raster_settings.current_width or raster_settings.image_height != raster_settings.current_height):
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, raster_settings.fbo)
        gl.glViewport(0, 0, raster_settings.image_width, raster_settings.image_height)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)

    # 9. Bind VAO and draw Gaussians as points
    gl.glBindVertexArray(raster_settings.vao)
    gl.glDrawArrays(gl.GL_POINTS, 0, N)

    # 10. Retrieve results
    out_color = None
    out_depth = None

    if raster_settings.offline:
        # Map the CUDA-GL registered texture resource
        cuda_gl.cudaGraphicsMapResources(raster_settings.cu_tex)
        tex_ptr = cuda_gl.cudaGraphicsResourceGetMappedPointer(raster_settings.cu_tex)
        # Copy RGBA image data back to a PyTorch tensor
        out_color = torch.empty(raster_settings.image_height, raster_settings.image_width, 4, dtype=torch.uint8, device='cuda')
        cuda.cudaMemcpy2DFromArrayAsync(out_color.data_ptr(), out_color.stride(0), tex_ptr, 0, 4, raster_settings.image_width, raster_settings.image_height, cuda.cudaMemcpyKind.cudaMemcpyDeviceToDevice, stream)
        stream.synchronize()
    else:
        # Blit rendered texture to default framebuffer if viewport differs
        if raster_settings.image_width != raster_settings.current_width or raster_settings.image_height != raster_settings.current_height:
            gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, raster_settings.fbo)
            gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, 0)
            gl.glBlitFramebuffer(0, 0, raster_settings.image_width, raster_settings.image_height, 0, 0, raster_settings.current_width, raster_settings.current_height, gl.GL_COLOR_BUFFER_BIT, gl.GL_LINEAR)
        # Read pixels back to CPU
        pixels = gl.glReadPixels(0, 0, raster_settings.image_width, raster_settings.image_height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        out_color = torch.frombuffer(pixels, dtype=torch.uint8).view(raster_settings.image_height, raster_settings.image_width, 4).float() / 255.0
        out_color = torch.flip(out_color, [0])

    return out_color, out_depth
```

## Subtopics

### FastGS Residual Pyramid Rendering
Uses a residual pyramid structure for multi-scale rendering [G]. Choose when memory bandwidth is a bottleneck and multi-resolution details are needed [G]. [FastGS Residual Pyramid Rendering](13487-fastgs-residual-pyramid-rendering.md)

### MiniGS Auxiliary & Depth Rendering Interface
Provides interfaces for auxiliary outputs like depth and normals alongside the main color pass [G]. Choose when auxiliary geometry information is required [G]. [MiniGS Auxiliary & Depth Rendering Interface](13963-minigs-auxiliary-depth-rendering-interface.md)

### GaussianRasterizer_w_pose
Integrates pose estimation directly into the rasterization wrapper [G]. Choose when joint optimization of geometry and camera pose is required [G]. [GaussianRasterizer_w_pose](15269-gaussianrasterizer-w-pose.md)

### PyTorch Rasterization Wrapper
A generic PyTorch wrapper that may abstract over different backends [G]. Choose when backend agnosticism is preferred [G]. [PyTorch Rasterization Wrapper](18512-pytorch-rasterization-wrapper.md)

## Operating characteristics
*   **Time Complexity:** Dominated by the sorting step $O(N \log N)$ and the OpenGL draw call, which is $O(N)$ in terms of vertex processing but depends on the fragment shader complexity and fill rate [S1, unofficial]. The CUDA-GL interop overhead adds latency for data transfer and synchronization [S1, unofficial].
*   **Memory Complexity:** Requires storage for the VBO (size proportional to $N \times \text{attr\_size}$) and the FBO attachments (size proportional to $H \times W$) [S1, unofficial].
*   **Performance:** Performance is hardware-dependent, relying on the GPU's OpenGL driver efficiency [S1, unofficial].
*   **Strengths:** Leverages optimized OpenGL drivers; easier to implement if CUDA kernel development is difficult; supports standard OpenGL features like blending and depth testing [S1, unofficial].
*   **Limitations:** Requires CUDA-GL interop support; synchronization stalls when moving data between CUDA and OpenGL contexts; coordinate system conversion overhead; less flexible than custom CUDA for differentiable rendering gradients (often requires approximations or external libraries like `diff_point_rasterization`) [S1, unofficial].
*   **When to Use:** When CUDA-GL interop is available and a quick implementation is needed; when leveraging existing OpenGL pipelines; when custom CUDA kernel development is not feasible [S1, unofficial].
*   **When Not to Use:** When maximum performance is required and custom CUDA kernels can be optimized; when CUDA-GL interop is unsupported; when precise control over differentiable gradients is needed without approximation [S1, unofficial].

## Background
This method is part of the "fast-gaussian-rasterization" project, an unofficial implementation of 3D Gaussian Splatting rendering [S1, unofficial]. It was developed to provide an alternative to pure CUDA rasterization by utilizing OpenGL's point sprite capabilities, potentially simplifying the rendering pipeline for certain hardware configurations or software ecosystems [S1, unofficial].

## Sources
[S1] dendenxu/fast-gaussian-rasterization, https://github.com/dendenxu/fast-gaussian-rasterization, fetched 2026-10-26 (unofficial)
