# CUDA-OpenGL Interoperability

Also called: CUDA-GL Interop, CUDA-OpenGL Interop for Framebuffer Writing, CUDA-to-OpenGL PBO write, EGL offline rendering, OpenGL-CUDA Interoperability via Pixel Buffer Object (PBO), PBO-based rendering

## Overview
CUDA-OpenGL Interoperability is a method for sharing GPU memory between CUDA computational kernels and the OpenGL rendering pipeline without CPU-mediated data transfers [S2][S5, unofficial][S6]. It solves the bottleneck of CPU-mediated data transfers and API overhead by allowing CUDA kernels to write directly to OpenGL resources such as Pixel Buffer Objects (PBOs) or textures, enabling zero-copy data sharing between simulation and rendering [S2, S6][S9, unofficial]. Unlike traditional raster engines that rely on CPU-issued draw calls, this method eliminates the host bottleneck by uploading parameter arrays directly to device memory [S2, S6].

## How it works
The method establishes a bidirectional link between a CUDA context and an OpenGL context by registering OpenGL resources as CUDA graphics resources [S8, unofficial]. The core workflow involves registration, mapping, kernel execution, and unmapping [S4, S7, S8, unofficial].

### Inputs and Outputs
*   **Inputs:** OpenGL resource ID (Texture ID, PBO ID, or VBO ID), OpenGL target type (e.g., `GL_TEXTURE_2D`, `GL_TEXTURE_3D`, `GL_PIXEL_BUFFER`), and CUDA flags (e.g., `cudaGraphicsRegisterFlagsSurfaceLoadStore`) [S4, S10, unofficial].
*   **Outputs:** A CUDA graphics resource handle (`cudaGraphicsResource_t`), a CUDA array view (`cudaArray_t`), or a device pointer (`void*`) accessible to CUDA kernels [S4, S8, S10, unofficial].

### Data Structures
The implementation relies on the following CUDA API structures and types:
*   `cudaGraphicsResource_t`: Handle returned by registration functions.
*   `cudaResourceDesc`: Structure describing the resource type (e.g., `cudaResourceTypeArray`, `cudaResourceTypeLinear`).
*   `cudaArray_t`: Mapped view of the OpenGL texture or buffer, used for texture/surface sampling.
*   `cudaSurfaceObject_t`: Object created from a `cudaArray_t` to allow write access from kernels.

### Steps
1.  **Register:** Call `cudaGraphicsGLRegisterImage` for textures or `cudaGraphicsGLRegisterBuffer` for PBOs/VBOs [S4, S10, unofficial].
2.  **Map:** Before kernel execution, map the resource to gain CUDA access [S7, unofficial]. For textures, call `cudaGraphicsMapResources(1, &resource)` and retrieve the mapped array via `cudaGraphicsSubResourceGetMappedArray(&array, resource, 0, 0)` [S4, S8, unofficial]. For buffers, call `cudaGraphicsMapResources(1, &resource)` then `cudaGraphicsResourceGetMappedPointer(&ptr, &bytes, resource)` [S10, unofficial].
3.  **Bind (Optional):** If writing to a texture via surface objects, bind the array to a surface object [S7, unofficial]. Initialize `cudaResourceDesc` with `resType = cudaResourceTypeArray` and `res.array.array = array`, then call `cudaCreateSurfaceObject(&surface, &description)` [S4, unofficial]. Alternatively, bind to a texture object for reading via `cudaBindTextureToArray(textureObj, array, channelDesc)` [S7, unofficial].
4.  **Execute:** Launch the CUDA kernel to read from or write to the mapped array/surface/pointer [S4, S8, unofficial]. Example: `volumeRendererKernel<<<grid_dim, block_dim>>>(...)` [S7, unofficial].
5.  **Unmap:** After kernel completion, unmap the resource to release CUDA access and allow OpenGL to use it [S8, unofficial]. Call `cudaGraphicsUnmapResources(1, &resource)` [S7, unofficial].
6.  **Display:** Bind the PBO as a texture in OpenGL and render a full-screen quad or use an FBO to display the result [S2, S6]. If the resource was an FBO-attached texture, it is already in the framebuffer [S3, unofficial]. Use EGL to create an off-screen context if no native OpenGL window is available [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Helper definitions for CUDA-OpenGL interop operations
def register_gl_resource(gl_id, target, flags):
    # Registers an OpenGL resource (texture or buffer) with CUDA graphics interop
    return cuda_graphics_register(gl_id, target, flags)

def map_resource_to_cuda(resource):
    # Maps the registered resource to the CUDA address space
    cuda_graphics_map(1, resource)
    return cuda_graphics_get_mapped_array(resource, 0, 0)

def create_surface_from_array(cuda_array):
    # Creates a CUDA surface object for direct kernel writes
    desc = cuda_resource_desc()
    desc.resType = cudaResourceTypeArray
    desc.res.array.array = cuda_array
    return cuda_create_surface(desc)

def unmap_resource(resource):
    # Releases CUDA access to the resource
    cuda_graphics_unmap(1, resource)

def synchronize_cuda():
    # Blocks until all preceding CUDA calls complete
    cuda_device_sync()

def cuda_opengl_interop_pipeline(gl_texture_id, width, height, depth, kernel_func, grid_dim, block_dim):
    # 1. Register OpenGL 3D texture with CUDA graphics interop
    resource = register_gl_resource(gl_texture_id, GL_TEXTURE_3D, cudaGraphicsRegisterFlagsSurfaceLoadStore)
    
    # 2. Map resource to CUDA address space
    cuda_array = map_resource_to_cuda(resource)
    
    # 3. Create surface object for direct writes
    surface = create_surface_from_array(cuda_array)
    
    # 4. Execute kernel
    kernel_func<<<grid_dim, block_dim>>>(surface)
    synchronize_cuda()
    
    # 5. Unmap resource
    unmap_resource(resource)
    
    return cuda_array, surface
```

### Parameters
*   **Block Dimension:** Typically `dim3(16, 16, 1)` for 2D image writing [S7, unofficial].
*   **Grid Dimension:** Calculated as `(Width + block_dim.x) / block_dim.x` for x, `(Height + block_dim.y) / block_dim.y` for y, and 1 for z [S7, unofficial].
*   **Interpolation Filter:** A Hamming windowed-sinc interpolation filter with width 5 is used to minimize artifacts when resampling [S5, unofficial].
*   **Zero-Padding:** 100% zero-padding increases memory requirements by a factor of 8 but suppresses overlapping artifacts [S5, unofficial].

### Edge Cases and Pitfalls
*   **Context Switching:** Direct access to CUDA address space memory from OpenGL is not possible; data must be transferred via shared buffers like PBOs [S5, unofficial].
*   **Synchronization:** Accessing mapped VBO memory with OpenGL before unmapping causes program failure [S10, unofficial]. Always call `cudaDeviceSynchronize()` or use CUDA events to ensure kernel completion before unmapping [S8, unofficial].
*   **Error Handling:** If `cudaGraphicsSubResourceGetMappedArray` fails, the surface object is not created, preventing kernel launch; check `cudaSuccess` before creating surfaces [S4, unofficial].
*   **Platform Support:** WSL and macOS are not supported due to lack of CUDA-OpenGL interop support [S3, unofficial].
*   **Performance:** Reading device memory via global memory is less performant than via texture fetches due to texture cache optimization for 2D spatial locality [S5, unofficial].

## Subtopics

### [Bindless Textures in CUDA](1980-bindless-textures-in-cuda.md)
Manages texture data directly from CUDA kernels without per-frame binding overhead, solving performance bottlenecks of traditional interop.

### [CUDA-OpenGL Interop Surface Write](2228-cuda-opengl-interop-surface-write.md)
Allows CUDA kernels to write directly to OpenGL 3D textures using surface objects, avoiding intermediate buffers.

### [PBO to Texture Copy for Display](11082-pbo-to-texture-copy-for-display.md)
Transfers rendered images from a CUDA-registered PBO to an OpenGL texture for display, avoiding CPU copies.

## Operating characteristics
*   **Time Complexity:** Eliminates CPU-GPU data transfer overhead. The pure GPU implementation outperformed hybrid (CPU-mediated) pipelines by a factor of 117x for the entire pipeline and 29x for the rendering loop on a 512^3 dataset [S5, unofficial].
*   **Memory Complexity:** Zero-copy sharing reduces memory bandwidth pressure. However, zero-padding for artifact suppression can increase memory usage by a factor of 8 [S5, unofficial].
*   **Performance:** On an NVIDIA GeForce GT 640, volume uploading for 512^3 takes 100 ms; on a Quadro K5000, it takes 40 ms. The entire pipeline takes 693.365 ms and 164.4 ms respectively [S5, unofficial].
*   **Latency:** Traditional methods using SFML resulted in frame latencies >20 ms for 1080p textures, limiting framerates to <60 fps. The PBO method eliminates four serial copies and four redundant texture objects, reducing latency significantly [S2, S6][S9, unofficial].
*   **Strengths:** Eliminates CPU bottlenecks from draw calls and API overhead; enables real-time rendering of large volumes; supports offline rendering via EGL [S2, S6][S3, unofficial].
*   **Limitations:** Requires NVIDIA GPU; not supported on WSL or macOS; complex setup compared to high-level libraries; context switching overhead if not managed carefully [S3, S5, unofficial].

## Background
The method originated from the need to overcome CPU bottlenecks in traditional raster engines where draw calls and API commands limit performance [S2, S6]. It leverages the CUDA Graphics Interoperability API, which allows CUDA to register OpenGL resources (textures, buffers) as CUDA graphics resources [S4, S7, unofficial]. This technique is used in high-performance volume rendering frameworks, including Fourier-based methods [S1][S5, unofficial] and raymarching engines [S2, S6], as well as in Gaussian Splatting rasterizers like `fast_gauss` [S3, unofficial].

## Sources
[S1] High Performance GPU-Based Fourier Volume Rendering, https://doi.org/10.1155/2015/590727, fetched 2026-10-27
[S2] Raymarching Distance Fields with CUDA, https://doi.org/10.3390/electronics10222730, fetched 2026-10-26
[S3] dendenxu/fast-gaussian-rasterization, https://github.com/dendenxu/fast-gaussian-rasterization, fetched 2026-10-26 (unofficial)
[S4] pvasbob/HZL-fluidEffectsStudio, https://github.com/pvasbob/HZL-fluidEffectsStudio, fetched 2026-10-27 (unofficial)
[S5] High Performance GPU-Based Fourier Volume Rendering - PMC, https://pmc.ncbi.nlm.nih.gov/articles/PMC4381991/, fetched 2026-10-27 (unofficial)
[S6] Raymarching Distance Fields with CUDA, https://www.mdpi.com/2079-9292/10/22/2730, fetched 2026-10-27
[S7] franjaviersans/VRCUDA, https://github.com/franjaviersans/VRCUDA, fetched 2026-10-27 (unofficial)
[S8] Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, https://github.com/Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, fetched 2026-10-27 (unofficial)
[S9] (PDF) Raymarching Distance Fields with CUDA - ResearchGate, https://www.researchgate.net/publication/356081826_Raymarching_Distance_Fields_with_CUDA, fetched 2026-10-27 (unofficial)
[S10] Realtime visualization of 3D vector fields using CUDA | Marek's blog, https://marekfiser.com/projects/realtime-visualization-of-3D-vector-fields-using-CUDA/, fetched 2026-10-28 (unofficial)
