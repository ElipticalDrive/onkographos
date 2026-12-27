# CUDA Raymarching Pipeline

Also called: Full GPU-Based FVR Pipeline, GPU-based pre-processing (CUDA)

## Overview
The CUDA Raymarching Pipeline is a rendering architecture where the majority of processing resides on the GPU device, eliminating data transfer and API call bottlenecks from the host CPU [S2]. It addresses performance drops on discrete GPUs caused by CPU-to-GPU memory transfers and excessive draw calls by executing pre-processing tasks like partitioning and packing concurrently on the GPU [S1]. It differs from [Custom GPU Architecture for Sphere Tracing](7147-custom-gpu-architecture-for-sphere-tracing.md) by integrating Fourier-based volume rendering steps directly into the GPU pipeline.

## How it works
**Inputs and Outputs:**
- **Input:** Volume dataset (loaded on CPU), light and object data (stored in vectors on host CPU) [S2].
- **Output:** Final reconstructed image displayed on screen [S3, unofficial].

**Data Structures:**
- **Host Memory:** Vectors for light and object data; volume dataset loaded on CPU prior to upload [S2][S3, unofficial].
- **Device Global Memory:** Volume dataset, spectral volume (complex array), intermediate images [S3, unofficial].
- **Device Texture Memory:** 3D texture for spectral volume, 2D texture for projection-slice and final image [S3, unofficial].
- **Pixel Buffer Object (PBO):** Shared buffer between CUDA and OpenGL contexts to avoid CPU round-trips [S3, unofficial].
- **Frame Buffer Object (FBO):** Attached to a 2D texture for off-screen rendering [S3, unofficial].

**Numbered Steps:**
1. **Host Initialization:** Store light and object data in vectors on the host CPU [S2]. Load the volume dataset on the CPU [S3, unofficial].
2. **Data Upload:** Copy light and object data from host memory to device memory once per frame [S2]. Copy the volume directly to GPU global memory using `cudaMemcpy` [S3, unofficial]. Upload textures into VRAM [S2].
3. **Context Setup:** Create and activate a CUDA context on the GPU [S3, unofficial]. Expose uploaded textures using a texture object descriptor [S2].
4. **Spatial Centering:** Execute the `FFT_SHIFT_3D_REAL` kernel to center the 3D spatial volume [S3, unofficial].
5. **3D FFT:** Invoke `CUDA_FFT_3D` to obtain the 3D frequency spectrum of the input spatial volume [S3, unofficial].
6. **Spectral Centering:** Invoke `FFT_SHIFT_3D_COMPLEX` to center the spectral volume at the origin of k-space [S3, unofficial].
7. **Format Conversion:** Convert the complex array to a format compatible with an OpenGL 3D texture (two components) using the `REPACK_ARRAY` kernel [S3, unofficial].
8. **Interoperability Setup:** Solve the interoperability issue between CUDA and OpenGL by using an OpenGL Pixel Buffer Object (PBO) registered in the CUDA memory space to share the spectral array [S3, unofficial]. This avoids copying data back to the CPU and re-uploading, which is inefficient [S3, unofficial].
9. **Projection-Slice Extraction:** Map the shared spectral array to the OpenGL off-screen rendering context for projection-slice extraction [S3, unofficial]. Extract the projection-slice via intersection with a proxy quadrant (same as hybrid method) [S3, unofficial].
10. **2D Texture Packing:** Pack the projection-slice into a 2D texture attached to an FBO [S3, unofficial].
11. **CUDA Mapping:** Map the 2D texture to a CUDA array for processing [S3, unofficial].
12. **Resampling:** Execute the `RESAMPLE_SLICE` kernel on the GPU to resample the slice [S3, unofficial].
13. **Inverse 2D FFT:** Execute the `CUDA_FFT_2D` kernel to perform the inverse 2D FFT [S3, unofficial].
14. **Image Shifting:** Execute the `FFT_SHIFT_2D_REAL` kernel to shift the resulting image [S3, unofficial].
15. **Final Display:** Pack the final image into a 2D OpenGL texture and upload to GPU memory [S3, unofficial]. Activate the on-screen rendering context and display the texture [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cuda_raymarching_pipeline(volume_data, light_data, object_data):
    # 1. Host Initialization
    # Light and object data stored in host vectors [S2]
    # Volume dataset loaded on CPU [S3, unofficial]

    # 2. Data Upload
    d_light = allocate_device_memory(light_data.shape)
    copy_host_to_device(d_light, light_data)
    d_object = allocate_device_memory(object_data.shape)
    copy_host_to_device(d_object, object_data)

    d_volume = allocate_device_memory(volume_data.shape)
    copy_host_to_device(d_volume, volume_data)

    # 3. Context Setup
    cuda_ctx = create_cuda_context()
    activate_cuda_context(cuda_ctx)
    tex_desc = create_texture_object_descriptor()

    # 4. Spatial Centering
    d_volume_centered = fft_shift_3d_real(d_volume)

    # 5. 3D FFT
    d_spectrum = execute_fft_3d(d_volume_centered)

    # 6. Spectral Centering
    d_spectrum_centered = fft_shift_3d_complex(d_spectrum)

    # 7. Format Conversion
    d_spectrum_repacked = repack_array(d_spectrum_centered)

    # 8. Interoperability Setup
    pbo = create_pbo_registered_with_cuda()
    copy_device_to_device(pbo, d_spectrum_repacked)

    # 9. Projection-Slice Extraction
    gl_offscreen = create_offscreen_context()
    activate_gl_context(gl_offscreen)
    tex_3d = create_3d_texture_from_pbo(pbo)
    fbo = create_frame_buffer_object()
    fbo_2d_tex = create_2d_texture()
    bind_frame_buffer(fbo)
    attach_2d_texture_to_fbo(fbo, fbo_2d_tex)
    bind_3d_texture(tex_3d)
    draw_proxy_quadrant()
    unbind_frame_buffer()

    # 10. 2D Texture Packing
    # Projection-slice is now in fbo_2d_tex [S3, unofficial]

    # 11. CUDA Mapping
    activate_cuda_context(cuda_ctx)
    cuda_array_2d = map_gl_texture_to_cuda_array(fbo_2d_tex)

    # 12. Resampling
    d_resampled = resample_slice(cuda_array_2d)

    # 13. Inverse 2D FFT
    d_image_freq = execute_fft_2d(d_resampled, inverse=True)

    # 14. Image Shifting
    d_image_shifted = fft_shift_2d_real(d_image_freq)

    # 15. Final Display
    tex_2d_final = create_2d_texture_from_cuda_array(d_image_shifted)
    gl_onscreen = create_onscreen_context()
    activate_gl_context(gl_onscreen)
    display_texture(tex_2d_final)

# Standard operations and helper definitions
def allocate_device_memory(shape):
    return allocate_memory_on_gpu(shape)

def copy_host_to_device(dst, src):
    # Equivalent to cudaMemcpy [S3, unofficial]
    for i in range(len(src)):
        dst[i] = src[i]

def create_cuda_context():
    return allocate_gpu_context()

def activate_cuda_context(ctx):
    bind_gpu_context(ctx)

def create_texture_object_descriptor():
    return create_gl_texture_object()

def fft_shift_3d_real(data):
    # Swaps quadrants to center the 3D spatial volume [S3, unofficial]
    return swap_quadrants(data)

def execute_fft_3d(data):
    # Computes forward 3D DFT [S3, unofficial]
    return compute_3d_dft(data)

def fft_shift_3d_complex(data):
    # Swaps quadrants to center the complex spectrum at k-space origin [S3, unofficial]
    return swap_quadrants(data)

def repack_array(data):
    # Converts complex array to 2-component format for OpenGL 3D texture [S3, unofficial]
    return stack_components(data.real, data.imag)

def create_pbo_registered_with_cuda():
    return create_gl_pbo_registered_in_cuda_space()

def copy_device_to_device(dst, src):
    for i in range(len(src)):
        dst[i] = src[i]

def create_offscreen_context():
    return create_gl_offscreen_context()

def activate_gl_context(ctx):
    bind_gl_context(ctx)

def create_3d_texture_from_pbo(pbo):
    return map_pbo_to_gl_3d_texture(pbo)

def create_frame_buffer_object():
    return create_gl_fbo()

def create_2d_texture():
    return create_gl_2d_texture()

def bind_frame_buffer(fbo):
    bind_gl_fbo(fbo)

def attach_2d_texture_to_fbo(fbo, tex):
    attach_gl_texture_to_fbo(fbo, tex)

def bind_3d_texture(tex):
    bind_gl_texture(tex)

def draw_proxy_quadrant():
    # Intersects bound 3D texture with proxy quadrant polygon [S3, unofficial]
    render_quadrant_geometry()

def unbind_frame_buffer():
    bind_gl_fbo(None)

def map_gl_texture_to_cuda_array(tex):
    return map_gl_texture_to_cuda_array_reference(tex)

def resample_slice(data):
    # High-order resampling operation [S3, unofficial]
    return resample_with_high_order_interpolation(data)

def execute_fft_2d(data, inverse=False):
    # Computes 2D DFT (forward or inverse) [S3, unofficial]
    return compute_2d_dft(data, inverse=inverse)

def fft_shift_2d_real(data):
    # Swaps quadrants to shift the resulting image [S3, unofficial]
    return swap_quadrants(data)

def create_2d_texture_from_cuda_array(data):
    # Packs data into 2D OpenGL texture format [S3, unofficial]
    return create_gl_2d_texture_from_data(data)

def create_onscreen_context():
    return create_gl_onscreen_context()

def display_texture(tex):
    # Sends texture to frame buffer for display [S3, unofficial]
    render_texture_to_framebuffer(tex)
```

**Parameters:**
- Not given in the sources.

**Edge Cases and Pitfalls:**
- CUDA address space arrays cannot be accessed directly by OpenGL [S3, unofficial]. Copying back to CPU and re-uploading is inefficient [S3, unofficial]. This is solved by using an OpenGL PBO registered in the CUDA memory space [S3, unofficial].
- Performance drop on discrete GPUs caused by CPU-to-GPU memory transfers and excessive draw calls is addressed by keeping geometric data entirely resident in video memory [S1].

## Subtopics

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths and Limitations:** Eliminates data transfer and API call bottlenecks from host to device [S2]. Suppresses bottlenecks that made the hybrid implementation lack interactivity [S3, unofficial].
- **When to Use:** When minimizing data transfer overhead is critical and the entire pipeline can be executed on the GPU [S1][S3, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
- **Origin:** The pipeline was developed to address bottlenecks in raymarching engines, which were largely unexplored in terms of pipeline architecture compared to ray tracing and raster engines [S2]. It was presented in the context of High Performance GPU-Based Fourier Volume Rendering [S3, unofficial].
- **History and Development:** The approach reuses OpenGL rendering contexts from a previous hybrid implementation but reimplements the computational context in CUDA [S3, unofficial]. It utilizes CUFFT library functions for FFT operations [S3, unofficial].
- **Where it is Used:** Fourier Volume Rendering (FVR) [S3, unofficial].

## Sources
[S1] A Hybrid CPU-GPU Approach for Memory-Efficient Volume Rendering of Medical Image Data, https://doi.org/10.24132/csrn.2026-d53, fetched 2026-10-26
[S2] Raymarching Distance Fields with CUDA, https://doi.org/10.3390/electronics10222730, fetched 2026-10-26
[S3] High Performance GPU-Based Fourier Volume Rendering - PMC, https://pmc.ncbi.nlm.nih.gov/articles/PMC4381991/, fetched 2026-10-27 (unofficial)
