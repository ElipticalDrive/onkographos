# CUDA Raymarching Pipeline

Also called: Full GPU-Based FVR Pipeline, GPU-based pre-processing (CUDA)

## Overview
The CUDA Raymarching Pipeline is a rendering architecture where the majority of processing resides on the GPU device, eliminating data transfer and API call bottlenecks from the host CPU [S2]. It addresses performance drops on discrete GPUs caused by CPU-to-GPU memory transfers and excessive draw calls by executing pre-processing tasks like partitioning and packing concurrently on the GPU [S1]. It differs from [Custom GPU Architecture for Sphere Tracing](7147-custom-gpu-architecture-for-sphere-tracing.md) by integrating Fourier-based volume rendering steps directly into the GPU pipeline.

## How it works
**Inputs and Outputs:**
- **Input:** Volume dataset (loaded on CPU), light and object data (stored in vectors on host CPU) [S2].
- **Output:** Final reconstructed image displayed on screen [S3, unofficial].

**Data Structures:**
- **Host Memory:** Vectors for light and object data; volume dataset before upload [S2].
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
    # Copy light and object data to device memory once per frame [S2]
    d_light = allocate_device_memory(light_data.shape)
    copy_host_to_device(d_light, light_data)
    d_object = allocate_device_memory(object_data.shape)
    copy_host_to_device(d_object, object_data)

    # Copy volume to GPU global memory [S3, unofficial]
    d_volume = allocate_device_memory(volume_data.shape)
    copy_host_to_device(d_volume, volume_data)

    # 3. Context Setup
    # Create and activate CUDA context [S3, unofficial]
    cuda_ctx = create_cuda_context()
    activate_cuda_context(cuda_ctx)

    # 4. Spatial Centering
    # Execute FFT_SHIFT_3D_REAL kernel [S3, unofficial]
    d_volume_centered = allocate_device_memory_like(d_volume)
    launch_kernel(fft_shift_3d_real, d_volume, d_volume_centered)

    # 5. 3D FFT
    # Invoke CUDA_FFT_3D for forward 3D FFT [S3, unofficial]
    d_spectrum = execute_fft_3d(d_volume_centered)

    # 6. Spectral Centering
    # Invoke FFT_SHIFT_3D_COMPLEX kernel [S3, unofficial]
    d_spectrum_centered = allocate_device_memory_like(d_spectrum)
    launch_kernel(fft_shift_3d_complex, d_spectrum, d_spectrum_centered)

    # 7. Format Conversion
    # Convert complex array to 2-component format for OpenGL 3D texture via REPACK_ARRAY [S3, unofficial]
    d_spectrum_repacked = launch_kernel(repack_array, d_spectrum_centered)

    # 8. Interoperability Setup
    # Create PBO registered in CUDA memory space to share spectral array [S3, unofficial]
    pbo = create_pbo_registered_with_cuda()
    copy_device_to_device(pbo, d_spectrum_repacked)

    # 9. Projection-Slice Extraction
    # Switch to OpenGL off-screen context [S3, unofficial]
    gl_offscreen = create_offscreen_context()
    activate_gl_context(gl_offscreen)

    # Map PBO to 3D texture
    tex_3d = create_3d_texture_from_pbo(pbo)

    # Bind frame buffer object and attach 2D texture
    fbo = create_frame_buffer_object()
    fbo_2d_tex = create_2d_texture()
    bind_frame_buffer(fbo)
    attach_2d_texture_to_fbo(fbo, fbo_2d_tex)
    bind_3d_texture(tex_3d)

    # Intersect with proxy quadrant to extract projection-slice [S3, unofficial]
    draw_proxy_quadrant()
    unbind_frame_buffer()

    # 10. 2D Texture Packing
    # Projection-slice is now in fbo_2d_tex [S3, unofficial]

    # 11. CUDA Mapping
    # Switch back to CUDA context [S3, unofficial]
    activate_cuda_context(cuda_ctx)

    # Map 2D texture to CUDA array [S3, unofficial]
    cuda_array_2d = map_gl_texture_to_cuda_array(fbo_2d_tex)

    # 12. Resampling
    # Execute RESAMPLE_SLICE kernel [S3, unofficial]
    d_resampled = launch_kernel(resample_slice, cuda_array_2d)

    # 13. Inverse 2D FFT
    # Execute CUDA_FFT_2D for inverse 2D FFT [S3, unofficial]
    d_image_freq = execute_fft_2d(d_resampled, inverse=True)

    # 14. Image Shifting
    # Execute FFT_SHIFT_2D_REAL kernel [S3, unofficial]
    d_image_shifted = allocate_device_memory_like(d_image_freq)
    launch_kernel(fft_shift_2d_real, d_image_freq, d_image_shifted)

    # 15. Final Display
    # Pack final image into 2D OpenGL texture and upload to GPU [S3, unofficial]
    tex_2d_final = create_2d_texture_from_cuda_array(d_image_shifted)

    # Activate on-screen context and display [S3, unofficial]
    gl_onscreen = create_onscreen_context()
    activate_gl_context(gl_onscreen)
    display_texture(tex_2d_final)

# Standard operations and helper definitions
def allocate_device_memory(shape):
    # Allocates device global memory of given shape
    pass

def allocate_device_memory_like(src):
    return allocate_device_memory(src.shape)

def copy_host_to_device(dst, src):
    # Copies host data to device memory (equivalent to cudaMemcpy)
    pass

def create_cuda_context():
    # Creates a CUDA context
    pass

def activate_cuda_context(ctx):
    # Activates the given CUDA context
    pass

def launch_kernel(kernel_func, input_data, output_data=None):
    # Dispatches the specified CUDA kernel
    if output_data is None:
        output_data = allocate_device_memory_like(input_data)
    return output_data

def execute_fft_3d(data):
    # Executes forward 3D FFT operation (encapsulates CUFFT plan) [S3, unofficial]
    pass

def execute_fft_2d(data, inverse=False):
    # Executes 2D FFT operation (forward or inverse) [S3, unofficial]
    pass

def create_pbo_registered_with_cuda():
    # Creates an OpenGL Pixel Buffer Object registered in CUDA memory space [S3, unofficial]
    pass

def copy_device_to_device(dst, src):
    # Copies data between device memory locations
    pass

def create_offscreen_context():
    # Creates an OpenGL off-screen rendering context
    pass

def activate_gl_context(ctx):
    # Activates the given OpenGL context
    pass

def create_3d_texture_from_pbo(pbo):
    # Maps PBO to an OpenGL 3D texture
    pass

def create_frame_buffer_object():
    # Creates a Frame Buffer Object
    pass

def create_2d_texture():
    # Creates a 2D texture
    pass

def bind_frame_buffer(fbo):
    # Binds the Frame Buffer Object
    pass

def attach_2d_texture_to_fbo(fbo, tex):
    # Attaches a 2D texture to the FBO
    pass

def bind_3d_texture(tex):
    # Binds the specified 3D texture
    pass

def draw_proxy_quadrant():
    # Intersects the bound 3D texture with a proxy quadrant polygon [S3, unofficial]
    pass

def unbind_frame_buffer():
    # Unbinds the current Frame Buffer Object
    pass

def map_gl_texture_to_cuda_array(tex):
    # Maps the OpenGL texture reference to a CUDA array for GPU processing [S3, unofficial]
    pass

def create_onscreen_context():
    # Creates an OpenGL on-screen rendering context
    pass

def display_texture(tex):
    # Sends the texture to the frame buffer for display
    pass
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
