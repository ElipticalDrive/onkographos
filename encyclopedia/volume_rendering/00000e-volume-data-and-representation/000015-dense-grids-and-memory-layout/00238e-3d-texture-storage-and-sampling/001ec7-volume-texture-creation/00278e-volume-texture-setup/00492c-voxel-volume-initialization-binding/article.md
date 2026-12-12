# Voxel Volume Initialization & Binding

Also called: Voxel Texture Setup, VoxelVolume Setup

## Overview
Voxel Volume Initialization & Binding prepares a 3D texture object for use as a dense voxel grid in volume rendering pipelines [S1, unofficial][S2, unofficial]. It allocates GPU memory, sets sampling filters, generates mipmaps, and binds the texture for both shader reading and image load/store writing [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- `param.voxelRes`: Resolution of the voxel grid (typically 256) [S1, unofficial].
- `param.numMipLevels`: Number of mipmap levels, calculated as $\log_2(\text{param.voxelRes})$ [S1, unofficial].
- `volumeSize`: Dimensions of the volume (typically `volumeSize x volumeSize x volumeSize`) [S2, unofficial].

**Outputs:**
- A bound 3D texture object ready for rendering and compute operations [S1, unofficial][S2, unofficial].
- An FBO with the texture attached to `GL_COLOR_ATTACHMENT0` [S2, unofficial].
- Image load/store bindings for write access [S2, unofficial].
- Texture unit binding for read access [S2, unofficial].

**Data Structures:**
- **Pipeline Attributes:**
  - `volumeTexture`: Attribute type `ATTR_1I`, value 10 (texture unit) [S2, unofficial].
  - `minVertex`: Attribute type `ATTR_3F` [S2, unofficial].
  - `maxVertex`: Attribute type `ATTR_3F` [S2, unofficial].
  - `volumeSize`: Attribute type `ATTR_3I` [S2, unofficial].
  - `volumeMipmapLevel`: Attribute type `ATTR_1I`, read from settings [S2, unofficial].

**Steps:**
1. Clear existing volume data and store the new `_volumeSize` [S2, unofficial].
2. Allocate storage using `glTexStorage3D` with `param.numMipLevels + 1` levels, format `GL_R32UI`, and dimensions `param.voxelRes` for all three axes [S1, unofficial].
3. Set minification filter to `GL_NEAREST_MIPMAP_NEAREST` and magnification filter to `GL_NEAREST` [S1, unofficial].
4. Set wrap modes for S, T, and R axes to `GL_CLAMP_TO_EDGE` [S1, unofficial].
5. Generate and bind a 3D texture (`GL_TEXTURE_3D`) with internal format `GL_RGBA8`, dimensions `volumeSize x volumeSize x volumeSize`, and no border [S2, unofficial].
6. Set texture parameters: min filter `GL_LINEAR_MIPMAP_LINEAR`, mag filter `GL_LINEAR`, and wrap modes `GL_CLAMP_TO_BORDER` for S, T, and R axes [S2, unofficial].
7. Generate mipmaps for the 3D texture [S2, unofficial].
8. Create an FBO, bind it, and attach the 3D texture to `GL_COLOR_ATTACHMENT0` [S2, unofficial].
9. Bind for writing using image load/store: `GL::BindImageTexture(0, _volumeTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8)` [S2, unofficial].
10. Bind for reading by activating texture unit 10 and binding the 3D texture [S2, unofficial].

**Pitfalls:**
- Edge sampling should ideally use `GL_CLAMP_TO_BORDER` to avoid edge repetition, but the code uses `GL_CLAMP_TO_EDGE` [S1, unofficial].
- Hardcoding dimensions to 256 limits flexibility; if input data differs in size, `mVolumeSize` and derived arrays will mismatch, causing out-of-bounds access [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def init_voxel_volume(param, volume_size):
    # Step 1: Clear existing volume data and store size
    clear_existing_volume_data()
    store_volume_size(volume_size)

    # Step 2: Allocate storage with glTexStorage3D
    # Allocates param.numMipLevels + 1 levels, format GL_R32UI, dimensions param.voxelRes
    allocate_texture_storage(target=TARGET_3D, levels=param.numMipLevels + 1, format=FORMAT_R32UI, width=param.voxelRes, height=param.voxelRes, depth=param.voxelRes)

    # Step 3: Set sampling filters
    set_texture_parameter(target=TARGET_3D, param=PARAM_MIN_FILTER, value=VALUE_NEAREST_MIPMAP_NEAREST)
    set_texture_parameter(target=TARGET_3D, param=PARAM_MAG_FILTER, value=VALUE_NEAREST)

    # Step 4: Set wrap modes
    set_texture_parameter(target=TARGET_3D, param=PARAM_WRAP_S, value=VALUE_CLAMP_TO_EDGE)
    set_texture_parameter(target=TARGET_3D, param=PARAM_WRAP_T, value=VALUE_CLAMP_TO_EDGE)
    set_texture_parameter(target=TARGET_3D, param=PARAM_WRAP_R, value=VALUE_CLAMP_TO_EDGE)

    # Step 5: Generate and bind 3D texture
    generate_and_bind_texture(target=TARGET_3D, texture_id=_volumeTexture)
    allocate_texture_image(target=TARGET_3D, texture_id=_volumeTexture, level=0, internal_format=FORMAT_RGBA8, width=volume_size, height=volume_size, depth=volume_size, border=0)

    # Step 6: Set texture parameters
    set_texture_parameter(target=TARGET_3D, param=PARAM_MIN_FILTER, value=VALUE_LINEAR_MIPMAP_LINEAR)
    set_texture_parameter(target=TARGET_3D, param=PARAM_MAG_FILTER, value=VALUE_LINEAR)
    set_texture_parameter(target=TARGET_3D, param=PARAM_WRAP_S, value=VALUE_CLAMP_TO_BORDER)
    set_texture_parameter(target=TARGET_3D, param=PARAM_WRAP_T, value=VALUE_CLAMP_TO_BORDER)
    set_texture_parameter(target=TARGET_3D, param=PARAM_WRAP_R, value=VALUE_CLAMP_TO_BORDER)

    # Step 7: Generate mipmaps
    generate_mipmaps(target=TARGET_3D, texture_id=_volumeTexture)

    # Step 8: Create and bind FBO, attach texture
    fbo = create_framebuffer()
    bind_framebuffer(target=TARGET_FRAMEBUFFER, fbo=fbo)
    attach_texture_to_framebuffer(target=TARGET_FRAMEBUFFER, attachment=COLOR_ATTACHMENT0, textarget=TARGET_3D, texture=_volumeTexture, level=0, zoffset=0)

    # Step 9: Bind for writing via image load/store
    bind_image_texture(unit=0, texture=_volumeTexture, level=0, layered=GL_FALSE, layer=0, access=ACCESS_WRITE_ONLY, format=FORMAT_RGBA8)

    # Step 10: Bind for reading
    activate_texture_unit(unit=10)
    bind_texture(target=TARGET_3D, texture=_volumeTexture)
```

## Subtopics

### Voxel Border Pass
A compute-shader pass that iterates through mip levels to process voxel borders [S2, unofficial]. It retrieves the "VOXEL_BORDER_PASS_COMPUTE_SHADER", binds the VoxelVolume for reading, and loops from mip level 0 to `MIPMAP_LEVELS - 1` [S2, unofficial]. For each level, it sets source mip level and destination mip resolution uniforms, binds the volume for writing at the current mip level, calculates work groups as $\lceil \text{dstMipRes} / 4.0 \rceil$, dispatches the shader, and inserts memory barriers for texture fetch and image access [S2, unofficial]. After the loop, it halves the destination mip resolution and inserts a final memory barrier [S2, unofficial].

### Volume Dimension Initialization
Initializes volume dimensions and computes derived sizes for memory allocation, FFT planning, and rendering pipeline setup [S3, unofficial]. It sets loaded and processing volume dimensions (`mVolWidth_DS`, `mVolHeight_DS`, `mVolDepth_DS`) to 256, calculates total voxel count `mVolumeSize_DS` as `mVolWidth_DS * mVolHeight_DS * mVolDepth_DS`, and byte size `mVolumeSizeBytes_DS` as `mVolumeSize_DS * sizeof(mVolumeType)` [S3, unofficial]. It also sets `mUniDim` to 256 for FFT grid sizing and calculates cross-section area `mVolArea` as `mVolWidth * mVolHeight` [S3, unofficial]. Hardcoding dimensions to 256 can cause out-of-bounds access if input data differs [S3, unofficial].

### CUDA-OpenGL Voxel Texture Interop
Registers OpenGL 3D voxel textures as CUDA arrays and creates surface objects for GPU-side read/write access [S4, unofficial]. It registers each voxel texture `m_VoxelizeTex[i]` with CUDA using `cudaGraphicsGLRegisterImage` with flag `cudaGraphicsRegisterFlagsSurfaceLoadStore`, maps resources with `cudaGraphicsMapResources`, gets mapped arrays via `cudaGraphicsSubResourceGetMappedArray`, and creates surface objects by setting `res_desc.resType = cudaResourceTypeArray` and calling `cudaCreateSurfaceObject` [S4, unofficial]. On finish, it destroys surface objects and unmaps resources [S4, unofficial].

## Operating characteristics
- Time and memory complexity: Not given in the sources.
- Measured performance: Not given in the sources.
- Scaling: Not given in the sources.
- Strengths and limitations: Dense storage formats are used [S1, unofficial][S2, unofficial]. Hardcoding dimensions to 256 limits flexibility and may cause out-of-bounds access if input data differs [S3, unofficial]. Edge sampling artifacts may occur with `GL_CLAMP_TO_EDGE` [S1, unofficial].
- When to use it and when not: Not given in the sources.

## Background
Originated in GPU-based volume rendering pipelines, particularly in mobile and real-time applications [S1, unofficial][S2, unofficial]. The method is documented in unofficial repositories such as [VoxelConeTracingMobile](https://github.com/AnotherHermit/VoxelConeTracingMobile) [S1, unofficial] and [Voxel-Cone-Tracing](https://github.com/maritim/Voxel-Cone-Tracing) [S2, unofficial]. Variants include CUDA-OpenGL interop for hybrid rendering [S4, unofficial] and FFT-based volume processing [S3, unofficial].

## Sources
[S1] AnotherHermit/VoxelConeTracingMobile, https://github.com/AnotherHermit/VoxelConeTracingMobile, fetched 2026-10-26 (unofficial)
[S2] maritim/Voxel-Cone-Tracing, https://github.com/maritim/Voxel-Cone-Tracing, fetched 2026-10-26 (unofficial)
[S3] marwan-abdellah/cuFVR, https://github.com/marwan-abdellah/cuFVR, fetched 2026-10-26 (unofficial)
[S4] MangoSister/HarshLight, https://github.com/MangoSister/HarshLight, fetched 2026-10-26 (unofficial)
