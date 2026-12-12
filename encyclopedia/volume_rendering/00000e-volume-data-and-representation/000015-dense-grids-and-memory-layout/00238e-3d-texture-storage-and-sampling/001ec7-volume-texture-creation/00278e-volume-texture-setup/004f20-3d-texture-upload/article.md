# 3D Texture Upload

Also called: 3D Texture Upload for Volume Data, 3D Texture Upload for Volumetric Display, 3D Volume Texture Upload, GPU Volume Texture Upload, Load Volume Data to 3D Array, Volume Texture Upload

## Overview
3D Texture Upload is the method of transferring host-side volumetric data (scalar fields, classified RGBA, or spectral data) into GPU memory as a `GL_TEXTURE_3D` (or equivalent) object for subsequent ray marching or volume rendering [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial][S12, unofficial]. It ensures data is contiguous and properly aligned for GPU consumption [S2, unofficial]. Unlike [Volume Atlas Texture Update](7157-volume-atlas-texture-update.md) which manages multiple volumes in a single texture, or [Volume Texture Ping-Pong Swap](13951-volume-texture-ping-pong-swap.md) which handles double-buffering for simulation steps, this method focuses on the initial creation and upload of a standard 3D texture from raw scalar fields [S1, unofficial][S2, unofficial]. It differs from [3D Texture Initialization](13158-3d-texture-initialization.md) by focusing on the data transfer phase, whereas initialization handles allocation and mipmap generation [S1, unofficial].

## How it works
**Inputs:**
- Host-side volume data: A contiguous array of voxel values, typically a $(Z, Y, X)$ float32 array or flattened buffer [S2, unofficial].
- Dimensions: Width ($W$), Height ($H$), Depth ($D$) corresponding to $X, Y, Z$ axes [S2, unofficial][S4, unofficial][S9, unofficial].
- Data type: `float32`, `uint8`, `half_float`, or interleaved complex floats [S2, unofficial][S3, unofficial][S7, unofficial][S12, unofficial].
- Format specification: Internal format (e.g., `GL_R32F`, `GL_R8`, `GL_RGB10_A2UI`), format (e.g., `GL_RED`, `GL_RGB`), and type (e.g., `GL_FLOAT`, `GL_UNSIGNED_BYTE`) [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial][S7, unofficial][S12, unofficial].

**Outputs:**
- A bound 3D texture object on the GPU with uploaded data [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial][S7, unofficial][S12, unofficial].
- Optional associated textures (e.g., transfer functions, indirection/range/atlas textures for brick grids) [S3, unofficial][S10, unofficial].

**Data Structures and Layout:**
- **Volume Buffer:** A contiguous block of memory. For OpenGL, the data is often expected in a specific order (e.g., LayerMajor, where Z changes slowest, then Y, then X) [S4, unofficial].
- **Brick Grid Textures (Variant):**
  - Indirection Texture: `GL_RGB10_A2UI`, type `GL_UNSIGNED_INT_10_10_10_2` [S10, unofficial].
  - Range Texture: `GL_RG16F`, type `GL_HALF_FLOAT` [S10, unofficial].
  - Atlas Texture: `GL_COMPRESSED_RED`, type `GL_UNSIGNED_BYTE` [S10, unofficial].
- **Spectrum Texture (Variant):** Interleaved real and imaginary components in a single float array [S12, unofficial].

**Steps:**

1. **Prepare Host Data:**
   - Ensure data is contiguous. For example, in Python/NumPy: `data = np.ascontiguousarray(data, dtype=np.float32)` [S2, unofficial].
   - If using CUDA, allocate device memory using `cudaMalloc3DArray` with channel descriptor and volume size [S8, unofficial].
   - If using Brick Grids, prepare indirection, range, and atlas data structures [S10, unofficial].

2. **Generate and Bind Texture:**
   - Generate a texture ID: `glGenTextures(1, &textureID)` [S1, unofficial][S3, unofficial][S5, unofficial][S7, unofficial][S12, unofficial].
   - Bind to target: `glBindTexture(GL_TEXTURE_3D, textureID)` [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial][S7, unofficial][S12, unofficial].

3. **Set Texture Parameters:**
   - **Wrapping:** Set `GL_TEXTURE_WRAP_S`, `GL_TEXTURE_WRAP_T`, `GL_TEXTURE_WRAP_R` to `GL_CLAMP_TO_EDGE` or `GL_CLAMP` [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial][S7, unofficial][S9, unofficial]. For Brick Grids, use `GL_CLAMP_TO_BORDER` [S10, unofficial]. For Spectra, use `GL_REPEAT` [S12, unofficial].
   - **Filtering:** Set `GL_TEXTURE_MIN_FILTER` and `GL_TEXTURE_MAG_FILTER`. Commonly `GL_NEAREST` for voxel-based rendering to preserve sharp edges [S1, unofficial][S10, unofficial]. Alternatively, `GL_LINEAR` for smooth interpolation [S2, unofficial][S3, unofficial][S5, unofficial][S7, unofficial][S12, unofficial]. For Brick Grids, use `GL_NEAREST` [S10, unofficial].
   - **Mipmaps (Optional):** If mipmaps are required, set base and max levels (e.g., 0 to 4) and generate them using `glGenerateMipmap` [S5, unofficial]. For Brick Grid Range textures, generate mipmaps iteratively for each level [S10, unofficial].

4. **Upload Data:**
   - **Pixel Store Alignment:** Set `glPixelStorei(GL_UNPACK_ALIGNMENT, 1)` to ensure byte-aligned uploads, matching host array alignment [S2, unofficial][S9, unofficial].
   - **Call Upload Function:** Use `glTexImage3D` (or equivalent API call like `device.create_texture_with_data` in wgpu) [S2, unofficial][S3, unofficial][S4, unofficial][S5, unofficial][S7, unofficial][S9, unofficial][S12, unofficial].
     - Parameters: Target (`GL_TEXTURE_3D`), Level (0), Internal Format, Width, Height, Depth, Border (0), Format, Type, Data Pointer.
     - Example: `glTexImage3D(GL_TEXTURE_3D, 0, GL_R32F, W, H, D, 0, GL_RED, GL_FLOAT, data)` [S2, unofficial].
     - Example: `glTexImage3D(GL_TEXTURE_3D, 0, GL_R8, W, H, D, 0, GL_RED, GL_UNSIGNED_BYTE, data)` [S9, unofficial].
     - Example: `glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA, 200, 200, 200, 0, GL_RGBA, GL_UNSIGNED_BYTE, data)` [S5, unofficial].
     - Example: `glTexImage3D(GL_TEXTURE_3D, 0, GL_RG32F, W, H, D, 0, GL_RG, GL_FLOAT, spectrum_data)` [S12, unofficial].
   - **CUDA Specific:** If using CUDA, prepare `cudaMemcpy3D` parameters (`srcPtr`, `dstArray`, `extent`, `kind`) and execute `cudaMemcpy3D` [S8, unofficial].

5. **Bind to Shader:**
   - Bind the texture to unit 0 and pass uniform location for "volume" [S7, unofficial].

**Pseudocode (OpenGL):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def upload_3d_texture(gl, data, width, height, depth, internal_format, format, gl_type):
    """
    Uploads 3D volume data to a GPU texture.
    
    Args:
        gl: OpenGL context/object.
        data: Contiguous numpy array or buffer of voxel data.
        width: X dimension.
        height: Y dimension.
        depth: Z dimension.
        internal_format: e.g., GL_R32F, GL_R8, GL_RGBA.
        format: e.g., GL_RED, GL_RGBA.
        gl_type: e.g., GL_FLOAT, GL_UNSIGNED_BYTE.
    """
    # 1. Generate and bind texture
    texture_id = gl.glGenTextures(1)
    gl.glBindTexture(gl.GL_TEXTURE_3D, texture_id)
    
    # 2. Set parameters
    # Wrapping: Clamp to edge to avoid artifacts at boundaries
    gl.glTexParameteri(gl.GL_TEXTURE_3D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
    gl.glTexParameteri(gl.GL_TEXTURE_3D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
    gl.glTexParameteri(gl.GL_TEXTURE_3D, gl.GL_TEXTURE_WRAP_R, gl.GL_CLAMP_TO_EDGE)
    
    # Filtering: Nearest for voxel precision, Linear for smoothness
    # Defaulting to Nearest for volume rendering unless specified otherwise
    gl.glTexParameteri(gl.GL_TEXTURE_3D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
    gl.glTexParameteri(gl.GL_TEXTURE_3D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
    
    # 3. Set pixel store alignment
    gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
    
    # 4. Upload data
    # Ensure data is contiguous and of correct type
    # Note: In a real implementation, 'data' should be a ctypes buffer or numpy array
    # compatible with glTexImage3D's void* pointer.
    gl.glTexImage3D(
        gl.GL_TEXTURE_3D,
        0,                  # Level
        internal_format,    # Internal format
        width,              # Width
        height,             # Height
        depth,              # Depth
        0,                  # Border
        format,             # Format
        gl_type,            # Type
        data                # Data pointer
    )
    
    return texture_id
```

**Edge Cases and Pitfalls:**
- **Alignment:** Failure to set `GL_UNPACK_ALIGNMENT` to 1 can cause misalignment errors or corrupted data if the row width is not a multiple of 4 bytes [S2, unofficial][S9, unofficial].
- **Data Contiguity:** Host data must be contiguous in memory. Non-contiguous arrays (e.g., from slicing) must be copied to a contiguous buffer before upload [S2, unofficial].
- **Format Mismatch:** The internal format, format, and type must match the host data type and the desired GPU storage format. Mismatches can lead to undefined behavior or rendering artifacts [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial][S7, unofficial][S12, unofficial].
- **RGB Volumes on Windows:** Storing RGB volumes as 3 separate single-channel textures is recommended to avoid draw-call failures on Windows D3D11/ANGLE when using a second sampler3D pointing to an uninitialized texture [S2, unofficial].
- **Memory Leaks (CUDA):** If re-uploading data, ensure previous CUDA arrays are freed using `cudaFreeArray` to prevent memory leaks [S8, unofficial].

## Subtopics

### Brick Grid Texture Upload
A method for uploading specialized textures required for brick-based volume rendering, including indirection, range, and atlas textures [S10, unofficial]. It creates `Texture3D` objects with specific internal formats (`GL_RGB10_A2UI`, `GL_RG16F`, `GL_COMPRESSED_RED`) and sets wrap modes to `GL_CLAMP_TO_BORDER` and filters to `GL_NEAREST` [S10, unofficial]. Mipmaps are generated for the range texture [S10, unofficial].

### 3D Volume Texture Population
A method for populating a 3D volume texture with procedurally generated data, such as noise, ambient occlusion, albedo, and physical density [S11, unofficial]. The R channel stores noise, G stores local AO, B stores noise-driven height-based baseline albedo, and A stores procedural cloud physical density [S11, unofficial]. This method is used for procedural volume generation, such as cloud rendering, where data is generated on-the-fly or via compute shaders before upload [S11, unofficial].

### Spectrum Texture Packing & Upload
A method for uploading complex 3D FFT spectrum data to a GPU texture [S12, unofficial]. It converts the complex spectrum into an interleaved real/imaginary float array and uploads it using `GL_RG32F` internal format [S12, unofficial]. Texture wrapping is set to `GL_REPEAT` and filters to `GL_LINEAR` [S12, unofficial]. This method is used for spectral volume rendering or frequency-domain volume processing [S12, unofficial].

### Volume Texture Format Specification
A specification for choosing the OpenGL texture format based on color mode and bit depth [S13]. It defines modes like `rgba` (multiple colors and transparency), `rgb` (multiple colors, opaque), `la` (luminance and transparency), and `l` (luminance, opaque) with bit depths of 4, 8, 12, or 16 bits [S13]. This is used to configure the texture format during upload to match the data's semantic meaning and precision requirements [S13].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Upload speed is limited by PCIe bandwidth. For large volumes, this can be a bottleneck. Using compressed formats (e.g., `GL_COMPRESSED_RED`) or half-precision floats (`GL_HALF_FLOAT`) can reduce transfer size and time [S7, unofficial][S10, unofficial].
- **Strengths:** Simple, direct mapping of voxel data to GPU texture; supports various data types and formats; widely supported across graphics APIs [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial][S7, unofficial][S9, unofficial][S12, unofficial].
- **Limitations:** Requires contiguous memory; alignment issues can cause errors [S2, unofficial][S9, unofficial].
- **When to Use:** Initial loading of static volume data; procedural volume generation; spectral data upload [S2, unofficial][S11, unofficial][S12, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
3D texture upload is a fundamental technique in GPU-based volume rendering, originating with the introduction of 3D textures in OpenGL [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial][S7, unofficial][S9, unofficial][S12, unofficial]. It has been widely adopted in various volume rendering frameworks and applications, including medical imaging, scientific visualization, and real-time rendering engines [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S7, unofficial][S8, unofficial][S9, unofficial][S10, unofficial][S11, unofficial][S12, unofficial][S13]. The method has evolved to support various data types, formats, and optimization techniques such as compression and mipmapping [S5, unofficial][S7, unofficial][S10, unofficial][S12, unofficial].

## Sources
[S1] Multivox: Volumetric Display, https://github.com/AncientJames/multivox, fetched 2026-10-26 (unofficial)
[S2] xwghua/clearvolume-plus, https://github.com/xwghua/clearvolume-plus, fetched 2026-10-26 (unofficial)
[S3] jaanonim/volume-rendering, https://github.com/jaanonim/volume-rendering, fetched 2026-10-26 (unofficial)
[S4] jonathonb21/volume4d-viewer, https://github.com/jonathonb21/volume4d-viewer, fetched 2026-10-26 (unofficial)
[S5] Dy111111/volumeRenderingGPU, https://github.com/Dy111111/volumeRenderingGPU, fetched 2026-10-26 (unofficial)
[S6] arigo/CascatedVoxelConeTracing, https://github.com/arigo/CascatedVoxelConeTracing, fetched 2026-10-26 (unofficial)
[S7] termijn/webgl-volumerendering, https://github.com/termijn/webgl-volumerendering, fetched 2026-10-27 (unofficial)
[S8] finetjul/CUDAVolumeRendering, https://github.com/finetjul/CUDAVolumeRendering, fetched 2026-10-27 (unofficial)
[S9] GitHub - m-pilia/volume-raycasting: Simple visualiser based on GPU ..., https://github.com/m-pilia/volume-raycasting, fetched 2026-10-27 (unofficial)
[S10] nihofm/volren: Simple OpenGL-based renderer for ..., https://github.com/nihofm/volren, fetched 2026-10-29 (unofficial)
[S11] Optimize cloud rendering with eroded Voronoi weather maps and stable linear raymarching, https://github.com/ricecake/boidsish/pull/679, fetched 2026-10-28 (unofficial)
[S12] marwan-abdellah/cuFVR, https://github.com/marwan-abdellah/cuFVR, fetched 2026-10-26 (unofficial)
[S13] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
