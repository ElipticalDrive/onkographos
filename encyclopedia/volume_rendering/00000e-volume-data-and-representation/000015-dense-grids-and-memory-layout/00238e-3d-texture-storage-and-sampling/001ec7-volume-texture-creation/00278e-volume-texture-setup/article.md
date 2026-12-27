# Volume Texture Setup

Also called: AtmosphereManager CPU-side Dispatch

## Overview
Volume Texture Setup is the CPU-side method for configuring GPU-accessible 3D textures for volume rendering, handling texture creation, parameter binding, and uniform updates [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial][S6, unofficial]. It solves the problem of preparing raw volumetric data (scalar fields, classified RGBA, or spectral data) for consumption by ray marching or shadow baking shaders by ensuring data is contiguous, properly aligned, and correctly filtered [S2, unofficial]. The method focuses on the initial allocation, configuration, and binding of the texture object [S1, unofficial][S3, unofficial]. It differs from [Sparse Volume Texture Setup](7432-sparse-volume-texture-setup.md) by operating on dense grids rather than sparse tiles [S3, unofficial].

## How it works
**Inputs:** Raw volumetric data (e.g., scalar fields, RGBA floats), texture dimensions (width, height, depth), format specifications (e.g., `GL_RGBA32F`, `PF_A32B32G32R32F`), and rendering context (OpenGL, WebGPU, or engine-specific) [S4, unofficial][S5, unofficial].
**Outputs:** A configured GPU texture object bound to a specific texture unit and associated shader uniforms [S1, unofficial][S6, unofficial].

**Data Structures:**
*   **Texture Object:** Contains internal format, dimensions, wrap modes, and filter settings [S3, unofficial][S4, unofficial].
*   **Uniforms:** Shader variables for texture sampling (e.g., `_VolumeTexLabels`, `_VolumeTexWeights`, `_HasWeights`, `_TFTex`, `_LabelCtrlTex`) and affine matrices [S6, unofficial].

**Steps:**

1.  **Texture Allocation:**
    *   Generate a texture ID using `glGenTextures(1)` or equivalent API call [S4, unofficial].
    *   Bind the texture to `GL_TEXTURE_3D` (or `Texture3D` in WebGPU/Engine) [S4, unofficial][S6, unofficial].
    *   Allocate memory with the specified internal format (e.g., `GL_RGBA32F`, `depth32float`, `rgba8unorm`) and dimensions [S3, unofficial][S4, unofficial][S5, unofficial].
    *   *Note:* For VRDF label-weighted volumes, create two separate 3D textures: one for labels and one for weights [S6, unofficial].

2.  **Parameter Configuration:**
    *   **Wrap Mode:** Set S/T/R wrap modes. Common values are `GL_REPEAT` for procedural noise or `GL_CLAMP_TO_EDGE` for finite datasets [S3, unofficial][S4, unofficial].
    *   **Filtering:** Set magnification and minification filters. `GL_LINEAR` is standard for smooth interpolation; `GL_NEAREST` is used for discrete labels or specific shadow maps [S3, unofficial][S4, unofficial][S5, unofficial].
    *   **SRGB/Compression:** Disable sRGB conversion (`SRGB = false`) and compression (`CompressionNone = true`) to preserve linear float data accuracy [S2, unofficial].
    *   **Mipmaps:** Disable mipmap generation (`MipGenSettings = TMGS_NoMipmaps`) unless explicitly required for LOD [S2, unofficial].

3.  **Data Normalization (Optional but Recommended):**
    *   If the input data is not in the range [0, 1], normalize it:
        $$ data_{norm} = \frac{data - min}{max - min} $$
        where $min$ and $max$ are the minimum and maximum values in the dataset [S4, unofficial].

4.  **Data Upload:**
    *   Upload the raw data to the GPU using `glTexImage3D` (OpenGL) or `device.queue.copyExternalImageToTexture` (WebGPU) [S4, unofficial][S5, unofficial].
    *   Specify the internal format (e.g., `GL_RED` for scalar, `GL_RGBA` for multi-channel) and data type (e.g., `GL_FLOAT`) [S4, unofficial].
    *   For VRDF, inject shader uniforms `_VolumeTexLabels` and `_VolumeTexWeights` pointing to the respective textures [S6, unofficial].

5.  **Binding and Uniform Setup:**
    *   Bind the texture to a specific texture unit (e.g., `GL_TEXTURE0`, `GL_TEXTURE1`, or image unit 1 for read-write access) [S3, unofficial][S4, unofficial][S1, unofficial].
    *   Set shader uniforms to reference the bound texture unit and any control parameters (e.g., `_HasWeights`, `_LabelCtrlTex`) [S1, unofficial][S6, unofficial].
    *   In engine-specific contexts (e.g., Unreal), update the resource on the rendering thread (`UpdateResource()`) and prevent streaming (`NeverStream = true`) [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_volume_texture(data, dimensions, internal_format="GL_RED", data_format="GL_RED", data_type="GL_FLOAT", wrap_mode="GL_REPEAT", filter_mode="GL_LINEAR"):
    # 1. Generate and bind texture object
    tex_id = allocate_new_texture_id()
    bind_to_texture_3d_target(tex_id)

    # 2. Configure parameters
    set_texture_parameter(tex_id, "WRAP_S", wrap_mode)
    set_texture_parameter(tex_id, "WRAP_T", wrap_mode)
    set_texture_parameter(tex_id, "WRAP_R", wrap_mode)
    set_texture_parameter(tex_id, "MAG_FILTER", filter_mode)
    set_texture_parameter(tex_id, "MIN_FILTER", filter_mode)

    # 3. Normalize data if needed
    min_val = min(data)
    max_val = max(data)
    if max_val != min_val:
        data = [(d - min_val) / (max_val - min_val) for d in data]
    else:
        data = [0.0] * len(data)

    # 4. Upload data
    allocate_and_fill_3d_texture(tex_id, internal_format, dimensions[0], dimensions[1], dimensions[2], data_format, data_type, data)

    # 5. Bind to texture unit and set uniforms
    select_active_texture_unit(0)
    bind_to_texture_3d_target(tex_id)
    set_integer_uniform("VolumeTex", 0)

    return tex_id

# Standard operation definitions
def allocate_new_texture_id():
    """Standard operation: generate a new texture object ID."""
    return 1

def bind_to_texture_3d_target(tex_id):
    """Standard operation: bind the texture to the 3D texture target."""
    pass

def set_texture_parameter(tex_id, param, value):
    """Standard operation: set a texture parameter (wrap mode or filter)."""
    pass

def allocate_and_fill_3d_texture(tex_id, internal_fmt, width, height, depth, fmt, typ, data):
    """Standard operation: allocate 3D texture memory and copy data."""
    pass

def select_active_texture_unit(unit):
    """Standard operation: select the active texture unit for binding."""
    pass

def set_integer_uniform(name, value):
    """Standard operation: set an integer shader uniform."""
    pass
```

## Subtopics

### [3D Texture Upload](4419-3d-texture-upload.md)
3D Texture Upload is the method of transferring host-side volumetric data into GPU memory as a `GL_TEXTURE_3D` object. It ensures data is contiguous and properly aligned. Unlike [Volume Atlas Texture Update](7157-volume-atlas-texture-update.md) which manages multiple volumes, or [Volume Texture Ping-Pong Swap](13951-volume-texture-ping-pong-swap.md) which handles double-buffering, this method focuses on the initial creation and upload. It differs from [3D Texture Initialization](13158-3d-texture-initialization.md) by focusing on data transfer rather than allocation and mipmap generation.

### [VRDF Texture Construction for Label-Weighted Volumes](6959-vrdf-texture-construction-for-label-weighted-volumes.md)
This method constructs GPU-accessible 3D textures for Unity volume rendering when input data is in 'anatomy_label_weighted' mode. It separates discrete labels and continuous weights into distinct 3D textures with specific filtering modes (point for labels, bilinear for weights) to support weighted raymarching. It serves as the runtime counterpart to VRDF file export, ensuring label and weight data are sampled correctly for opacity modulation.

### [Sparse Volume Texture Setup](7432-sparse-volume-texture-setup.md)
Sparse Volume Texture Setup imports large, sparse volumetric datasets (up to ~6 gigavoxels) into Unreal Engine 5 using Sparse Volume Textures (SVT). It solves the problem of rendering massive data without chunking artifacts by storing data in sparse tiles within a single large volume texture, circumventing the DirectX 12 API limit of 2048 voxels per dimension. Unlike debug viewers, it supports full lighting and emission, suitable for scientific visualization. It builds on [Volume Texture Setup](4055-volume-texture-setup.md) by defining the specific material and actor workflow.

### [Voxel Volume Initialization & Binding](12429-voxel-volume-initialization-binding.md)
Voxel Volume Initialization & Binding prepares a 3D texture object for use as a dense voxel grid. It allocates GPU memory, sets sampling filters, generates mipmaps, and binds the texture for both shader reading and image load/store writing.

### [Volume Texture Mapping with ROI](12595-volume-texture-mapping-with-roi.md)
Volume Texture Mapping with ROI renders volumetric data by mapping a Data Region of Interest (ROI) within a source memory buffer to a Geometry ROI in world space. It differs from full-volume methods by restricting rendering to a specified data subset via coordinate mapping, and from sparse methods by operating on dense grid textures managed directly by the OpenGL pipeline.

### Texture Setup
This variant involves loading a texture from a file (e.g., `./LDR_LLL1_16.png`) and creating a sampler with specific address modes ("repeat" for U/V, "nearest" for mag/min/mipmap filters) [S5, unofficial]. It creates a texture with size 512x512, format "depth32float", and usages "RENDER_ATTACHMENT" and "TEXTURE_BINDING" [S5, unofficial].

### VRDF Runtime Volume Rendering Setup
The runtime behavior of the VolumeDVR component, which parses VRDF files, builds GPU textures, and sets up shader uniforms for real-time 3D raymarched volume rendering with weight-driven transparency [S6, unofficial]. It reads the magic header 'VRDF0001' and builds GPU textures: Label texture (Texture3D, point filter), Weight texture (Texture3D, bilinear filter), 1D LUT (Texture2D) for colors/alpha, and _LabelCtrlTex (256x1 RGBAFloat) for dynamic UI control [S6, unofficial]. Injected shader uniforms include `_VolumeTexLabels`, `_VolumeTexWeights`, `_HasWeights`, `_TFTex`, and `_LabelCtrlTex` [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** O(N) for data upload, where N is the number of voxels [G].
*   **Memory Complexity:** O(N) for storing the volumetric data on the GPU [G].
*   **Performance:** Direct sampling from precomputed 3D textures (e.g., baked density and AO) leads to massive performance gains compared to procedural evaluation [S1, unofficial].
*   **Strengths:** Efficient for dense, regular grids; supports real-time rendering with proper filtering and binding [S6, unofficial].
*   **Limitations:** Not suitable for extremely sparse data without sparse texture extensions (see [Sparse Volume Texture Setup](7432-sparse-volume-texture-setup.md)); requires careful normalization to avoid precision issues [S4, unofficial].
*   **When to Use:** For dense volumetric data where the entire volume or large sub-volumes are needed for rendering [G].
*   **When Not to Use:** For highly sparse data (use [Sparse Volume Texture Setup](7432-sparse-volume-texture-setup.md)) or when only a small ROI is needed (use [Volume Texture Mapping with ROI](12595-volume-texture-mapping-with-roi.md)) [G].

## Background
The method originates from the need to efficiently render volumetric clouds and medical data on the GPU [S1, unofficial][S4, unofficial]. Early implementations involved procedural noise evaluation, which was computationally expensive [S1, unofficial]. The shift to precomputed 3D textures (baked density and AO) allowed for real-time rendering [S1, unofficial]. The VRDF format and its associated setup methods were developed to support label-weighted anatomical data in Unity [S6, unofficial]. Sparse volume textures were introduced to handle large datasets in Unreal Engine 5, circumventing the DirectX 12 API limit of 2048 voxels per dimension [S3, unofficial].

## Sources
[S1] Enhance volumetric clouds system with precomputed density, 3D AO and shadow transmittance, https://github.com/ricecake/boidsish/pull/708, fetched 2026-10-27 (unofficial)
[S2] JI20/unreal-splat, https://github.com/JI20/unreal-splat, fetched 2026-10-27 (unofficial)
[S3] Depersonalizc/volumetric-clouds, https://github.com/Depersonalizc/volumetric-clouds, fetched 2026-10-27 (unofficial)
[S4] GitHub - priscilla100/medical_volume_renderer, https://github.com/priscilla100/medical_volume_renderer/, fetched 2026-10-29 (unofficial)
[S5] Ne0nWinds/WebGPU-Volumetrics-Demo, https://github.com/Ne0nWinds/WebGPU-Volumetrics-Demo, fetched 2026-10-27 (unofficial)
[S6] guillaume-schneider/vrdf-sdk, https://github.com/guillaume-schneider/vrdf-sdk, fetched 2026-10-26 (unofficial)
