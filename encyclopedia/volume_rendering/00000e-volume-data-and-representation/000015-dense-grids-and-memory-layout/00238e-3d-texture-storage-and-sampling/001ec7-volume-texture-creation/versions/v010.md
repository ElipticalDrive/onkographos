# Volume Texture Creation

Also called: 3D Volume Texture Creation

## Overview
Volume Texture Creation allocates GPU memory and populates it with volumetric data (scalar fields, gradients, or transfer functions) for efficient sampling by rendering shaders [S1, unofficial][S2, unofficial][S4, unofficial]. It solves the problem of transferring host-side volumetric representations into device-local memory structures that shaders can efficiently sample [G].

## How it works
### Inputs and Outputs
*   **Inputs**: Host-side volumetric data (scalar fields, gradients, transfer functions), volume dimensions $(dim.x, dim.y, dim.z)$, and API-specific descriptors [S2, unofficial][S4, unofficial].
*   **Outputs**: GPU texture objects (e.g., `cudaTextureObject_t`, `GLuint`) bound to memory containing the volume data [S2, unofficial].

### Data Structures
#### CUDA Volume Data
*   **3D CUDA Array (`cudaArray_t`)**: Stores scalar volume data [S2, unofficial].
    *   Format: `cudaChannelFormatKindFloat` for float data [S2, unofficial].
    *   Extent: Defined by volume dimensions $(dim.x, dim.y, dim.z)$ [S2, unofficial].
*   **CUDA Resource Descriptor (`cudaResourceDesc`)**:
    *   `resType`: `cudaResourceTypeArray` [S2, unofficial].
    *   `res.array.array`: Pointer to the target `cudaArray_t` [S2, unofficial].
*   **CUDA Texture Descriptor (`cudaTextureDesc`)**:
    *   `normalizedCoords`: `true` [S2, unofficial].
    *   `filterMode`: `cudaFilterModeLinear` [S2, unofficial].
    *   `addressMode[0-2]`: `cudaAddressModeClamp` [S2, unofficial].
    *   `readMode`: `cudaReadModeElementType` [S2, unofficial].

#### OpenGL Volume Data
*   **3D Attenuation Texture**:
    *   Internal Format: `GL_R16` [S4, unofficial].
    *   Data Type: `GL_UNSIGNED_SHORT` [S4, unofficial].
    *   Data Range: $[0, 1]$ representing attenuation per distance [S4, unofficial].
*   **3D Gradient Texture**:
    *   Internal Format: `GL_RGB16F` [S4, unofficial].
    *   Data Type: `GL_FLOAT` [S4, unofficial].
    *   Data Range: $[-1, +1]$ per component [S4, unofficial].
*   **1D Transfer Function Texture**:
    *   Internal Format: `GL_RGBA16` [S4, unofficial].
    *   Data Type: `GL_UNSIGNED_SHORT` [S4, unofficial].
    *   Data Range: $[0, 1]$ per component [S4, unofficial].

### Steps
#### CUDA Implementation (Dense Scalar)
1.  **Create Channel Format**: Define channel format for float data [S2, unofficial].
2.  **Allocate 3D Array**: Allocate a 3D CUDA array with extent defined by volume dimensions $(dim.x, dim.y, dim.z)$ [S2, unofficial].
3.  **Configure Copy Parameters**:
    *   Set `cudaMemcpy3DParms`.
    *   `srcPtr`: Pointer to host scalar data (`hostScalar`) [S2, unofficial].
    *   `srcPitch`: Calculated as $dim.x \times sizeof(float)$ [S2, unofficial].
    *   `dstArray`: Target `cudaArray_t` (`m_arrayField`) [S2, unofficial].
    *   `extent`: Matches volume dimensions [S2, unofficial].
    *   `kind`: `cudaMemcpyHostToDevice` [S2, unofficial].
4.  **Execute Copy**: Execute the 3D memory copy [S2, unofficial].
5.  **Initialize Resource Descriptor**:
    *   Set `resType` to `cudaResourceTypeArray` [S2, unofficial].
    *   Set `res.array.array` to point to the target `cudaArray_t` [S2, unofficial].
6.  **Initialize Texture Descriptor**:
    *   Set `normalizedCoords` to `true` [S2, unofficial].
    *   Set `filterMode` to `cudaFilterModeLinear` [S2, unofficial].
    *   Set `addressMode[0-2]` to `cudaAddressModeClamp` [S2, unofficial].
    *   Set `readMode` to `cudaReadModeElementType` [S2, unofficial].
7.  **Create Texture Object**: Call `cudaCreateTextureObject` with the resource and texture descriptors [S2, unofficial].

#### OpenGL Implementation (Dense Scalar/Gradient/TF)
1.  **Create Attenuation Texture**:
    *   Call `glTexImage3D(GL_TEXTURE_3D, 0, GL_R16, dimX, dimY, dimZ, 0, GL_RED, GL_UNSIGNED_SHORT, volumeTexMap)` [S4, unofficial].
    *   `volumeTexMap` is a 1D array of $dimX \times dimY \times dimZ$ unsigned short integers [S4, unofficial].
2.  **Create Gradient Texture**:
    *   Call `glTexImage3D(GL_TEXTURE_3D, 0, GL_RGB16F, dimX, dimY, dimZ, 0, GL_RGB, GL_FLOAT, gradientTexMap)` [S4, unofficial].
    *   `gradientTexMap` is a 1D array of $dimX \times dimY \times dimZ$ floats [S4, unofficial].
3.  **Create Transfer Function Texture**:
    *   Call `glTexImage1D(GL_TEXTURE_1D, 0, GL_RGBA16, 256, 0, GL_RGBA, GL_UNSIGNED_SHORT, transferTex)` [S4, unofficial].
    *   `transferTex` is a 1D array of 4-tuples (RGBA) of unsigned short integers [S4, unofficial].
    *   Size is typically 256, providing sufficient precision; larger arrays provide more precision [S4, unofficial].
    *   RGB components store diffuse color $k_d$, Alpha component stores modified attenuation $\tau'$ [S4, unofficial].

#### Splat Texture Management (Variant)
1.  **Create Texture**: Instantiate `THREE.DataArrayTexture` with data, width, height, depth [S5, unofficial].
2.  **Set Properties**:
    *   `format`: `THREE.RGBAIntegerFormat` [S5, unofficial].
    *   `type`: `THREE.UnsignedIntType` [S5, unofficial].
    *   `magFilter`: `THREE.NearestFilter` [S5, unofficial].
    *   `minFilter`: `THREE.NearestFilter` [S5, unofficial].
    *   `generateMipmaps`: `false` [S5, unofficial].
3.  **Ensure SH Texture Padding**:
    *   Calculate padded size as $maxSplats \times 4$ [S5, unofficial].
    *   If input data length is less than padded size, allocate a new `Uint32Array` of that size, copy data into it, and replace the original reference [S5, unofficial].

#### Volume Texture Atlas Export (Variant)
1.  **Create Atlas Array**: Create an RGBA uint8 atlas array of shape `(rows * height, cols * width, 4)` initialized to zero [S6, unofficial].
2.  **Set Alpha Channel**: Set the Alpha channel to 255: `atlas[:, :, 3] = 255` [S6, unofficial].
3.  **Copy Slices**:
    *   Iterate $z\_index$ from $0$ to $depth-1$ [S6, unofficial].
    *   Calculate row and column: $row, column = divmod(z\_index, cols)$ [S6, unofficial].
    *   Calculate offsets: $y0 = row \times height$, $x0 = column \times width$ [S6, unofficial].
    *   Copy `result.density[z_index]` to `atlas[y0:y0+height, x0:x0+width, 0]` [S6, unofficial].
4.  **Export**: Import as Texture2D (Masks/Linear) and use 'Create Volume Texture' to generate the 3D resource (specific to Unreal Engine 5) [S6, unofficial].

### Parameters
*   **CUDA**: Volume dimensions $(dim.x, dim.y, dim.z)$ [S2, unofficial].
*   **OpenGL**:
    *   Attenuation/Gradient: $dimX, dimY, dimZ$ [S4, unofficial].
    *   Transfer Function: Size typically 256 [S4, unofficial].
*   **Splat**: $maxSplats$ (maximum number of splats supported) [S5, unofficial].
*   **Atlas**:
    *   $tile\_columns$: Typically equal to volume width [S6, unofficial].
    *   $tile\_rows$: Typically 1 for single-row layout [S6, unofficial].
*   **VTK (Context)**:
    *   $vol$: `vtkVolume` pointer containing transfer function data [S1, unofficial].
    *   $numberOfScalarComponents$: Integer specifying scalar component count; must be exactly 1 or 4 [S1, unofficial].

### Edge Cases and Pitfalls
*   **VTK Scalar Components**: Fails or is invalid if $numberOfScalarComponents$ is not 1 or 4 [S1, unofficial].
*   **Splat Data Length**: If data length is zero or undefined, `getTextureSize` receives $\max(1, 0) = 1$ to prevent degenerate texture dimensions [S5, unofficial].
*   **Precision**: OpenGL converts CPU-side data (whether `GL_UNSIGNED_SHORT` or `GL_FLOAT`) to values in $[0,1]$ in the textures [S4, unofficial].

## Subtopics

### [Trilinear Volume Sampling for Texture Generation](2726-trilinear-volume-sampling-for-texture-generation.md)
Retrieves scalar or vector attributes from a 3D voxel grid at continuous surface positions by interpolating values from the surrounding 2x2x2 neighborhood of active grid points. It enables spatially coherent attribute coding and direct surface queries without UV mapping.

### [Texture Generation](2769-texture-generation.md)
Allocates and populates GPU texture memory with rendered volume or planar image data for subsequent sampling. It focuses on texture object allocation and data upload rather than interpolation logic, and typically handles single 2D planes or temporal buffers rather than layered 3D arrays [G].

### [Texture Array Loading](3575-texture-array-loading.md)
Assembles a list of 2D images into a single WebGL `gl.TEXTURE_2D_ARRAY` object for 3D coordinate sampling. It solves the problem of mapping discrete image layers into a contiguous GPU texture buffer.

### [Volume Context and Configuration](3577-volume-context-and-configuration.md)
Establishes the rendering state and data layout metadata required by a volume rendering engine to interpret raw voxel data. It configures the logical description of the volume, including dimensions, voxel structure, and field offsets, so that the renderer can correctly traverse and shade the data.

### [Volume Texture Setup](4055-volume-texture-setup.md)
CPU-side method for configuring GPU-accessible 3D textures for volume rendering, handling texture creation, parameter binding, and uniform updates. It solves the problem of preparing raw volumetric data (scalar fields, classified RGBA, or spectral data) for consumption by ray marching or shadow baking shaders by ensuring data is contiguous, properly aligned, and correctly filtered. The method focuses on the initial allocation, configuration, and binding of the texture object. It differs from [Sparse Volume Texture Setup](7432-sparse-volume-texture-setup.md) by operating on dense grids rather than sparse tiles.

### [Texture Slabs](7262-texture-slabs.md)
Loads 3D density data into graphics card texture map memory, treating the volume as a series of slabs between slices. It differs from standard ray casting by enabling pre-integration of the volume rendering integral, which allows efficient accumulation of color and opacity along rays.

### [GPU Memory and Buffer Construction](8345-gpu-memory-and-buffer-construction.md)
Defines the mechanisms for allocating, initializing, and managing GPU-accessible memory resources (textures, buffers, framebuffers) required to store and render volumetric data [G]. It solves the problem of transferring host-side volumetric representations into device-local memory structures that shaders can efficiently sample [G]. It differs from [Volume Texture Creation](1857-volume-texture-creation.md) by focusing on the low-level resource allocation and memory management (staging buffers, texture objects, framebuffers) rather than the high-level API calls for texture generation, and from [Trilinear Volume Sampling for Texture Generation](2726-trilinear-volume-sampling-for-texture-generation.md) by handling the data layout and binding rather than the interpolation logic [G].

### [Texture Creation from Palette](12958-texture-creation-from-palette.md)
Creates a 256×1 texture from a 1D palette array for volume rendering, handling the byte-order conversion required when the source data is stored as 32-bit integers. It differs from general volume texture generation by mapping the palette to a 2D texture and explicitly addressing the endianness reversal pitfall where shader sRGB sampling relies on the specific R, G, B, A byte layout resulting from the little-endian interpretation of the reversed uint.

### GPU Volume Rendering Data Setup
Stores attenuation values $\tau[x,y,z]$ in a 3D texture of scalar values, typically 16-bit in range $[0,1]$, representing attenuation per distance [S4, unofficial]. Stores pre-computed gradients $\nabla\tau[x,y,z]$ in a 3D texture of 3-tuples, where each component is a 16-bit float in range $[-1,+1]$ [S4, unofficial]. Stores transfer function $f: \tau \rightarrow k_d, \tau'$ in a 1D texture of 4-tuples, with RGB storing $k_d$ and Alpha storing $\tau'$, both 16-bit in $[0,1]$ [S4, unofficial]. Transfer function texture size is typically 256, providing enough precision, though larger arrays provide more precision [S4, unofficial].

### Splat Texture Management
Creates a texture from a `Uint32Array` by instantiating `THREE.DataArrayTexture` with data, width, height, depth, then setting format to `THREE.RGBAIntegerFormat`, type to `THREE.UnsignedIntType`, magFilter and minFilter to `THREE.NearestFilter`, and generateMipmaps to false [S5, unofficial]. When ensuring an SH texture, calculates padded size as $maxSplats \times 4$; if input data length is less than padded size, allocates a new `Uint32Array` of that size, copies data into it, and replaces the original reference [S5, unofficial]. If data.length is zero or undefined, `getTextureSize` receives $\max(1, 0) = 1$ to prevent degenerate texture dimensions [S5, unofficial].

### Volume Texture Atlas Export
Creates an RGBA uint8 atlas array of shape `(rows * height, cols * width, 4)` initialized to zero, then sets the Alpha channel to 255 (`atlas[:, :, 3] = 255`) [S6, unofficial]. Iterates $z\_index$ from $0$ to $depth-1$, calculates row and column via $row, column = divmod(z\_index, cols)$, calculates offsets $y0 = row \times height$ and $x0 = column \times width$, and copies `result.density[z_index]` to `atlas[y0:y0+height, x0:x0+width, 0]` [S6, unofficial]. Designed for Unreal Engine 5, which requires creating a Volume Texture from a Texture2D atlas; the atlas is imported as a Texture2D (Masks/Linear), then 'Create Volume Texture' generates the 3D resource [S6, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: Linear filtering and normalized coordinates in CUDA descriptors enable efficient hardware-accelerated sampling [S2, unofficial].
*   **Strengths**: Direct GPU access, hardware filtering, support for various data types (scalar, gradient, TF) [S2, unofficial][S4, unofficial].
*   **Limitations**: Not given in the sources.

## Background
Volume texture creation is a fundamental technique in GPU-accelerated volume rendering, enabling the transfer of volumetric data from CPU memory to GPU texture units for efficient sampling during ray casting or splatting [S2, unofficial][S4, unofficial]. It has been implemented across various APIs including CUDA and OpenGL [S2, unofficial][S4, unofficial].

## Sources
[S1] bozorgi/VTKMultiVolumeRayCaster, https://github.com/bozorgi/VTKMultiVolumeRayCaster, fetched 2026-10-26 (unofficial)
[S2] Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, https://github.com/Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, fetched 2026-10-27 (unofficial)
[S3] dongeronimo/webgpu_volume_renderer_demo, https://github.com/dongeronimo/webgpu_volume_renderer_demo, fetched 2026-10-29 (unofficial)
[S4] CISC/CMPE 454, GPU Volume Rendering, https://watkins.cs.queensu.ca/~jstewart/454/notes/44/44-gpu-volume-rendering.html, fetched 2026-10-30 (unofficial)
[S5] WilliamLiu-1997/Gaussian-Splat-Lite, https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite, fetched 2026-10-27 (unofficial)
[S6] mingtu149411/Noise-Cloud, https://github.com/mingtu149411/Noise-Cloud, fetched 2026-10-27 (unofficial)
[S7] Textures Volumiques pour la Synthèse d'Images, https://inria.hal.science/tel-05723119v1, fetched 2026-10-26 (unofficial)
