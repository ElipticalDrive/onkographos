# OpenGL GPU Multi Volume Ray Cast Mapper

Also called: OpenGL GPU Multi-Volume Ray Casting Mapper, OpenGL Volume Ray Caster, vtkOpenGLGPUMultiVolumeRayCastMapper

## Overview
The OpenGL GPU Multi Volume Ray Cast Mapper is an OpenGL-specific subclass of the GPU Multi-Volume Ray Casting Mapper that handles hardware extension checks, OpenGL object lifecycle management, and clipping/cropping plane setup for GPU volume rendering [S1, unofficial]. It is responsible for drawing the ray-cast image to the screen, handling hardware-specific rendering, texture loading, and framebuffer management [S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** `vtkRenderWindow` (context and size), `vtkVolume` (data, properties, transfer functions), `vtkImageData` (scalar field data), clipping planes, and cropping bounds [S1, unofficial][S3, unofficial].
- **Outputs:** A rendered image displayed on the screen via the current OpenGL context [S3, unofficial].

**Data Structures:**
- **Clipping/Cropping State:**
  - `ClippingPlane[MAX_NUMBER_OF_ADDITIONAL_VOLUMES+1]`: Array of `vtkPlane*` pointers storing clipping planes for primary and additional volumes [S1, unofficial].
  - `CroppingLowBounds[MAX_NUMBER_OF_ADDITIONAL_VOLUMES+1][3]`, `CroppingHighBounds[MAX_NUMBER_OF_ADDITIONAL_VOLUMES+1][3]`: Double arrays storing 3D bounding box coordinates for cropping regions per volume [S1, unofficial].
  - `Clipped[MAX_NUMBER_OF_ADDITIONAL_VOLUMES+1]`, `Cropped[MAX_NUMBER_OF_ADDITIONAL_VOLUMES+1]`, `ClippedModified[MAX_NUMBER_OF_ADDITIONAL_VOLUMES+1]`: Integer flags (0 or 1) tracking clipping/cropping state and modification status per volume [S1, unofficial].
- **Rendering State:**
  - `OpenGLObjectsCreated`: Integer flag (0 or 1) indicating if OpenGL objects (textures, buffers) have been created [S2, unofficial].
  - `ProgramShader`: OpenGL shader program ID, must be non-zero and linked [S2, unofficial].
  - `Supports_GL_ARB_texture_float`: Boolean flag set if the `GL_ARB_texture_float` extension has been loaded [S2, unofficial].
  - `LoadExtensionsSucceeded`: Boolean flag set if all required OpenGL extensions have been loaded [S2, unofficial].
  - `ReductionFactor`: Double value between 0.0 and 1.0 (exclusive) used to reduce the render viewport size based on rendering time [S2, unofficial][S3, unofficial].
  - `TimeToDraw`: Double value in seconds spent rendering the previous frame [S2, unofficial].
  - `allocatedTime`: Double value in seconds allocated to render the next frame [S2, unofficial].
  - `raycastMethod`: Enum value for raycasting method, ranging from `vtkOpenGLGPUMultiVolumeRayCastMapperMethodMaximumIntensityProjection` to `vtkOpenGLGPUMultiVolumeRayCastMapperMethodMinIPFourDependent` [S2, unofficial].
  - `componentMethod`: Enum value for component handling method [S2, unofficial].
  - `numberOfScalarComponents`: Integer, must be 1 or 4 [S2, unofficial].
  - `textureExtent`: Array of 6 integers defining texture extent, must be valid (min < max for each axis) [S2, unofficial].
  - `CellFlag`: Boolean flag indicating if extents are in cells (true) or points (false) [S2, unofficial].
  - `LoadedExtent`, `LoadedBounds`, `LoadedCellFlag`: State variables tracking the currently loaded scalar field texture [S2, unofficial].
  - `currentBlock`: Index of the current block being rendered [S2, unofficial].
  - `numberOfBlocks`: Total number of blocks [S2, unofficial].
  - `parallelProjection`: Boolean flag for parallel projection mode [S2, unofficial].
  - `MaskType`: Enum indicating the type of mask used, either `BinaryMaskType` or `LabelMapMaskType` [S3, unofficial].

**Numbered Steps:**
1. **Check Hardware Support:** Call `IsRenderSupported(window, property)` to verify if the hardware supports 3D texture mapping and required extensions for the given render window and volume property. Returns 1 if supported, 0 otherwise [S1, unofficial][S3, unofficial].
2. **Load Extensions:** Call `LoadExtensions(window)` to load required and optional OpenGL extensions. Sets `Supports_GL_ARB_texture_float` if loaded [S3, unofficial].
3. **Create OpenGL Objects:** Call `CreateOpenGLObjects(ren)` to allocate OpenGL objects such as textures, buffers, and fragment program IDs [S3, unofficial].
4. **Allocate Framebuffers:** Call `AllocateFrameBuffers(ren)` to allocate GPU memory for framebuffers based on the window size [S3, unofficial].
5. **Load Scalar Field Data:** Call `LoadScalarField(input, input2, textureExtent, volume)` to load scalar field data into a 3D texture on the GPU. Handles point or cell-based extents. If the input data has changed (timestamp or data change), a clone of the `vtkImageData` is created, and extents are transformed to handle non-zero starting values (a workaround for GPUVolumeRayCastMapper limitations) [S1, unofficial][S3, unofficial].
    - *Pitfall:* If `input` or `input2` (or any additional input) is NULL, the method fails silently or with an error macro [S1, unofficial].
    - *Pitfall:* If cropping planes are invalid (min >= max for any axis), rendering fails silently [S1, unofficial].
6. **Update Transfer Functions:**
    - Call `UpdateColorTransferFunction(vol, numberOfScalarComponents)` to update the color transfer function on the GPU [S3, unofficial].
    - Call `UpdateOpacityTransferFunction(vol, numberOfScalarComponents, level)` to update the opacity transfer function on the GPU [S3, unofficial].
7. **Clip Bounding Box:** Call `ClipBoundingBox(ren, worldBounds, vol)` to clip the bounding box with clipping planes and near/far planes [S3, unofficial].
8. **Render Volume:** Depending on the mode, call one of the following:
    - `RenderWholeVolume(ren, vol)` to render the entire volume [S3, unofficial].
    - `RenderRegions(ren, vol)` to render specific regions [S3, unofficial].
    - `RenderSubVolume(ren, bounds, vol)` to render a subvolume with given bounds [S3, unofficial].
    - `RenderClippedBoundingBox(tcoordFlag, currentBlock, numberOfBlocks, renWin)` to render the clipped bounding box [S3, unofficial].
9. **Copy to Texture:** Call `CopyFBOToTexture()` to copy the color buffer state from the framebuffer object to a texture [S3, unofficial].
10. **Render to Screen:** Call `RenderTextureToScreen(ren)` to render the offscreen buffer to the screen [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_opengl_multi_volume(window, renderer, volume, additional_volumes):
    # 1. Check hardware support
    if not is_render_supported(window, volume.property):
        return False

    # 2. Load extensions
    load_extensions(window)
    supports_float = supports_gl_arb_texture_float()

    # 3. Create OpenGL objects if not already created
    if not opengl_objects_created:
        create_opengl_objects(renderer)
        allocate_framebuffers(renderer)
        opengl_objects_created = True

    # 4. Validate inputs and cropping planes
    if volume.input is None or volume.input2 is None:
        raise ValueError("At least one of Inputs is NULL but is required")
    if volume.cropping and (volume.cropping_region_planes[0] >= volume.cropping_region_planes[1] or
                            volume.cropping_region_planes[2] >= volume.cropping_region_planes[3] or
                            volume.cropping_region_planes[4] >= volume.cropping_region_planes[5]):
        return False

    # 5. Load scalar field data
    if data_changed(volume.input, last_input):
        clone = shallow_copy(volume.input)
        transform_extents(clone)
        load_scalar_field_to_gpu(clone, texture_extent, volume)
        last_input = clone

    # 6. Update transfer functions
    update_color_transfer_function(volume, volume.number_of_scalar_components)
    update_opacity_transfer_function(volume, volume.number_of_scalar_components, level)

    # 7. Clip bounding box
    clip_bounding_box(renderer, volume.world_bounds, volume)

    # 8. Compute reduction factor
    reduction_factor = compute_reduction_factor(allocated_time, time_to_draw)
    if reduction_factor < 1.0:
        render_viewport_size *= reduction_factor

    # 9. Render volume
    if parallel_projection:
        render_whole_volume_parallel(renderer, volume)
    else:
        render_whole_volume_perspective(renderer, volume)

    # 10. Copy FBO to texture and render to screen
    copy_fbo_to_texture()
    render_texture_to_screen(renderer)

    # Update timing stats
    time_to_draw = get_current_time()

def is_render_supported(window, property):
    # Returns 1 if hardware supports 3D texture mapping and required extensions, else 0
    return 1

def load_extensions(window):
    # Loads required and optional OpenGL extensions
    global supports_gl_arb_texture_float
    supports_gl_arb_texture_float = True

def supports_gl_arb_texture_float():
    return supports_gl_arb_texture_float

def create_opengl_objects(renderer):
    # Creates textures, buffers, and fragment program IDs
    pass

def allocate_framebuffers(renderer):
    # Allocates GPU memory for framebuffers based on window size
    pass

def data_changed(input_data, last_input):
    # Checks if timestamp or data has changed
    return input_data != last_input

def shallow_copy(input_data):
    # Returns a shallow copy of the input image data
    return input_data

def transform_extents(image_data):
    extents = image_data.get_extent()
    origin = image_data.get_origin()
    spacing = image_data.get_spacing()
    for cc in range(3):
        origin[cc] = origin[cc] + extents[2 * cc] * spacing[cc]
        extents[2 * cc + 1] -= extents[2 * cc]
        extents[2 * cc] -= extents[2 * cc]
    image_data.set_origin(origin)
    image_data.set_extent(extents)

def load_scalar_field_to_gpu(clone, texture_extent, volume):
    # Loads scalar field data into a 3D texture on the GPU
    pass

def update_color_transfer_function(volume, num_components):
    # Updates color transfer function on GPU
    pass

def update_opacity_transfer_function(volume, num_components, level):
    # Updates opacity transfer function on GPU
    pass

def clip_bounding_box(renderer, world_bounds, volume):
    # Clips bounding box with clipping planes and near/far planes
    pass

def compute_reduction_factor(allocated_time, time_to_draw):
    # Computes reduction factor constrained to (0.0, 1.0]
    if allocated_time > 0:
        factor = time_to_draw / allocated_time
        if factor > 1.0:
            return 1.0
        elif factor <= 0.0:
            return 0.001
        else:
            return factor
    return 1.0

def render_whole_volume_parallel(renderer, volume):
    pass

def render_whole_volume_perspective(renderer, volume):
    pass

def copy_fbo_to_texture():
    pass

def render_texture_to_screen(renderer):
    pass

def get_current_time():
    return 0.016
```

**Parameters with Typical Values:**
- `frameRate`: Default 10.0 frames per second (range 0.01 to 60.0) [S2, unofficial].
- `reductionFactor`: Default 1.0 (no reduction), range (0.0, 1.0) [S2, unofficial].
- `opacityWindow`: Default 4096 [S2, unofficial].
- `opacityLevel`: Default 2048 [S2, unofficial].
- `blendType`: Default 0 (MIP) [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Invalid Cropping Planes:** If cropping planes define a zero or negative volume (e.g., min >= max), the method fails silently without an error message [S1, unofficial].
- **NULL Inputs:** If any of the required inputs (primary or additional) are NULL, the method fails with an error macro [S1, unofficial].
- **Non-Zero Extents:** GPU volume ray cast mappers may not handle extents starting from non-zero values correctly. A workaround transforms the origin and extents to start from zero [S1, unofficial].
- **Color Channels:** If color channels are not 3, rendering might be disabled or fail depending on the implementation's strictness [S1, unofficial].

## Subtopics

### Four-Component Volume Rendering Fragment Shader
A GLSL fragment shader implementation for volume rendering that handles datasets with four components (e.g., RGBA or RGB+Alpha) by extracting scalar values and computing colors from a single `vec4` input sample [S3, unofficial]. It targets GLSL version 110 (`#version 110`) [S3, unofficial]. The shader defines a function `scalarFromValue` that takes a `vec4 value` and returns the `w` component (alpha/4th channel) as a float [S3, unofficial]. It also defines `colorFromValue` and `colorFromValue2`, which take a `vec4 value` and return a `vec4` where the RGB components are taken from the input's xyz and the alpha is hardcoded to 1.0 [S3, unofficial]. The comment notes that 'value' should be thought of as an object, implying the shader treats the input vector as a structured data entity rather than just raw color data [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Proportional to the volume data size (stored in 3D textures) and framebuffer size [S3, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales with GPU hardware capabilities. Requires support for 3D texture mapping and potentially `GL_ARB_texture_float` [S1, unofficial][S2, unofficial].
- **Strengths:** Supports multiple volumes, adaptive sampling, masking, and AMR mode (via parent class). Handles clipping and cropping efficiently on the GPU [S1, unofficial][S2, unofficial].
- **Limitations:** Requires specific OpenGL extensions. May fail silently on invalid inputs or unsupported hardware [S1, unofficial]. Limited to OpenGL context [S1, unofficial].
- **When to use:** When using VTK with OpenGL rendering backend and needing to render multiple volumes with hardware acceleration [S1, unofficial].
- **When not to use:** When hardware does not support required OpenGL extensions or 3D texture mapping [S1, unofficial].

## Background
The OpenGL GPU Multi Volume Ray Cast Mapper is part of the Visualization Toolkit (VTK) library [S2, unofficial]. It is an OpenGL-specific implementation of the GPU Multi-Volume Ray Casting Mapper, which was developed to provide hardware-accelerated volume rendering for multiple volumes [S1, unofficial]. The class manages the rendering pipeline through PreRender, RenderBlock, and PostRender hooks, handling the complexities of OpenGL object lifecycle and extension management [S1, unofficial][S2, unofficial]. It is used in VTK applications that require interactive, multi-volume visualization with clipping, cropping, and adaptive sampling [S2, unofficial].

## Sources
[S1] bozorgi/VTKMultiVolumeRayCaster, https://github.com/bozorgi/VTKMultiVolumeRayCaster, fetched 2026-10-26 (unofficial)
[S2] karlkrissian/vtkMultiVolRen, https://github.com/karlkrissian/vtkMultiVolRen, fetched 2026-10-26 (unofficial)
[S3] midas-journal/midas-journal-856, https://github.com/midas-journal/midas-journal-856, fetched 2026-10-26 (unofficial)
