# GPU Multi-Volume Ray Casting Mapper

Also called: Dual-input volume mapper, GPU Multi Volume Ray Cast Mapper, Multi-volume GPU ray casting mapper, Multi-volume ray cast mapper, Multi-volume ray casting, vtkGPUMultiVolumeRayCastMapper

## Overview
The GPU Multi-Volume Ray Casting Mapper is a volume rendering technique that renders multiple volume datasets simultaneously by extending the single-volume `vtkGPUVolumeRayCastMapper` to accept multiple `vtkImageData` datasets and `vtkVolumeProperty` objects, using GPU shaders for ray traversal and compositing [S1, unofficial]. It solves the performance bottleneck of CPU-based multi-volume rendering by offloading heavy spatial calculations and alpha compositing to the GPU . Unlike its sibling `vtkGPUVolumeRayCastMapper`, which handles a single volume, this mapper supports simultaneous rendering of two (or more, via extension) input datasets, canonical view pre-rendering, interactive cropping, and automatic extent normalization for GPU compatibility [S2, unofficial]. It sets itself apart from other multi-volume approaches by using GLSL shaders for general GPU programming, which are faster and supported by more devices than OpenCL [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two or more `vtkImageData` datasets (scalar fields) and corresponding `vtkVolumeProperty` objects (transfer functions). The primary input is connected to port 0, additional inputs to subsequent ports. An optional `vtkImageData` mask input can be provided.
*   **Outputs:** A 2D color buffer (framebuffer) containing the composited volume rendering result.

**Data Structures:**
*   **Class Members:**
    *   `TransformedInput`, `TransformedInput2`: `vtkImageData*` pointers storing the first and second transformed input datasets respectively [S3, unofficial].
    *   `LastInput`, `LastInput2`: `vtkImageData*` pointers used to check if input data has changed since the last `Render()` call [S3, unofficial].
    *   `Property[MAX_NUMBER_OF_ADDITIONAL_VOLUMES]`: Array of `vtkVolumeProperty*` storing transfer functions for additional volumes [S1, unofficial].
    *   `ClippedCroppingRegionPlanes[6]`: Array of doubles defining clipping planes (min/max for x, y, z) [S3, unofficial].
    *   `MaskInput`: `vtkImageData*` for binary or label map masking [S2, unofficial].
    *   `SecondInputUserTransform`: `vtkTransform*` for user-defined transformation of the second volume [S2, unofficial].
*   **Shader Uniforms:**
    *   `sampler3D dataSetTexture[MAX_NUMBER_OF_VOLUMES]`: 3D textures for volume data [S1, unofficial].
    *   `sampler1D opacityTexture[MAX_NUMBER_OF_VOLUMES]`: 1D textures for opacity transfer functions [S1, unofficial].
    *   `mat4 P1toPN[MAX_NUMBER_OF_VOLUMES-1]`: Transformation matrices from volume 1 to N [S1, unofficial].
    *   `vec3 lowBounds[MAX_NUMBER_OF_VOLUMES]`, `highBounds[MAX_NUMBER_OF_VOLUMES]`: Bounding box info for each volume [S1, unofficial].
    *   `int Number_Of_Volumes`: Count of active volumes [S1, unofficial].
    *   `vec3 ClippingplanesNormal[MAX_NUMBER_OF_VOLUMES]`, `ClippingplanesOrigins[MAX_NUMBER_OF_VOLUMES]`: Clipping plane definitions [S1, unofficial].
    *   `int clipped[MAX_NUMBER_OF_VOLUMES]`: Clipping flags [S1, unofficial].

**Steps:**

1.  **Initialization:**
    *   Probe GPU list to get dedicated video memory. If 0, use dedicated system memory. If both 0, set `MaxMemoryInBytes` to 128MB [S3, unofficial].
    *   Initialize parameters: `AutoAdjustSampleDistances=1`, `ImageSampleDistance=1.0`, `MinimumImageSampleDistance=1.0`, `MaximumImageSampleDistance=10.0`, `SampleDistance=1.0`, `FinalColorWindow=1.0`, `FinalColorLevel=0.5`, `MaskBlendFactor=1.0f`, `MaskType=LabelMapMaskType`, `MaxMemoryFraction=0.75`, `ReportProgress=true` [S2, unofficial].

2.  **Input Validation and Transformation:**
    *   Get `Input(0)` and `Input(1)`. If either is NULL, set `goodSoFar` to 0 and log error [S3, unofficial].
    *   Check cropping planes: if `Cropping` is true and any min plane >= max plane (`Planes[0]>=Planes[1] || Planes[2]>=Planes[3] || Planes[4]>=Planes[5]`), set `goodSoFar` to 0 silently [S3, unofficial].
    *   If `LastInput` != `input` OR `input` MTime > `TransformedInput` MTime, update `LastInput` and create shallow copy into `TransformedInput` [S3, unofficial].
    *   **Extent Normalization Workaround:** The GPU mapper cannot handle extents starting from non-zero values. For each cloned input:
        *   Get extents and origin/spacing.
        *   Adjust origin: `origin[cc] = origin[cc] + extents[2*cc]*spacing[cc]` [S2, unofficial].
        *   Normalize extents: `extents[2*cc+1] -= extents[2*cc]; extents[2*cc] -= extents[2*cc];` [S2, unofficial].
        *   Set new origin and extent [S3, unofficial].
    *   Repeat for `input2` [S2, unofficial].

3.  **Transform Setup:**
    *   For each additional volume (N), compute a transformation matrix from the first volume's texture coordinates to the Nth volume's texture coordinates. This matrix combines the world-to-texture-N transform, the inverse world-to-texture-1 transform, and a user-defined transform (`SetAdditionalInputUserTransform`) [S1, unofficial]. Store these in `TextureCoord_1toN[]` array [S1, unofficial].

4.  **Clipping/Cropping Init:**
    *   Initialize clipping planes (up to 6 cropping planes, 1 clipping plane) per volume. Convert these planes from world coordinates to texture coordinates just before rendering and pass them to shaders via uniform variables [S1, unofficial].

5.  **Render Method:**
    *   Check `GeneratingCanonicalView` flag. If true, call `CanonicalViewRender` and return [S2, unofficial].
    *   Otherwise, invoke `VolumeMapperRenderStartEvent`, start timer, call `ValidateRender` [S2, unofficial].
    *   If valid, call `GPURender` [S2, unofficial].
    *   Stop timer, record `TimeToDraw`, update `SmallTimeToDraw` or `BigTimeToDraw` based on `vol->GetAllocatedRenderTime() < 1.0`, invoke `VolumeMapperRenderEndEvent` [S2, unofficial].

6.  **Shader Ray Traversal (GLSL):**
    *   **Initialization:** Initialize `pos` (entry position for volume 0), `rayDir` (incremental vector in texture space), `tMax` (max ray length), and `destColor` (initial color via `initialColor()`) [S1, unofficial]. Set `remainOpacity = 1.0 - destColor.a` [S1, unofficial].
    *   **Loop:** While `inside` is true:
        *   `inside` is true if `t < tMax`, `remainOpacity >= 0.0039` (1/255), and `pos` is within `lowBounds[0]` and `highBounds[0]` [S1, unofficial].
        *   For each additional volume `iii` from 0 to `Number_Of_Volumes-2`, compute transformed position: `posX[iii] = vec3(P1toPN[iii]*vec4(pos,1))` [S1, unofficial].
        *   **Volume 0:** If `pos` is within bounds and not clipped, sample `value[0] = texture3D(dataSetTexture[0], pos)`, compute `scalar[0] = scalarFromValue(value[0])`, sample `opacity[0] = texture1D(opacityTexture[0], scalar[0])` [S1, unofficial].
        *   **Volumes 1 to N:** If `posX[xx-1]` is within bounds and not clipped, sample `value[xx] = texture3D(dataSetTexture[xx], posX[xx-1])`, compute `scalar[xx] = scalarFromValue(value[xx])`, sample `opacity[xx] = texture1D(opacityTexture[xx], scalar[xx])` [S1, unofficial].
        *   **Compositing:** For each volume `vol` where `opacity[vol].a > 0.0`:
            *   Compute `color[vol] = shade(vol, value[vol]) * opacity[vol].a` [S1, unofficial].
            *   Update `destColor = destColor + color[vol] * remainOpacity` [S1, unofficial].
            *   Update `remainOpacity = remainOpacity * (1.0 - opacity[vol].a)` [S1, unofficial].
        *   **Advance Ray:** `pos = pos + rayDir`, `t += 1.0` [S1, unofficial].
    *   **Final Output:** `gl_FragColor = destColor`, `gl_FragColor.a = 1.0 - remainOpacity` [S1, unofficial].

**Parameters:**
*   `MAX_NUMBER_OF_ADDITIONAL_VOLUMES`: Compile-time constant. 3 on Apple platforms, 4 on others [S1, unofficial].
*   `MAX_NUMBER_OF_VOLUMES`: 4 on Apple platforms, 5 otherwise [S1, unofficial].
*   `SampleDistance`: Distance between sample points along the ray. Default 1.0 [S3, unofficial].
*   `ImageSampleDistance`: Sampling distance in XY image dimensions. Default 1.0. Clamped to [0.1, 100.0] [S3, unofficial].
*   `MinimumImageSampleDistance`: Lower bound for adaptive sample distance. Default 1.0. Clamped to [0.1, 100.0] [S3, unofficial].
*   `MaximumImageSampleDistance`: Upper bound for adaptive sample distance. Default 10.0. Clamped to [0.1, 100.0] [S3, unofficial].
*   `AutoAdjustSampleDistances`: Boolean flag. Default 1 (true) [S3, unofficial].
*   `MaxMemoryInBytes`: Maximum GPU memory allocation. Defaults to hardware-computed limit; 128MB if unavailable [S3, unofficial].
*   `MaxMemoryFraction`: Fraction of `MaxMemoryInBytes` used. Default 0.75. Range [0.1, 1.0] [S3, unofficial].
*   `MaskType`: Enum. `BinaryMaskType=0`, `LabelMapMaskType=1`. Default `LabelMapMaskType` [S2, unofficial].
*   `MaskBlendFactor`: Blending weight for mask color transfer function. Default 1.0. Range [0.0, 1.0] [S3, unofficial].
*   `ReportProgress`: Boolean flag. Default true. Uses `glFinish()` to report progress [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Hardware Loop Limits:** Require a nested while loop structure instead of a single loop over all samples and volumes [S1, unofficial].
*   **Non-zero Extents:** GPU mapper cannot handle extents starting from non-zero values. Workaround adjusts origin and shifts extents to start from zero [S3, unofficial].
*   **Invalid Cropping:** If cropping planes define a region with zero or negative volume, render fails silently (`goodSoFar=0`) without error message [S3, unofficial].
*   **ReportProgress:** Uses `glFinish()`, which blocks GPU and can slow down rendering of small datasets. Should be disabled for small datasets [S3, unofficial].
*   **FinalColorWindow:** Cannot be null. Setting to negative value reverses applied color values [S3, unofficial].

## Subtopics

### [OpenGL GPU Multi Volume Ray Cast Mapper](2919-opengl-gpu-multi-volume-ray-cast-mapper.md)
The OpenGL GPU Multi Volume Ray Cast Mapper is an OpenGL-specific subclass of the GPU Multi-Volume Ray Casting Mapper that handles hardware extension checks, OpenGL object lifecycle management, and clipping/cropping plane setup for GPU volume rendering. It is responsible for drawing the ray-cast image to the screen, handling hardware-specific rendering, texture loading, and framebuffer management.

### [Mask Type Configuration](2937-mask-type-configuration.md)
Configures the masking strategy for the [GPU Multi-Volume Ray Casting Mapper](2461-gpu-multi-volume-ray-casting-mapper.md) by assigning an internal integer field to either a binary or label map mode. It determines how the mapper interprets the mask volume during ray casting.

### [Label Map Masking for Volume Rendering](4788-label-map-masking-for-volume-rendering.md)
Label Map Masking is a technique that confines volume rendering to specific regions using either a binary mask or a label map. It supports blending between standard and mask-specific color transfer functions. The method explicitly maps label values to distinct color transfer function components and blending weights within the GPU Multi-Volume Ray Casting pipeline.

### [GPU Volume Ray Casting (VTK Composite Blend)](6912-gpu-volume-ray-casting-vtk-composite-blend.md)
A GPU-accelerated direct volume rendering technique implemented in VTK via `vtkGPUVolumeRayCastMapper` that casts rays through a 3D scalar field and composites color and opacity along the ray path using fragment programs. It solves the performance bottleneck of CPU-based ray casting by offloading the heavy spatial calculations and alpha compositing to the GPU. Unlike its CPU counterpart (`vtkVolumeRayCastMapper`), which requires explicit assignment of a `VolumeRayCastFunction` object, this mapper uses a fixed blend mode (typically Composite) and manages the rendering pipeline internally. It sets itself apart from sibling mappers by supporting multiple input ports, adaptive sample distance adjustment, and specific masking modes (Binary and LabelMap) within a single OpenGL-based rendering pass.

### [vtkSlicerGPURayCastVolumeMapper](7450-vtkslicergpuraycastvolumemapper.md)
Renders a volume using ray casting on a 3D texture. It distinguishes itself by exposing parameters for distance-based color blending and ICPE scaling, building on [GPU Multi-Volume Ray Casting Mapper](2461-gpu-multi-volume-ray-casting-mapper.md) which manages the general GPU-accelerated pipeline.

### [Screen-space ambient occlusion for volume rendering](17976-screen-space-ambient-occlusion-for-volume-rendering.md)
Integrates Screen-Space Ambient Occlusion (SSAO) into volume rendering by extracting per-fragment depth, world position, and surface normals from the volume ray-casting fragment shader, then feeding them into a standard SSAO pass to compute ambient occlusion for semi-transparent volumes. It differs from standard SSAO by handling the extraction of geometric proxies from volumetric ray-casting data rather than opaque surface geometry, and requires bypassing the standard SSAO API's opaque-pass limitation.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples along the ray and the number of volumes. Adaptive sampling (`AutoAdjustSampleDistances`) can reduce sample count for complex scenes or when frame time limits are exceeded.
*   **Memory Complexity:** Proportional to the size of the 3D textures for each volume. Limited by `MaxMemoryInBytes` [S3, unofficial].
*   **Measured Performance:** Performance depends on GPU hardware, resolution, and scene complexity. Adaptive sampling helps maintain interactive frame rates [S3, unofficial].
*   **Scaling:** Scales with the number of volumes supported (up to `MAX_NUMBER_OF_VOLUMES`) [S1, unofficial].
*   **Strengths:** Real-time rendering of multiple volumes, GPU acceleration, adaptive sampling, masking support [S1, unofficial].
*   **Limitations:** Limited by GPU memory and shader loop limits, requires GLSL support [S1, unofficial].
*   **When to Use:** Real-time visualization of multiple 3D datasets (e.g., medical CT/MR scans) [S2, unofficial].
*   **When Not to Use:** When hardware lacks required extensions or supports only one independent component [S4, unofficial].

## Background
The GPU Multi-Volume Ray Casting Mapper was modified from VTK 5.8 GPU Volume Rendering code by Carlos Falcón and Karl Krissian to enable simultaneous rendering of two input datasets [S2, unofficial]. It is integrated into AMILab for multi-volume visualization [S2, unofficial]. It is used in the VTK visualization toolkit, medical imaging, and scientific visualization [S2, unofficial].

## Sources
[S1] bozorgi/VTKMultiVolumeRayCaster, https://github.com/bozorgi/VTKMultiVolumeRayCaster, fetched 2026-10-26 (unofficial)
[S2] karlkrissian/vtkMultiVolRen, https://github.com/karlkrissian/vtkMultiVolRen, fetched 2026-10-26 (unofficial)
[S3] midas-journal/midas-journal-856, https://github.com/midas-journal/midas-journal-856, fetched 2026-10-26 (unofficial)
[S4] jszgz/VolumeRenderer, https://github.com/jszgz/VolumeRenderer, fetched 2026-10-27 (unofficial)
