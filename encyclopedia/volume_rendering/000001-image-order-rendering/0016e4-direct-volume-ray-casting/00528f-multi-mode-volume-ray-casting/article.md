# Multi-Mode Volume Ray Casting

Also called: Composite Volume Ray Casting, Volume Ray Casting Composite, Composite Volume Rendering (VTK)

## Overview
Multi-Mode Volume Ray Casting is a direct volume rendering technique that generates images by casting rays through volumetric data and compositing samples along the ray path using front-to-back alpha blending [S1][S2, unofficial]. It is characterized as a slow but accurate method [S1]. What sets it apart from its siblings, such as [Maximum Intensity Projection (MIP)](10702-maximum-intensity-projection-mip.md) or [Standard Ray Casting](12643-standard-ray-casting.md), is its support for multiple rendering modes (Full compositing, MIP, and XRay) within a single ray-casting framework, allowing the user to switch between opacity-based visualization, maximum intensity extraction, and average intensity projection without changing the core rendering pipeline [S3, unofficial].

## How it works
The method extends the standard direct volume ray casting pipeline [19-direct-volume-ray-casting.md] by introducing a mode-switching logic within the ray casting function [S3, unofficial]. It operates on scalar volume data, typically restricted to `VTK_UNSIGNED_CHAR` or `VTK_UNSIGNED_SHORT` data types [S3, unofficial].

### Inputs and Outputs
*   **Input**: A 3D scalar volume grid. The data pointer and type are provided in `staticInfo->ScalarDataPointer` and `staticInfo->ScalarDataType` [S3, unofficial].
*   **Input**: Ray parameters including start position, increment, and number of steps, provided in `dynamicInfo` [S3, unofficial].
*   **Input**: Transfer functions mapping scalar values to color (RGB) and opacity, provided via `staticInfo->Volume` [S3, unofficial].
*   **Input**: Shading tables (diffuse and specular for R, G, B channels) and encoded normals, provided in `staticInfo` [S3, unofficial].
*   **Output**: Final pixel color (R, G, B) and accumulated opacity stored in `dynamicInfo->Color[0..3]` [S3, unofficial].
*   **Output**: Number of steps taken stored in `dynamicInfo->NumberOfStepsTaken` [S3, unofficial].

### Data Structures
The implementation relies on two primary information structures passed to the ray casting function:

**vtkVolumeRayCastDynamicInfo** (per-ray state):
*   `NumberOfStepsToTake` (int): Total steps allocated for the ray [S3, unofficial].
*   `TransformedStart` (float[3]): Ray origin in voxel space [S3, unofficial].
*   `TransformedIncrement` (float[3]): Step vector in voxel space [S3, unofficial].
*   `Color` (float[4]): Output color (R, G, B, A) [S3, unofficial].
*   `NumberOfStepsTaken` (int): Count of steps executed [S3, unofficial].

**vtkVolumeRayCastStaticInfo** (global state):
*   `ScalarDataPointer` (void*): Pointer to the volume data array [S3, unofficial].
*   `ScalarDataType` (enum): Data type of the volume (e.g., `VTK_UNSIGNED_CHAR`) [S3, unofficial].
*   `RedDiffuseShadingTable`, `GreenDiffuseShadingTable`, `BlueDiffuseShadingTable` (float*): Precomputed diffuse shading tables [S3, unofficial].
*   `RedSpecularShadingTable`, `GreenSpecularShadingTable`, `BlueSpecularShadingTable` (float*): Precomputed specular shading tables [S3, unofficial].
*   `EncodedNormals` (unsigned short*): Precomputed gradient normals [S3, unofficial].
*   `DataIncrement` (int[3]): Strides for x, y, z dimensions in the data array [S3, unofficial].
*   `Volume` (vtkVolume*): Pointer to the volume object containing transfer functions [S3, unofficial].

### Algorithm Steps
The core logic is implemented in a templated function `vtkCastRay_OwnWork` which is invoked based on the data type [S3, unofficial].

1.  **Initialization**:
    *   Retrieve `num_steps`, `ray_start`, and `ray_increment` from `dynamicInfo` [S3, unofficial].
    *   Retrieve transfer functions (`ScalarToColorTF`, `ScalarToOpacityTF`) and shading tables from `staticInfo` [S3, unofficial].
    *   Initialize ray position in voxel space: `ray_position[0..2] = ray_start[0..2]` [S3, unofficial].
    *   Initialize accumulators: `accum_red = 0.0`, `accum_green = 0.0`, `accum_blue = 0.0`, `accum_opacity = 0.0` [S3, unofficial].
    *   Initialize MIP-specific variables: `maxValue = 0.0` [S3, unofficial].
    *   Initialize XRay-specific variable: `globalMaximumScalarValue` (static, tracks max value in dataset) [S3, unofficial].

2.  **Ray Marching Loop**:
    Iterate `step` from `0` to `num_steps - 1`.
    *   **Early Termination**: If `accum_opacity >= 1.0`, break the loop [S3, unofficial].
    *   **Voxel Coordinate Calculation**:
        *   Round `ray_position` to nearest integer to get voxel coordinates `voxel[0..2]` [S3, unofficial].
        *   Calculate linear offset: `offset = voxel[2]*zinc + voxel[1]*yinc + voxel[0]` [S3, unofficial].
    *   **Data Retrieval**:
        *   Get `scalar_value = *(data_ptr + offset)` [S3, unofficial].
        *   Update `globalMaximumScalarValue` if `scalar_value` is larger [S3, unofficial].
    *   **Transfer Function Lookup**:
        *   Retrieve opacity `opacity` from `ScalarToOpacityTF(scalar_value)` [S3, unofficial].
        *   Retrieve base color `(r, g, b)` from `ScalarToColorTF(scalar_value)` [S3, unofficial].
    *   **Mode-Specific Accumulation**:
        *   **Mode Full (Composite)**:
            *   Apply shading to get shaded color components (details depend on shading tables, but effectively `red_shaded = opacity * r`, etc., as per source logic [S3, unofficial]).
            *   Update color: `accum_red = red_shaded * (1.0 - accum_opacity) + accum_red` [S3, unofficial].
            *   Update opacity: `accum_opacity = opacity * (1.0 - accum_opacity) + accum_opacity` [S3, unofficial].
        *   **Mode MIP**:
            *   If `scalar_value > maxValue`:
                *   `maxValue = scalar_value` [S3, unofficial].
                *   `accum_red = opacity * r` [S3, unofficial].
                *   `accum_green = opacity * g` [S3, unofficial].
                *   `accum_blue = opacity * b` [S3, unofficial].
                *   `accum_opacity = 1.0 - opacity` [S3, unofficial].
        *   **Mode XRay**:
            *   Accumulate scalar values into all channels:
                *   `accum_red += scalar_value` [S3, unofficial].
                *   `accum_green += scalar_value` [S3, unofficial].
                *   `accum_blue += scalar_value` [S3, unofficial].
    *   **Ray Advancement**:
        *   `ray_position[0..2] += ray_increment[0..2]` [S3, unofficial].

3.  **Finalization**:
    *   Cap all accumulated color intensities at `1.0` [S3, unofficial].
    *   For XRay mode, normalize output using `globalMaximumScalarValue` (standard practice is division by max) [S3, unofficial].
    *   Write `accum_red`, `accum_green`, `accum_blue`, `accum_opacity` to `dynamicInfo->Color[0..3]` [S3, unofficial].
    *   Write `step + 1` to `dynamicInfo->NumberOfStepsTaken` [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cast_ray(dynamic_info, static_info, render_mode):
    # 1. Initialization
    num_steps = dynamic_info.NumberOfStepsToTake
    ray_pos = list(dynamic_info.TransformedStart)
    ray_inc = dynamic_info.TransformedIncrement
    data_ptr = static_info.ScalarDataPointer
    data_inc = static_info.DataIncrement  # [xinc, yinc, zinc]
    
    # Transfer functions
    color_tf = static_info.Volume.ScalarToColorTF
    opacity_tf = static_info.Volume.ScalarToOpacityTF
    
    # Accumulators
    acc_r = 0.0
    acc_g = 0.0
    acc_b = 0.0
    acc_a = 0.0
    
    # MIP specific
    max_val = 0.0
    
    # XRay specific (global max tracked externally or here)
    # global_max_val = static_info.globalMaximumScalarValue 
    
    steps_taken = 0
    
    for step in range(num_steps):
        steps_taken = step + 1
        
        # Early termination
        if acc_a >= 1.0:
            break
            
        # Voxel coordinates
        voxel_x = round(ray_pos[0])
        voxel_y = round(ray_pos[1])
        voxel_z = round(ray_pos[2])
        
        # Linear offset
        offset = voxel_z * data_inc[2] + voxel_y * data_inc[1] + voxel_x * data_inc[0]
        
        # Get scalar value
        scalar_val = data_ptr[offset]
        
        # Lookup properties
        opacity = opacity_tf(scalar_val)
        r, g, b = color_tf(scalar_val)
        
        if render_mode == "Full":
            # Shading is applied to r,g,b before accumulation in source logic
            # Simplified: assume r,g,b are already shaded or scaled by opacity
            shaded_r = opacity * r
            shaded_g = opacity * g
            shaded_b = opacity * b
            
            # Front-to-back compositing
            acc_r = shaded_r * (1.0 - acc_a) + acc_r
            acc_g = shaded_g * (1.0 - acc_a) + acc_g
            acc_b = shaded_b * (1.0 - acc_a) + acc_b
            acc_a = opacity * (1.0 - acc_a) + acc_a
            
        elif render_mode == "MIP":
            if scalar_val > max_val:
                max_val = scalar_val
                acc_r = opacity * r
                acc_g = opacity * g
                acc_b = opacity * b
                acc_a = 1.0 - opacity  # Source sets acc_a to 1-opacity
                
        elif render_mode == "XRay":
            acc_r += scalar_val
            acc_g += scalar_val
            acc_b += scalar_val
            
        # Advance ray
        ray_pos[0] += ray_inc[0]
        ray_pos[1] += ray_inc[1]
        ray_pos[2] += ray_inc[2]
        
    # Finalization
    acc_r = min(acc_r, 1.0)
    acc_g = min(acc_g, 1.0)
    acc_b = min(acc_b, 1.0)
    
    dynamic_info.Color[0] = acc_r
    dynamic_info.Color[1] = acc_g
    dynamic_info.Color[2] = acc_b
    dynamic_info.Color[3] = acc_a
    dynamic_info.NumberOfStepsTaken = steps_taken
```

### Parameters
*   **SampleDistance**: Distance between samples along the ray [S1].
*   **ImageSampleDistance**: Sampling distance in XY dimensions. Can be auto-adjusted via `AutoAdjustSampleDistances` to control render time [S1].
*   **ShadeOn/Off**: Enables/disables Phong shading (diffuse/specular) [S2, unofficial][S4, unofficial].
*   **currentRenderMode**: Integer constant: `0` (MIP), `1` (XRay), `2` (Full) [S3, unofficial]. Default is `2` (Full) [S3, unofficial].
*   **Cropping**: Orthogonal cropping enabled via `SetCropping(int)`. Defined by `CroppingRegionPlanes` (xmin, xmax, ymin, ymax, zmin, zmax) in volume coordinates [S1].
*   **IntermixIntersectingGeometry**: If on, uses z-buffer to limit ray traversal [S1].
*   **ZeroOpacityThreshold**: Scalars below this value have zero opacity [S1].
*   **Lighting Coefficients**: Ambient (default 0.2), Diffuse (default 0.9), Specular (default 0.2), SpecularPower (default 10) [S2, unofficial].

### Edge Cases and Pitfalls
*   **Data Type Support**: Only `VTK_UNSIGNED_CHAR` and `VTK_UNSIGNED_SHORT` are supported. Other types trigger a warning and do not render [S3, unofficial].
*   **Early Termination**: The loop breaks if `accum_opacity >= 1.0` [S3, unofficial].
*   **MIP Accumulation Logic**: In MIP mode, the source code sets `accum_opacity = 1.0 - opacity` when a new max is found. This differs from standard compositing and effectively replaces the current accumulated color with the new max's color, weighted by opacity [S3, unofficial].
*   **XRay Normalization**: The source notes mention `globalMaximumScalarValue` is used to normalize XRay output, but the exact normalization formula (e.g., division by max) is not explicitly detailed in the provided snippet, only that it is initialized and updated [S3, unofficial].

## Subtopics

### Volume Ray Casting with Interactive Cropping
This variant integrates the `vtkVolumeRayCastMapper` with `vtkBoxWidget` to allow users to interactively define a cropping region during rendering [S2, unofficial]. The cropping region is defined by six planes (xmin, xmax, ymin, ymax, zmin, zmax) parsed from UI inputs or manipulated via the widget [S2, unofficial]. The widget is associated with the volume object, and a callback class (`vtkCommand`) handles interaction events to update the transformation [S2, unofficial]. The cropping flags are set to `0x0002000`, and the widget placement factor is `1.25` [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N \cdot P)$, where $N$ is the number of pixels and $P$ is the number of samples per ray [G].
*   **Memory Complexity**: $O(V)$ for the volume data, plus $O(1)$ per ray for accumulators [G].
*   **Performance**: The method is characterized as slow but accurate [S1].
*   **Strengths**: Support for complex transfer functions and shading, and flexibility in rendering modes (Full, MIP, XRay) [S1][S3, unofficial].
*   **Limitations**: Slow frame rates, limited to specific data types (unsigned char/short) [S3, unofficial].
*   **When to Use**: Offline rendering, high-quality visualization where accuracy is paramount, or when specific custom ray casting logic (like the multi-mode switch) is required [S1].
*   **When Not to Use**: Real-time interactive applications requiring high frame rates, or when working with large datasets on limited hardware [G].

## Background
Multi-Mode Volume Ray Casting is implemented within the Visualization Toolkit (VTK) as `vtkVolumeRayCastMapper` and `vtkVolumeRayCastCompositeFunction` [S1][S3, unofficial]. It was developed as part of VTK's volume rendering infrastructure to provide a flexible, software-based ray casting engine that supports various blending modes and shading techniques [S1]. The specific multi-mode implementation (Full, MIP, XRay) was extended in custom examples to demonstrate the flexibility of the VTK ray casting pipeline [S3, unofficial]. It builds upon the foundational work of Levoy and others in direct volume rendering [S1].

## Sources
[S1] vtkVolumeRayCastMapper, http://www.vtk.org/doc/nightly/html/classvtkVolumeRayCastMapper.html, fetched 2026-10-26
[S2] researchxr/3DMR, https://github.com/researchxr/3DMR, fetched 2026-10-27 (unofficial)
[S3] TotteKarlsson/vtkExamples, https://github.com/TotteKarlsson/vtkExamples, fetched 2026-10-27 (unofficial)
[S4] gowmo/VTK_Rendering, https://github.com/gowmo/VTK_Rendering, fetched 2026-10-27 (unofficial)
