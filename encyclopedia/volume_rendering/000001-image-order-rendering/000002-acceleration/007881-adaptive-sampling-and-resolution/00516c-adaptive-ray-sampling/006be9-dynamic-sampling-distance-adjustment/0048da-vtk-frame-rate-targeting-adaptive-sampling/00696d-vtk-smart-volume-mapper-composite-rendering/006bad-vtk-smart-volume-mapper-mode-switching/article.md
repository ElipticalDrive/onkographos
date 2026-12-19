# VTK Smart Volume Mapper Mode Switching

Also called: GPU Volume Ray Casting with Adaptive Sampling, Rendering Mode Switch, vtkGPUVolumeRayCastMapper

## Overview
This method switches between high-quality and fast rendering modes by adjusting window resolution and volume mapper sample distance, triggering an immediate render in normal mode [S1, unofficial]. It configures the `vtkGPUVolumeRayCastMapper` to enforce discrete, mode-specific presets for resolution and sampling density rather than relying solely on continuous frame-rate feedback loops [S1, unofficial][S2].

## How it works

### Inputs and Outputs
*   **Inputs**: `mode` (string or boolean indicating `normal` for high-quality/static viewing or `rotation` for fast/interactive viewing) [S1, unofficial]. Optional `mask_input` (`vtkImageData` containing a binary mask or label map) [S2].
*   **Outputs**: Rendered image, optionally color and depth textures if `RenderToImage` is enabled [S2]. Updated mapper state including sample distance and window resolution [S1, unofficial].

### Data Structures
The method relies on the internal state of `vtkGPUVolumeRayCastMapper` [S2]. Key parameters are stored as:
*   `SampleDistance`: `float`. Distance between samples along the ray. Initial value is 1.0 [S2].
*   `ImageSampleDistance`: `float`. Sampling distance in the XY image dimensions. Default is 1.0 [S2].
*   `RotationMode`: `bool`. Internal flag indicating if the mapper is in rotation mode [S1, unofficial].
*   `MaskInput`: `vtkImageData*`. Pointer to the mask data [S2].
*   `MaskType`: Enum. Specifies if `MaskInput` is binary or label map [S2].
*   `AutoAdjustSampleDistances`: `bool`. Boolean flag controlling whether sample distance is automatically adjusted to meet frame rate targets [S2].
*   `FinalColorWindow`: `float`. Width of the window/level applied to final color. Initial value is 1.0 [S2].
*   `FinalColorLevel`: `float`. Center of the window/level applied to final color. Initial value is 0.5 [S2].
*   `MaxMemoryInBytes`: `vtkIdType`. Maximum size of the 3D texture in GPU memory. Defaults to size computed from graphics card [S2].
*   `MaxMemoryFraction`: `float`. Fraction of `MaxMemoryInBytes` used to hold the texture. Valid values are 0.1 to 1.0 [S2].
*   `ReportProgress`: `bool`. Boolean to report intermediate progress using GL blocking call (`glFinish()`) [S2].
*   `GlobalIlluminationReach`: `float`. Balance between local and global shadows. Default is 0.0 [S2].
*   `VolumetricScatteringBlending`: `float`. Controls blending between surfacic approximation and volumetric multi-scattering. Only considered when Shade is enabled [S2].
*   `RenderToImage`: `bool`. Boolean to enable output of volume rendering to color and depth textures. Default is 0 (off) [S2].

### Numbered Steps
1.  Initialize mapper state: Set `AutoAdjustSampleDistances` to `False` if manual mode switching is desired, or `True` if frame-rate targeting is preferred [S2]. Set `SampleDistance` to the initial value of 1.0 if not explicitly overridden by mode [S2]. Set `ImageSampleDistance` to 1.0 by default [S2].
2.  Configure masking (optional): If `mask_input` is provided, determine `MaskType` (Binary or Label Map) [S2]. For binary masks, ensure mask datatype is `UCHAR`; volume rendering is confined to regions where mask value is 255 [S2]. For label maps, ensure mask datatype is `UCHAR` (up to 256 labels) [S2]. Voxels with label value 0 use default transfer functions from `vtkVolumeProperty` [S2]. Voxels with label value > 0 use color transfer functions from `vtkVolumeProperty`'s label API [S2]. Blend the label-specific color transfer function with the default color transfer function using `MaskBlendFactor` [S2].
3.  Switch mode: If mode is rotation, set `rotation_mode = True`, set render window size to 400x400, and set volume mapper `SampleDistance` to 0.5 [S1, unofficial]. If mode is normal, set `rotation_mode = False`, set render window size to 600x600, and set volume mapper `SampleDistance` to 0.2 [S1, unofficial]. Call `render_to_image()` to trigger immediate render [S1, unofficial].
4.  Apply post-processing (optional): Apply `FinalColorWindow` and `FinalColorLevel` to the final color for brightness/contrast adjustment [S2]. If `RenderToImage` is enabled, output color and depth textures [S2].

### Formulas
*   Ray density per pixel: $R = \frac{1}{\text{ImageSampleDistance}^2}$ [S2].
*   When $\text{ImageSampleDistance} = 0.5$, $R = 4$ rays per pixel (2x2 supersampling) [S2].
*   When $\text{ImageSampleDistance} = 2.0$, $R = 0.25$ rays per pixel (1 ray per 4 pixels, 2x2 downsampling) [S2].
*   Final color application: The window width and level center are applied to the final color for brightness and contrast adjustment [S2]. The window width cannot be null but can be negative to reverse values, and $|\text{Window}|$ can be greater than 1.0 [S2].

### Parameters
*   **Window Resolution**: Normal mode uses 600x600 pixels [S1, unofficial]. Rotation mode uses 400x400 pixels [S1, unofficial].
*   **Sample Distance**: Normal mode uses 0.2 [S1, unofficial]. Rotation mode uses 0.5 [S1, unofficial]. Default initial value is 1.0 [S2].
*   **Image Sample Distance**: Default is 1.0 (1 ray per pixel) [S2]. Adjusted automatically if `AutoAdjustSampleDistances` is on [S2]. Bounded by `MinimumImageSampleDistance` and `MaximumImageSampleDistance` [S2].
*   **Mask Blend Factor**: `float` in [0.0, 1.0]. Weight for blending mask color transfer function with standard color transfer function when mask is true (label > 0). Relevant only for label map mask. 0.0 means only standard, 1.0 means only mask. Default is 1.0 [S2].
*   **Max Memory In Bytes**: `vtkIdType`. Maximum size of the 3D texture in GPU memory. Defaults to size computed from graphics card. User adjustable [S2].
*   **Max Memory Fraction**: `float` in [0.1, 1.0]. Fraction of `MaxMemoryInBytes` used to hold the texture [S2].
*   **Report Progress**: `bool`. Enables GL blocking call (`glFinish()`) for progress reporting. Initial value is true. Useful for huge datasets/complex shading/streaming, but slows down small datasets. Set to false for small datasets [S2].
*   **Global Illumination Reach**: `float` in [0.0, 1.0]. Balance between local and global shadows. 0.0 means faster with local shadows only. 1.0 means slower with all shadows. Default is 0.0 [S2].
*   **Volumetric Scattering Blending**: `float` in [0.0, 2.0]. Controls blending between surfacic approximation and volumetric multi-scattering. Only considered when Shade is enabled. 0.0 means no scattered rays/volumetric shadows. 1.0 means smart blend between models. 2.0 means only volumetric scattering model. Values in [0, 1] bias choice, values in [1, 2] force more volumetric model [S2].
*   **Render To Image**: `bool`. Enables output to color and depth textures. Default is 0 (off). May not be supported by all underlying API mappers [S2].

### Edge Cases and Pitfalls
*   **RenderToImage Limitations**: When `RenderToImage` is enabled, the mapper ignores other volumes/props in the scene, does not respect general scene attributes (e.g., background color), and always produces a color image with a transparent white background outside the volume bounds [S2].
*   **Mask Datatype**: Masks must be `UCHAR`. Binary masks must use 255 for inside and 0 for outside. Label maps support up to 256 labels [S2].
*   **Sample Distance Adjustment**: If `AutoAdjustSampleDistances` is on, `ImageSampleDistance` is adjusted automatically. `MinimumImageSampleDistance` and `MaximumImageSampleDistance` bound this adjustment [S2].
*   **Progress Reporting**: `ReportProgress` uses `glFinish()`, which can slow down rendering of small datasets. It should be set to `False` for small datasets [S2].
*   **Volumetric Scattering**: `VolumetricScatteringBlending` only affects rendering when `Shade` is enabled. Values in [0, 1] bias the choice between models, while values in [1, 2] force more volumetric model usage [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def switch_vtk_render_mode(mode, mapper_state, window_state):
    """Switches VTK volume rendering mode between 'normal' and 'rotation'."""
    # Step 1: Initialize mapper state
    mapper_state['AutoAdjustSampleDistances'] = False  # Manual mode switching [S2]
    mapper_state['SampleDistance'] = 1.0               # Initial default [S2]
    mapper_state['ImageSampleDistance'] = 1.0          # Default 1 ray/pixel [S2]

    # Step 2: Configure masking (optional)
    if mapper_state.get('MaskInput') is not None:
        # Assume mask type is set externally via SetMaskType based on content [S2]
        # Binary mask: UCHAR, 255 inside, 0 outside [S2]
        # Label map: UCHAR, up to 256 labels [S2]
        # For label maps, blend factor controls transfer function mixing [S2]
        mapper_state['MaskBlendFactor'] = 1.0

    # Step 3: Switch mode parameters
    if mode == 'rotation':
        mapper_state['rotation_mode'] = True             # Internal flag [S1, unofficial]
        window_state['size'] = (400, 400)                # Fast mode resolution [S1, unofficial]
        mapper_state['SampleDistance'] = 0.5             # Coarser sampling [S1, unofficial]
    elif mode == 'normal':
        mapper_state['rotation_mode'] = False            # Internal flag [S1, unofficial]
        window_state['size'] = (600, 600)                # High-quality resolution [S1, unofficial]
        mapper_state['SampleDistance'] = 0.2             # Finer sampling [S1, unofficial]
        mapper_state['RenderToImage'] = True             # Enable texture output [S1, unofficial]
        render_to_image()                                # Trigger immediate render [S1, unofficial]
    else:
        raise ValueError("Mode must be 'normal' or 'rotation'")

    # Step 4: Apply post-processing (optional)
    mapper_state['FinalColorWindow'] = 1.0             # Brightness/contrast window [S2]
    mapper_state['FinalColorLevel'] = 0.5              # Brightness/contrast level [S2]

def render_to_image():
    """Triggers immediate render and outputs to color/depth textures."""
    pass
```

## Operating characteristics

### Time and Memory Complexity
*   **Time Complexity**: Proportional to the number of samples per ray (`SampleDistance`) and the number of rays (`ImageSampleDistance` squared times window resolution) [S2].
*   **Memory Complexity**: Dominated by the 3D texture in GPU memory, bounded by `MaxMemoryInBytes` and `MaxMemoryFraction` [S2].

### Measured Performance
*   Not given in the sources. Specific frame rates or timing data are not provided in the referenced documentation [S2].

### Scaling
*   Scaling is achieved by adjusting `SampleDistance` and `ImageSampleDistance` [S2]. `AutoAdjustSampleDistances` can automatically scale these parameters to meet frame rate targets [S2].

### Strengths and Limitations
*   **Strengths**: Simple mode switching for interactive versus high-quality rendering [S1, unofficial]. Masking support for region-specific visualization [S2]. GPU-accelerated via `vtkGPUVolumeRayCastMapper` [S2].
*   **Limitations**: `RenderToImage` mode ignores other scene elements and enforces a transparent white background outside volume bounds [S2]. Masking requires specific `UCHAR` data types [S2]. `ReportProgress` can impact performance on small datasets due to `glFinish()` blocking [S2].

### When to Use
*   Use Normal mode for final visualization or static analysis where image quality is paramount [S1, unofficial].
*   Use Rotation mode for interactive exploration, such as rotating the volume, where frame rate is critical [S1, unofficial].
*   Use Masking when specific regions of the volume need to be highlighted or isolated [S2].

## Background

### Origin
The `vtkGPUVolumeRayCastMapper` is part of the Visualization Toolkit (VTK) library [S2]. The specific mode switching behavior described is from an unofficial remote rendering implementation using VTK [S1, unofficial]. The core mapper functionality is documented in the official VTK class reference [S2].

### History and Development
VTK is an open-source, freely available software system for 3D computer graphics, image processing, and visualization [S2]. The `vtkGPUVolumeRayCastMapper` leverages GPU hardware for volume rendering, providing real-time performance capabilities [S2]. The adaptive sampling features allow for dynamic adjustment of rendering quality based on system load or user interaction [S2].

### Where It Is Used
Not given in the sources.

## Sources

[S1] nikhilhv317/Remote_Rendering, https://github.com/nikhilhv317/Remote_Rendering, fetched 2026-10-26 (unofficial)
[S2] vtkGPUVolumeRayCastMapper Class Reference - VTK, https://vtk.org/doc/nightly/html/classvtkGPUVolumeRayCastMapper.html, fetched 2026-10-26
