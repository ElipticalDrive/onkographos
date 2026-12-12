# ComposedVolumeStyle

Also called: CompositeVolumeStyle

## Overview
ComposedVolumeStyle is a rendering style node that allows compositing multiple volume rendering styles together into a single rendering pass by listing them in its `styles` field [S1, unofficial]. It solves the problem of combining distinct visual effects—such as lighting, edge enhancement, and opacity mapping—into one coherent image without requiring multiple separate rendering passes [S2, unofficial]. It sets itself apart from sibling methods like [Composition via Convolution (Power Form)](1591-composition-via-convolution-power-form.md) by operating at the scene graph style node level, aggregating stylistic contributions rather than mathematically convolving transmittance or color values directly in the ray-casting loop [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
The method takes a list of `X3DVolumeRenderStyleNode` instances as input via the `styles` field [S1, unofficial]. It outputs a single composite rendering pass where the visual effects of the constituent styles are applied to the volume data [S1, S2, unofficial].

**Data Structures:**
The node is defined by the following fields:
*   `enabled`: `SFBool`, default `TRUE`. Enables or disables the style [S1, unofficial].
*   `ordered`: `SFBool`, default `FALSE`. Determines if styles must be applied strictly in the order declared [S1, unofficial].
*   `styles`: `MFNode` (list of `X3DVolumeRenderStyleNode`). Contains the contributing style node references [S1, unofficial]. Note that the specification defines the field as `styles` [S1, unofficial], while documentation and code examples in the instantreality engine refer to it as `renderStyle` [S2, unofficial].

**Steps:**
1. Initialize the rendering context for the volume object [G].
2. If `ordered` is `TRUE`, iterate through the `styles` list from index 0 to $N-1$, applying each style strictly in sequence [S1, unofficial].
3. If `ordered` is `FALSE`, the implementation may apply the styles in any order or in parallel, provided the underlying implementation supports it [S1, unofficial].
4. Composite the visual results of the applied styles into a single image [S1, S2, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
*   `ordered`: `FALSE` (default). Allows flexible ordering. `TRUE` enforces strict sequential application [S1, unofficial].
*   `enabled`: `TRUE` (default). Controls visibility of the style [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Order Dependency:** If `ordered` is `FALSE`, the visual result may vary depending on the renderer's internal optimization or parallelization strategy [S1, unofficial].
*   **Empty Styles:** Not given in the sources [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_composed_volume_style(styles, ordered):
    """
    Applies a list of volume rendering styles according to the ordered flag.
    
    styles: list of X3DVolumeRenderStyleNode objects.
    ordered: boolean. If True, styles are applied sequentially.
             If False, order is flexible or parallel.
    """
    if not styles:
        return None

    if ordered:
        # Apply styles strictly in declared order (index 0 first)
        for i in range(len(styles)):
            style = styles[i]
            # Sources do not specify the internal rendering pipeline for each style node [S1, S2, unofficial]
    else:
        # Implementation may apply in any order or in parallel
        for style in styles:
            # Sources do not specify the internal rendering pipeline for each style node [S1, S2, unofficial]
```

## Subtopics

### ShadedVolumeStyle
Provides lighting calculations for the volume [S2, unofficial]. Sets it apart by handling illumination models rather than scalar-to-color mapping [S2, unofficial]. Choose it when surface appearance and shading are required [S2, unofficial]. [ShadedVolumeStyle](shaded-volumestyle.md)

### OpacityMapVolumeStyle
Applies transfer functions to map scalar values to color and opacity [S2, unofficial]. Sets it apart by defining the material appearance and transparency rather than geometric effects [S2, unofficial]. Choose it when scalar data visualization is the primary goal [S2, unofficial]. [OpacityMapVolumeStyle](opacitymap-volumestyle.md)

### EdgeEnhancementVolumeStyle
Adds edge enhancement effects based on gradient thresholds [S1, unofficial]. Sets it apart by highlighting boundaries and contours rather than volumetric shading [S1, unofficial]. Choose it when structural boundaries need emphasis [S1, unofficial]. [EdgeEnhancementVolumeStyle](edgeenhancement-volumestyle.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, S2, unofficial].
*   **Strengths:** Simplifies scene graph construction by allowing multiple visual effects in a single node. Supports flexible ordering for performance optimization [S1, S2, unofficial].
*   **Limitations:** The exact blending behavior of multiple styles is not strictly defined by the node specification, relying on implementation details [S1, S2, unofficial].
*   **When to use:** Not given in the sources [S1, S2, unofficial].
*   **When not to use:** Not given in the sources [S1, S2, unofficial].

## Background
ComposedVolumeStyle (also known as CompositeVolumeStyle) is part of the X3D standard specification for volume rendering [S1, unofficial]. It was developed as part of the "Development of an Amendment to X3D to Create a Standard Specification of Medical Image Volume Rendering, Segmentation, and Registration" project [S1, unofficial]. The node is implemented in the instantreality engine, where it is used to combine styles like `ShadedVolumeStyle` and `OpacityMapVolumeStyle` [S2, unofficial].

## Sources
[S1] DTIC ADA469447: Development of an Amendment to X3D to Create a Standard Specification of Medical Image Volume Rendering, Segmentation, and Registration, https://archive.org/details/DTIC_ADA469447, fetched 2026-10-26 (unofficial)
[S2] instantreality 1.0 - tutorial - Volume Rendering, https://doc.instantreality.org/tutorial/volume-rendering/, fetched 2026-10-28 (unofficial)
