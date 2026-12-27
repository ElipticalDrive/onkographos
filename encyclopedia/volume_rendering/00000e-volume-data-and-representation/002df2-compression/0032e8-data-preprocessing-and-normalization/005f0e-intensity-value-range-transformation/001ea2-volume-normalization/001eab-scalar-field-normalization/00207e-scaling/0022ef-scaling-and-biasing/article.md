# Scaling and Biasing

Also called: BuildScaleBiasProgram, Leveling, Window/Level (Windowing) Adjustment, Windowing and Leveling

## Overview
Scaling and Biasing applies a linear transformation to volume scalar values to adjust contrast and brightness for window/level display [S4, unofficial]. It maps a user-defined intensity range to the output display range [G]. Unlike [Power Transformation](2346-power-transformation.md), which applies non-linear curves, Scaling and Biasing uses a single linear scale and bias operation [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar value $x$ from a volume texture sample [G].
*   **Parameters:**
    *   $W$ (`windowWidth`, uniform float): The range of intensities mapped to the display [S2, unofficial]. Default: 1048 [S2, unofficial].
    *   $L$ (`windowLevel`, uniform float): The center of the intensity window [S2, unofficial]. Default: 0 [S2, unofficial].
*   **Output:** A transformed value $y$ in $[0, 1]$ suitable for opacity and color mapping [G].

**Data Structures:**
*   **Shader Uniforms:** `windowLevel` and `windowWidth` store the transformation parameters [S2, unofficial].
*   **UI State:** Slider events parse float values and call `volume.setWindowWidth(value)` and `volume.setWindowLevel(value)`, then invalidate the viewport [S2, unofficial].
*   **Engine State:** In discrete terrain engines, the sample value is stored in `cptr->volume` and adjusted via bitwise operations [S3, unofficial].

**Algorithm:**
The standard window/level formula maps the interval $[L - W/2, L + W/2]$ to $[0, 1]$ [G].
1.  Retrieve the sample value $x$ and parameters $W, L$ [G].
2.  Compute the scaled value:
    $$ y = \frac{x - L}{W} + 0.5 $$
3.  Clamp $y$ to the valid output range $[0, 1]$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_scaling_and_biasing(x: float, window_width: float, window_level: float) -> float:
    """
    Applies window/level scaling and biasing to a scalar value.
    
    Args:
        x: Input scalar value from volume texture.
        window_width: The range of intensities to map (W).
        window_level: The center of the intensity window (L).
        
    Returns:
        Normalized value in [0.0, 1.0].
    """
    if window_width <= 0:
        return 0.0
    normalized = (x - window_level) / window_width + 0.5
    if normalized < 0.0:
        return 0.0
    elif normalized > 1.0:
        return 1.0
    return normalized
```

**Edge Cases and Pitfalls:**
*   **Zero Width:** If $W=0$, the division is undefined and implementations must guard against it [G].
*   **Precision:** In fixed-point or discrete engines, intermediate calculations may overflow or require bitmask masking (e.g., `effect & 0xF`) and strict clamping to legal ranges like $0..64$ [S3, unofficial].
*   **Boundary Conditions:** Values outside the window are clamped to the output bounds [G].

## Subtopics

### Volume Slide Down
Adjusts the current sample's volume by incrementing or decrementing it by a fixed amount at the beginning of a division operation [S3, unofficial].
*   **Mechanism:** Increments volume via `cptr->volume += (effect & 0xF)`, clamped to a maximum of 64 [S3, unofficial]. Decrements volume via `cptr->volume -= (effect & 0xF)`; if volume exceeds 200, it resets to 0 [S3, unofficial].
*   **Pitfalls:** Cannot slide beyond volume 64 (increment) or 0 (decrement) [S3, unofficial].

### Texture Format Remapping
Converts uint16 data stored in `r16float` textures back to normalized float values for rendering [S5, unofficial].
*   **Mechanism:** If `gpu.textureFormat` is `'r16float'` and `!metadata.isFloat`, the renderer sets `texelScale = 65535` and `texelBias = -UINT16_FLOAT16_OFFSET`, then maps texels to `value / 65535` [S5, unofficial].
*   **Parameters:** `UINT16_FLOAT16_OFFSET` is a constant offset; exact value not given in the sources [S5, unofficial].

### Level Correction and Gamma Correction Filter
Corrects data values according to a gamma curve [S6]. Works on the data itself, not the rendered image [S6].
*   **Mechanism:** Uses IN, OUT, and Gamma parameters; the last value on the right of the gamma curve is the offset value [S6]. The correction curve is shown in the preview preference [S6].
*   **Comparison:** Unlike filters that only affect preview, this filter works in both preview and PovRay rendering [S6].

### Range Remapping
Adjusts OpenVDB channel values (density/emission) by remapping an old min/max range to a new min/max range before use [S7].
*   **Mechanism:** Identifies old min and old max (e.g., 0 and 100 for temperature), sets new min and new max (e.g., 0 and 1 for emission color ramp), and remaps values to squash the original range into the target range [S7].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Performance:** Not given in the sources [G].
*   **Strengths:** Optimizes the display of specific intensity ranges by adjusting contrast and brightness [S4, unofficial].
*   **Limitations:** Not given in the sources [G].
*   **When to use:** When inspecting specific tissue or structure intensity ranges in volumetric images [S4, unofficial].
*   **When not to use:** When non-linear intensity mapping is required [G].

## Background
The technique originates as a standard intensity transformation method in volume rendering visualization pipelines [G]. It is implemented in UI systems where sliders adjust `windowWidth` and `windowLevel`, triggering viewport updates [S2, unofficial]. Applications include surgical planning and 3D visualization of organs [S4, unofficial].

## Sources
[S1] bozorgi/VTKMultiVolumeRayCaster, https://github.com/bozorgi/VTKMultiVolumeRayCaster, fetched 2026-10-26 (unofficial)
[S2] termijn/webgl-volumerendering, https://github.com/termijn/webgl-volumerendering, fetched 2026-10-27 (unofficial)
[S3] AndreasVlcek/Voxel-Space-Engine-Comanche-Terrain-Rendering, https://github.com/AndreasVlcek/Voxel-Space-Engine-Comanche-Terrain-Rendering, fetched 2026-10-27 (unofficial)
[S4] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S5] Show HN: Kiln – WebGPU-native out-of-core volume rendering for multi-GB datasets, https://github.com/MPanknin/kiln-render, fetched 2026-10-26 (unofficial)
[S6] DF3 Viewer Oosawa, https://qcganime.web.fc2.com/OOSAWA/MANUAL/FilterE.html, fetched 2026-10-29
[S7] Volume Rendering - Maxon, https://help.maxon.net/c4d/s26/en-us/Content/_REDSHIFT_/html/Volume%2BRendering.html, fetched 2026-10-26
