# Window/Level Transfer Function Mapping

Also called: Piecewise color/alpha mapping, W/L CT/MRI windowing, Window and Level Mapping

## Overview
Window/Level Transfer Function Mapping is a method for configuring volume rendering properties by mapping a selected range of scalar voxel intensities (the "window") to a range of displayed grayscale or color values (the "level") to improve contrast for specific tissue densities [S1, unofficial]. It sets apart from general transfer function editors by using a fixed 3-point piecewise linear model controlled by two geometric parameters (window width and center level) rather than arbitrary control points [S2, unofficial]. It builds on [Volume Rendering Property Configuration](13233-volume-rendering-property-configuration.md) [G].

## How it works
**Inputs:**
- Scalar voxel intensity values [S2, unofficial].
- Window width ($W$) and Window level ($L$) parameters [S2, unofficial].
- Opacity scalar ($\alpha_{max}$), typically 1.0 [G].
- Color palette (default grayscale) [S2, unofficial].
- Invert flag (boolean) [S2, unofficial].

**Outputs:**
- RGBA transfer function definition (color and opacity values for any input intensity) [S2, unofficial].
- Scalar opacity unit distance (set to minimum voxel spacing) [S2, unofficial].

**Data Structures:**
The method constructs two piecewise linear functions:
1.  **Color Transfer Function:** Defined by 3 points $(x, r, g, b)$ [S2, unofficial].
2.  **Opacity Transfer Function:** Defined by 3 points $(x, \alpha)$ [S2, unofficial].

**Steps:**
1.  Compute the lower bound ($low$) and upper bound ($high$) of the window:
    $$ low = L - \frac{W}{2} $$
    $$ high = L + \frac{W}{2} $$
2.  Define the three control points for the transfer functions at intensities $low$, $L$, and $high$ [S2, unofficial].
3.  Assign color values based on the palette [S2, unofficial]. For grayscale, the color intensity is linearly interpolated between black (at $low$) and white (at $high$) [S2, unofficial]. If the invert flag is true, the palette is reversed (white at $low$, black at $high$) [S2, unofficial].
4.  Assign opacity values:
    - At $low$: $\alpha = 0$ [S2, unofficial]
    - At $L$: $\alpha = \alpha_{max} \times 0.15$ [S2, unofficial]
    - At $high$: $\alpha = \alpha_{max}$ [S2, unofficial]
5.  Set the scalar opacity unit distance to the minimum spacing value among the three axes to preserve physical scale [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_tf(intensity, low, high, level, opacity_max, invert, palette):
    # Clamp intensity to window bounds; outside returns black/transparent [G]
    if intensity < low or intensity > high:
        return (0.0, 0.0, 0.0, 0.0)
    # Normalize intensity to [0, 1] across the window [G]
    t = (intensity - low) / (high - low) if high > low else 0.0
    # Color interpolation across the window [S2, unofficial]
    if palette is None:
        color_val = 1.0 - t if invert else t
        return (color_val, color_val, color_val, 0.0)
    c_low, c_high = palette[0], palette[1]
    r = c_low[0] + t * (c_high[0] - c_low[0])
    g = c_low[1] + t * (c_high[1] - c_low[1])
    b = c_low[2] + t * (c_high[2] - c_low[2])
    # Piecewise linear opacity: 0 at low, 0.15*max at level, max at high [S2, unofficial]
    if intensity <= level:
        t_local = (intensity - low) / (level - low) if level > low else 0.0
        alpha = t_local * (opacity_max * 0.15)
    else:
        t_local = (intensity - level) / (high - level) if high > level else 0.0
        alpha = (opacity_max * 0.15) + t_local * (opacity_max * 0.85)
    return (r, g, b, alpha)

def setup_window_level_tf(window_width, level, opacity_max, invert, palette):
    # Compute bounds [S2, unofficial]
    low = level - window_width / 2.0
    high = level + window_width / 2.0
    # Return callable closure matching compute_tf signature [G]
    return lambda intensity: compute_tf(intensity, low, high, level, opacity_max, invert, palette)
```

**Parameters:**
- $W$ (Window Width): Controls the range of intensities mapped to the full display range. Typical values depend on tissue type (e.g., 300-400 for soft tissue, 1500-2000 for bone in CT) [G].
- $L$ (Window Level): The center of the intensity range [S2, unofficial].
- $\alpha_{max}$: Maximum opacity, typically 1.0 [G].

**Edge Cases:**
- If $W=0$, the window is undefined; clamp to a minimum positive value or return zero opacity [G].
- If $L$ is outside the data range, the window may map to empty space; ensure bounds calculation handles this gracefully [G].
- Precision issues may arise if $high \approx low$; use epsilon checks in division [G].

## Subtopics

### [VIPER Volume Rendering Configuration](15683-viper-volume-rendering-configuration.md)
A more complex configuration method allowing arbitrary control points and multiple transfer functions [G]. Choose when fine-grained control over specific intensity ranges is needed beyond simple window/level [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per voxel for transfer function evaluation [G].
- **Memory Complexity:** $O(1)$ for storing the 3-point transfer function definition [G].
- **Strengths:** Simple, intuitive for radiologists; computationally cheap; effective for highlighting specific tissue types in CT/MRI [G].
- **When to use:** Standard clinical viewing of CT/MRI where quick contrast adjustment is required [G].
- **When not to use:** When complex material differentiation (e.g., separating fat, muscle, bone simultaneously with distinct colors) is needed; use general piecewise transfer functions instead [G].

## Background
Originating from standard radiological display practices, window/level mapping is adapted for volume rendering to provide a familiar interface for medical professionals [S1, unofficial]. The method simplifies the transfer function configuration to two parameters, aligning with the standard DICOM window/level attributes [S2, unofficial]. Image appearance remains dependent on the original scan, acquisition protocol, and decoding quality [S1, unofficial].

## Sources
[S1] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)
[S2] kadmielp/MRI3D, https://github.com/kadmielp/MRI3D, fetched 2026-10-26 (unofficial)
