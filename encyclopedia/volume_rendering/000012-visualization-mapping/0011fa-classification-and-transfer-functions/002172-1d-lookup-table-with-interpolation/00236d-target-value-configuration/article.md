# Target Value Configuration

Also called: Isovalue selection

## Overview
Target Value Configuration is a method for defining volume rendering appearance by specifying discrete data values of interest and their associated visual properties [S1, unofficial]. It allows users to select up to five target data values, assign distinct RGB colors, define allowable deviation windows, and set maximum opacity [S1, unofficial]. Samples near the center of a target's deviation window are rendered with higher opacity than those near the window edges, providing visual clues about proximity to the target [S1, unofficial]. Unlike general transfer function editing which maps continuous ranges, this method focuses on highlighting specific features within the data, such as isosurfaces, by rendering samples near the target value with higher opacity than those at the window edges [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Scalar volume data; user configuration of up to five target values [S1, unofficial].
*   **Output:** A classification mapping where each voxel's scalar value is mapped to an RGBA color based on proximity to configured targets [G].

**Data Structures**
The configuration is stored as a list of records, one for each target value selected [S1, unofficial]. Each record contains:
1.  **Target Value:** The scalar data value of interest [G].
2.  **RGB Triplet:** Three real numbers in the range $[0.0, 1.0]$ representing the color [S1, unofficial].
3.  **Allowable Value Deviation:** A scalar defining the "window" width around the target value [S1, unofficial].
4.  **Maximum Opacity:** A scalar in the range $[0.0, 1.0]$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_target_value(v, targets):
    # v: scalar value of the current voxel
    # targets: list of dicts with keys 'value', 'rgb', 'deviation', 'max_opacity'
    alpha_out = 0.0
    color_out = (0.0, 0.0, 0.0)
    for t in targets:
        d = abs(v - t['value'])
        if d <= t['deviation']:
            # Linear falloff: 1.0 at center, 0.0 at edges [G]
            factor = 1.0 - (d / t['deviation'])
            local_alpha = factor * t['max_opacity']
            # Front-to-back alpha blending [G]
            alpha_out, color_out = alpha_blend(color_out, alpha_out, t['rgb'], local_alpha)
    return color_out, alpha_out

def alpha_blend(c1, a1, c2, a2):
    # Standard front-to-back compositing [G]
    a_new = a1 + a2 * (1.0 - a1)
    c_new = (c1[0] * a1 + c2[0] * a2 * (1.0 - a1),
             c1[1] * a1 + c2[1] * a2 * (1.0 - a1),
             c1[2] * a1 + c2[2] * a2 * (1.0 - a1))
    return c_new, a_new
```

**Parameters**
*   **Number of Targets:** Up to 5 [S1, unofficial].
*   **RGB Values:** Real numbers in $[0.0, 1.0]$ [S1, unofficial].
*   **Max Opacity:** Real number in $[0.0, 1.0]$ [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Color Ambiguity:** Using identical RGB triplets for different target values causes surfaces to appear with the same color, leading to ambiguity [S1, unofficial].
*   **Color Crossover:** RGB triplets must be distinct enough that variations in surface highlighting do not cause surfaces with different initial colors to appear identical [S1, unofficial].
*   **Zero Deviation:** If deviation is 0, only the exact isovalue is rendered, potentially resulting in no visible surface if sampling misses the exact value [G].

## Subtopics

### Manual Specification with Dual Domain Interaction
This variant provides an interactive interface for defining transfer functions, including target values [G]. It combines direct manipulation of the transfer function plot with volume inspection [S2, unofficial].
*   **Opacity TF Drawing:** User drags the mouse with the left button to draw a line, setting the shape of the opacity transfer function [S2, unofficial].
*   **Interval Selection:** User uses the right mouse button to set an interval of influence in the voxel value axis [S2, unofficial].
*   **Color Assignment:** User selects a color from a picker. The interval is painted with this color, linearly interpolated with existing ones. The center receives the selected color, and contribution decreases toward the borders [S2, unofficial].
*   **Opacity Scaling:** User scales opacities in the selected interval using the keyboard [S2, unofficial].
*   **Dual Domain Interaction:** A clipping plane sweeps the volume. The sampled slice is displayed as a gray-level image. As the mouse moves, the voxel value is shown, and a marker appears on the TF plot. Clicking increases the opacity for that voxel value [S2, unofficial].

### Out-of-Range and NaN Handling
This variant extends the configuration to handle scalar values that fall outside the defined range or are invalid (NaN) [S3].
*   **Definition:** Mechanisms to define specific colors and opacities for NaN, below-range, and above-range values [S3].
*   **Data Layout:**
    *   **NaN Color:** RGB 3-tuple of doubles in $[0, 1]$ [S3].
    *   **NaN Opacity:** Double in $[0, 1]$ [S3].
    *   **Below/Above Range Color:** RGB 3-tuple of doubles in $[0, 1]$ [S3].
    *   **NaN Color RGBA:** RGBA 4-tuple of doubles in $[0, 1]$ [S3].
*   **Logic:** When retrieving a color via `GetIndexedColor`, if there are no control points or the index is less than 0, the `NanColor` is returned [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Standard implementations iterate over targets per voxel, yielding $O(N \cdot T)$ [G].
*   **Memory Complexity:** Not given in the sources. Storage scales with the number of targets, $O(T)$ [G].
*   **Strengths:** Intuitive for isolating specific features (isosurfaces); provides visual clues about proximity to target values via opacity gradients [S1, unofficial].
*   **Limitations:** Limited to 5 targets [S1, unofficial]; requires careful color selection to avoid ambiguity [S1, unofficial]; less flexible for complex, multi-feature distributions compared to continuous transfer functions [G].
*   **When to use:** When the user wants to highlight specific isosurfaces or distinct material types defined by precise scalar values [G].
*   **When not to use:** When the data requires smooth transitions between many features or when the scalar distribution is complex and cannot be captured by a few discrete windows [G].

## Background
The concept of target value configuration originated in early volumetric rendering systems for aerodynamic flow field data [S1, unofficial]. It was introduced in the work described in [S1, unofficial], where it was used to allow users to select large values of interest and associate them with RGB colors and maximum opacity. The method was designed to provide visual clues about the proximity of a surface's value to the target value, with samples near the center of the value window being more opaque than those near the edges [S1, unofficial]. Later implementations, such as those in VTK [S3], extended this to handle edge cases like NaN and out-of-range values. Interactive variants, such as the manual specification with dual domain interaction, were developed to assist users in correlating the transfer function domain with the spatial domain during design [S2, unofficial].

## Sources
[S1] DTIC ADA202661: Volumetric Rendering Techniques for the Display of Three-Dimensional Aerodynamic Flow Field Data, https://archive.org/details/DTIC_ADA202661, fetched 2026-10-26 (unofficial)
[S2] Especificação de funções de transferência unidimensionais e multidimensionais para visualização volumétrica direta, http://hdl.handle.net/10183/12077, fetched 2026-10-30 (unofficial)
[S3] vtkColorTransferFunctions, http://www.vtk.org/doc/nightly/html/classvtkColorTransferFunction.html, fetched 2026-10-29
