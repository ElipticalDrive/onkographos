# Masking with Gaussian Transition

Also called: Focus+Context Masking, Mask lens

## Overview
Masking with Gaussian Transition provides a focus+context interaction technique that smoothly fades the visibility of specific volume regions or parameters from a center point outward [S1]. It solves the problem of abrupt visual discontinuities in volume rendering by applying a Gaussian weighting function to parameter weights within a defined masking region [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** User-defined mask region parameters, volume data, and current rendering parameters such as opacity and color [G].
*   **Output:** A rendered image where the masked region exhibits a smooth transition from full visibility to full transparency [G].

**Data Structures:**
*   **G-Buffer (Geometric Buffer):** A 2.5D data structure storing per-pixel view-dependent information required for blending [S1]. Fields include rendering color, depth, opacity, virtual thickness (optional), normal vectors (optional), object ID (optional), and texture coordinates (optional) [S1].

**Method Steps:**
1.  **Define Mask Region:** Identify the center and extent of the masking region in the view space [G].
2.  **Calculate Gaussian Weight:** For each pixel or sample point within the masking region, calculate a weight $w$ based on its distance $d$ from the mask center $c$ [G]. The weight follows the Gaussian function $w(d) = e^{-\frac{d^2}{2\sigma^2}}$ [G].
3.  **Apply Weight to Parameters:** Multiply the original rendering parameters by the calculated weight $w$ to fade them from the center to the edge of the masking region [S1].
4.  **Render and Blend:** Render the scene using the weighted parameters and store intermediate results in the G-Buffer [S1]. Composite the final image using 3D blending techniques based on depth, transparency, and virtual thickness [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
def apply_gaussian_mask(rendering_params, mask_center, mask_sigma, pixel_position):
    """
    Applies Gaussian masking to rendering parameters.
    
    Args:
        rendering_params: Tuple of (opacity, color) for the current pixel.
        mask_center: 2D or 3D coordinates of the mask center.
        mask_sigma: Standard deviation for the Gaussian falloff.
        pixel_position: 2D or 3D coordinates of the current pixel/sample.
        
    Returns:
        Tuple of (masked_opacity, masked_color).
    """
    dist_sq = sum((p - c)**2 for p, c in zip(pixel_position, mask_center))
    weight = math.exp(-dist_sq / (2 * mask_sigma**2))
    original_opacity, original_color = rendering_params
    masked_opacity = original_opacity * weight
    masked_color = original_color * weight
    return masked_opacity, masked_color
```

**Parameters:**
*   `mask_sigma`: Controls the spread of the Gaussian transition [G].
*   `mask_center`: Defines the focal point of the mask [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Ensure floating-point precision is sufficient for small distances to avoid numerical instability in the exponential function [G].
*   **Boundaries:** Pixels outside the mask region retain their original parameters [G].
*   **Degenerate Input:** If `mask_sigma` is zero, the weight becomes a Dirac delta function, potentially causing artifacts; a minimum non-zero value should be enforced [G].

## Subtopics

### Defocus-aware Mask Generation
This variant generates masks based on defocus cues rather than explicit user-defined centers [S2, unofficial]. The pipeline initializes `valid_F=1.0` and `valid_K=0.0` for fake rendering to simulate defocus [S2, unofficial]. It renders a standard view and a defocused view [S2, unofficial]. The defocused rendering undergoes tone mapping [S2, unofficial]. The circle-of-confusion alpha (`coc_alpha`) and depth are normalized for mask network input [S2, unofficial]. An outfocus mask is computed by passing the rendered image, normalized depth, and normalized CoC alpha into a neural network (`mask_net`) [S2, unofficial]. The infocus mask is derived as `1.0 - outfocus_mask` [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides visually smooth transitions that preserve context without hard edges [S1].
*   **Limitations:** Requires G-Buffer storage and additional blending passes for complex compositing [S1].
*   **When to use:** Focus+context visualization requiring soft boundaries [S1].
*   **When not to use:** Tasks requiring precise hard boundaries for measurement or analysis [G].

## Background
The technique is described in the context of "Ghosted Illustration Rendering using Depth-based Blending Techniques" [S1]. It utilizes G-buffers and Gaussian weighting to create smooth visibility transitions [S1]. It belongs to a broader family of focus+context visualization methods that aim to reduce visual clutter while maintaining scene context [S1].

## Sources
[S1] Ghosted Illustration Rendering using Depth-based Blending Techniques, https://doi.org/10.15701/kcgs.2020.26.3.1, fetched 2026-10-29
[S2] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
