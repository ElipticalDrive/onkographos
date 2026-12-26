# Color Scaling


## Overview
Color scaling adjusts the intensity of the red, green, and blue components of a color by a multiplicative factor while preserving the alpha channel. It solves the problem of modulating color brightness independently of material opacity in volume rendering. It differs from general color transformations by operating directly on the RGB components without altering the transparency channel.

## How it works
**Inputs and Outputs:**
- Input: An integer color value, a scaling factor.
- Output: A new integer color value with scaled RGB components and the original alpha channel.

**Data Structures:**
The color is represented as a 32-bit integer. The exact bit layout is Not given in the sources. Standard 32-bit ARGB packing is assumed [G].

**Steps:**
1. Extract the alpha, red, green, and blue components from the integer color value using bit shifting and masking.
2. Multiply each RGB component by the scaling factor.
3. Clamp the scaled RGB values to the valid range [0, 255] and cast to integers.
4. Reconstruct the output color integer by combining the original alpha component with the new RGB values.

**Formulas:**
$$R_{out} = \text{clamp}(R_{in} \times s, 0, 255)$$
$$G_{out} = \text{clamp}(G_{in} \times s, 0, 255)$$
$$B_{out} = \text{clamp}(B_{in} \times s, 0, 255)$$
where $R_{in}, G_{in}, B_{in}$ are the original 8-bit RGB components, $s$ is the scaling factor, and $\text{clamp}(x, a, b)$ restricts $x$ to the interval $[a, b]$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def color_scale(color_int: int, scale_factor: float) -> int:
    # Extract components using bit shifting and masking
    alpha = (color_int >> 24) & 0xFF
    red = (color_int >> 16) & 0xFF
    green = (color_int >> 8) & 0xFF
    blue = color_int & 0xFF

    # Multiply each RGB component by the factor
    r_scaled = red * scale_factor
    g_scaled = green * scale_factor
    b_scaled = blue * scale_factor

    # Clamp to [0, 255] and cast to int
    r_int = max(0, min(255, int(r_scaled)))
    g_int = max(0, min(255, int(g_scaled)))
    b_int = max(0, min(255, int(b_scaled)))

    # Reconstruct the color integer with the original alpha and the new RGB values
    return (alpha << 24) | (r_int << 16) | (g_int << 8) | b_int
```

**Parameters:**
- `scale_factor`: A float value. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Overflow:** Large scaling factors may produce RGB values exceeding the integer range; clamping is required for standard 8-bit representations [G].
- **Alpha Preservation:** The alpha channel must not be scaled.
- **Negative Factors:** Scaling factors below zero invert color intensity and should be clamped to zero or handled explicitly [G].

## Subtopics

### Lighting Transfer Function with High Dynamic Range
A rendering approach where the unmodulated color for a voxel exceeds 1.0 (intensity) to accommodate higher dynamic range lighting for translucent materials, requiring alpha modulation in the fragment program [S2]. It sets itself apart by allowing RGB values to exceed the standard hardware limit of 1.0 before final compositing, enabling physically valid compositing of colors brighter than their alpha value (e.g., reflective water, flames) [S2]. Choose this when rendering translucent materials with high-intensity lighting where standard hardware blending would clip highlights [S2]. A light scaling factor larger than one is passed to the fragment program to modulate all light intensities [S2]. A key pitfall is that standard hardware implementations often treat 1.0 as the brightest intensity, so this method requires exceeding that limit [S2]. Alpha modulation must be done in the fragment program rather than in the framebuffer blending stage to correctly composite RGB colors larger than the alpha value [S2].

## Operating characteristics
Time complexity: O(1) per color value. Memory complexity: O(1). Strengths: Preserves opacity semantics, allows for high dynamic range lighting in specific contexts [S2]. Limitations: Standard hardware blending may clip colors exceeding 1.0 unless handled in the fragment program [S2]. Use for enhancing contrast or simulating high-intensity light sources in translucent materials [S2]. Do not use when strict adherence to standard sRGB [0.0, 1.0] range is required without post-processing.

## Background
Not given in the sources.

## Sources
[S1] conradplake/ray-marching-shader, https://github.com/conradplake/ray-marching-shader, fetched 2026-10-27 (unofficial)
[S2] Lighting Transfer Functions Using Gradient Aligned Sampling, https://www.cs.ucdavis.edu/~ma/papers/lightingtf.pdf, fetched 2026-10-29
