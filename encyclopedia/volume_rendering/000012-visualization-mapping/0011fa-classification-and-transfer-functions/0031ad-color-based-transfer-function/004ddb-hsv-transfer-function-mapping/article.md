# HSV Transfer Function Mapping
Also called: HSV Color Mapping
## Overview
HSV Transfer Function Mapping uses the HSV (Hue, Saturation, Value) color space to define transfer functions in volume rendering [S1, unofficial]. It addresses the difficulty of simultaneously mapping data values to color and brightness by providing separate mappings for each, which is easier than using RGB [S1, unofficial]. It builds on [Color-Based Transfer Function](6581-color-based-transfer-function.md) [G].

## How it works
**Inputs and Outputs:**
- Input: A scalar data value $d$ (e.g., voxel intensity) and user-defined transfer function parameters in HSV space [G].
- Output: An RGBA color value $(R, G, B, \alpha)$ for the voxel [G].

**Data Structures:**
- HSV Tuple: $(H, S, V)$ where $H \in [0, 1)$, $S \in [0, 1]$, $V \in [0, 1]$ [G].
- RGB Tuple: $(R, G, B)$ where each component $\in [0, 1]$ [G].
- Opacity $\alpha$: Mapped separately or derived from $V$ depending on implementation [G].

**Steps:**
1. **Map Data to HSV:** Define three independent transfer functions $T_H(d)$, $T_S(d)$, and $T_V(d)$ that map the input data value $d$ to Hue, Saturation, and Value respectively [S1, unofficial].
2. **Convert HSV to RGB:** Apply a standard conversion algorithm to transform the $(H, S, V)$ tuple into an $(R, G, B)$ triple suitable for rendering [S1, unofficial].
3. **Composite:** Combine the resulting RGB color with opacity $\alpha$ to produce the final fragment color [G].

**Formulas:**
The conversion from HSV to RGB uses standard piecewise linear equations [G]. Let $H, S, V$ be normalized to $[0, 1]$. Let $C = V \times S$ (chroma) [G]. Let $H' = H \times 6$ [G]. Let $X = C \times (1 - |H' \mod 2 - 1|)$ [G]. Let $m = V - C$ [G]. Depending on the integer part of $H'$: [G]
- If $0 \le H' < 1$: $(R', G', B') = (C, X, 0)$ [G]
- If $1 \le H' < 2$: $(R', G', B') = (X, C, 0)$ [G]
- If $2 \le H' < 3$: $(R', G', B') = (0, C, X)$ [G]
- If $3 \le H' < 4$: $(R', G', B') = (0, X, C)$ [G]
- If $4 \le H' < 5$: $(R', G', B') = (X, 0, C)$ [G]
- If $5 \le H' < 6$: $(R', G', B') = (C, 0, X)$ [G]
Final RGB: [G]
$R = R' + m$ [G]
$G = G' + m$ [G]
$B = B' + m$ [G].

**Parameters:**
- Typical values for $H, S, V$ are normalized to $[0, 1]$ [G].
- Hue is often represented in degrees $[0, 360)$ in user interfaces, requiring conversion to $[0, 1)$ for calculation [G].

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point precision in HSV-to-RGB conversion can cause minor color banding if not handled carefully [G].
- **Boundaries:** Hue is cyclic; $H=0$ and $H=1$ (or $360^\circ$) represent the same color (Red). Discontinuities may occur if transfer functions cross this boundary without wrapping [G].
- **Degenerate Input:** If $S=0$, the color is grayscale regardless of $H$. If $V=0$, the color is black [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hsv_to_rgb(h, s, v):
    """
    Converts HSV to RGB.
    h, s, v are floats in [0, 1].
    Returns r, g, b floats in [0, 1].
    """
    if s == 0:
        return v, v, v
    c = v * s
    h_prime = h * 6
    x = c * (1 - abs((h_prime % 2) - 1))
    m = v - c
    if h_prime < 1:
        r_prime, g_prime, b_prime = c, x, 0
    elif h_prime < 2:
        r_prime, g_prime, b_prime = x, c, 0
    elif h_prime < 3:
        r_prime, g_prime, b_prime = 0, c, x
    elif h_prime < 4:
        r_prime, g_prime, b_prime = 0, x, c
    elif h_prime < 5:
        r_prime, g_prime, b_prime = x, 0, c
    else:
        r_prime, g_prime, b_prime = c, 0, x
    return r_prime + m, g_prime + m, b_prime + m

def apply_hsv_transfer_function(data_value, h_func, s_func, v_func):
    """
    Applies HSV transfer functions to a data value.
    h_func, s_func, v_func are callable mappings from data_value to [0, 1].
    Returns (r, g, b, alpha).
    """
    h = h_func(data_value)
    s = s_func(data_value)
    v = v_func(data_value)
    r, g, b = hsv_to_rgb(h, s, v)
    # Alpha mapping is implementation-dependent [G]
    alpha = v
    return r, g, b, alpha
```

## Subtopics

### [Separate Color and Intensity Transfer Functions](19963-separate-color-and-intensity-transfer-functions.md)
This method addresses the difficulty of simultaneously mapping data values to both color and brightness in volume rendering by decoupling the two aspects. It solves the problem of perceptual uniformity in high-contrast environments by using a color space that separates intensity (luminance) from chromaticity, allowing independent transfer functions for each. Unlike RGB-based approaches where color and intensity are entangled, this method allows the user to specify separate transfer functions for chrominance channels while computing luminance using established monochromatic algorithms.

## Operating characteristics
- **Time Complexity:** $O(1)$ per voxel for the HSV-to-RGB conversion and transfer function evaluation [G].
- **Memory Complexity:** $O(1)$ auxiliary memory per voxel [G].
- **Strengths:** Decoupling of color and brightness simplifies the navigation task in the 4D transfer function space [S1, unofficial].
- **Limitations:** Not given in the sources. [G]
- **When to use:** When separate mappings for color and brightness are preferred over RGB [S1, unofficial].
- **When not to use:** Not given in the sources. [G]

## Background
The use of HSV (Hue, Saturation, Value) color space for transfer functions is motivated by the ease of specifying colors compared to RGB [S1, unofficial]. It provides separate mappings for color and brightness, which simplifies the navigation task in the 4D transfer function space (3 axes for RGB color and one for transparency) [S1, unofficial]. Simple algorithms exist to convert the HSV values into the RGB triples used in volume rendering [S1, unofficial]. This approach is part of the broader exploration of volume rendering via transfer functions, which constitutes a navigation task in a 4D space [S1, unofficial].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
