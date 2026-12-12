# Hue Transfer Function
Also called: Hue Cycle Transfer Function, Smoothstep Hue Mapping
## Overview
A procedural transfer function that maps a scalar input value to an RGB color based on hue cycles, using smoothstep functions to create continuous color bands [S1, unofficial]. It solves the problem of generating distinct, smooth color regions for scalar data without relying on lookup tables [S1, unofficial]. It builds on [Cosine Palette Color Mapping](3359-cosine-palette-color-mapping.md) and differs from the [Blue-Red Colormap](3921-blue-red-colormap.md) by cycling through multiple hue segments rather than a single gradient [S1, unofficial].
## How it works
**Inputs:**
- `x`: Scalar input value [S1, unofficial].
- `HUE`: Constant defining the width of one hue segment (also called `HUE_PART` in the source) [S1, unofficial].

**Outputs:**
- `RGB`: A 3-component color vector with components in $[0, 1]$ [S1, unofficial].
- `Alpha`: Fixed at $1.0$ [S1, unofficial].

**Data Structures:**
- No persistent data structures; the function is stateless and procedural [S1, unofficial].

**Steps:**
1. Evaluate the `smoothstep` function for each channel using the standard cubic Hermite interpolation [G].
2. Calculate the Red channel component:
   $$ r = \text{smoothstep}(HUE, 2 \cdot HUE, x) - \text{smoothstep}(4 \cdot HUE, 5 \cdot HUE, x) $$
3. Calculate the Green channel component:
   $$ g = \text{smoothstep}(0, HUE, x) - \text{smoothstep}(3 \cdot HUE, 4 \cdot HUE, x) $$
4. Calculate the Blue channel component:
   $$ b = \text{smoothstep}(2 \cdot HUE, 3 \cdot HUE, x) - \text{smoothstep}(5 \cdot HUE, 6 \cdot HUE, x) $$
5. Return the final color:
   $$ RGB = (1 - r, g, b) $$
   $$ Alpha = 1.0 $$

**Parameters:**
- `HUE`: $1/6 \approx 0.16666666666666$ [S1, unofficial].

**Edge Cases:**
- Not given in the sources [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hue_transfer_function(x: float, hue: float = 1.0/6.0) -> tuple:
    """
    Maps scalar x to RGB color using hue cycles.
    """
    def smoothstep(edge0: float, edge1: float, x_val: float) -> float:
        # Standard cubic Hermite interpolation [G]
        t = max(0.0, min(1.0, (x_val - edge0) / (edge1 - edge0)))
        return t * t * (3.0 - 2.0 * t)

    r = smoothstep(hue, 2.0 * hue, x) - smoothstep(4.0 * hue, 5.0 * hue, x)
    g = smoothstep(0.0, hue, x) - smoothstep(3.0 * hue, 4.0 * hue, x)
    b = smoothstep(2.0 * hue, 3.0 * hue, x) - smoothstep(5.0 * hue, 6.0 * hue, x)

    return (1.0 - r, g, b, 1.0)
```
## Subtopics

### [HSV Hue Color Mapping](7085-hsv-hue-color-mapping.md)
Maps scalar values exclusively to the hue channel of HSV, keeping saturation and value constant to avoid lighting interference. Useful for encoding secondary scalar fields or vector properties on isosurfaces.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Not given in the sources [S1, unofficial].
- **Strengths:** Not given in the sources [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].
- **When to use:** Not given in the sources [S1, unofficial].
- **When not to use:** Not given in the sources [S1, unofficial].
## Background
Documented in the `terier/vpt` repository [S1, unofficial]. Detailed origin, history, and development are not given in the sources [S1, unofficial].
## Sources
[S1] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
