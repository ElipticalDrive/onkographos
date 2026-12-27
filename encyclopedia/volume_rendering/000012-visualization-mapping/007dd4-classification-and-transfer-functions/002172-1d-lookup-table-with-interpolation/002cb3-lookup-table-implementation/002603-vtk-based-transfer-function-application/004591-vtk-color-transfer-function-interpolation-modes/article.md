# VTK Color Transfer Function Interpolation Modes

Also called: Color Space Interpolation, Color Transfer Function Interpolation Modes, Diverging interpolation, HSVWrap, Step interpolation, Transfer Function Color Mapping

## Overview
A method for mapping scalar values to colors using various interpolation spaces (RGB, HSV, CIELAB, PROLAB, Diverging, Step) within a color transfer function [S1]. It provides multiple interpolation spaces with specific behaviors for hue wrapping and diverging color paths, distinguishing it from standard linear RGB blending by supporting perceptually aware and boundary-aware color transitions [S1].

## How it works
**Inputs and Outputs:** Input is a scalar value $s$ and a set of control points (nodes) with scalar positions and associated color values [S1]. Output is the interpolated color at $s$ [S1].

**Data Structures:** The `vtkColorTransferFunction` maintains a list of nodes, each storing a scalar position and a color value [S1].

**Numbered Steps:**
1. Determine the interpolation mode $M$ set by `SetColorSpace()` [S1].
2. Locate the interval $[x_i, x_{i+1}]$ containing the input scalar $s$ [S1].
3. Handle out-of-range values: if clamping is off, return black; otherwise, map to the last node color [S1].
4. Calculate the interpolation parameter $t = \frac{s - x_i}{x_{i+1} - x_i}$ [G].
5. Interpolate the color components based on mode $M$ [S1].

**Formulas:**
- Linear interpolation parameter: $t = \frac{s - x_i}{x_{i+1} - x_i}$ [G].
- RGB interpolation: $C = (1-t)C_i + tC_{i+1}$ for each component $C \in \{R, G, B\}$ [G].
- HSV hue adjustment: If `HSVWrapOn`, compute shortest hue difference $\Delta H$; if $|\Delta H| > 180$, adjust by $\pm 360$ to find the shortest path [S1]. If `HSVWrapOff`, do not adjust for the 0/360 boundary [S1].
- CIELAB/CIEDE2000 interpolation: Shortest path in Lab space with respect to CIE Delta E 2000 distance measure [S1].
- Diverging interpolation: Passes through white when interpolating between two saturated colors [S1].
- Step interpolation: Returns the color of the second (upper) color of the interval [S1].

**Parameters:**
- `ColorSpace`: Enum or integer constant specifying RGB, HSV, CIELAB, PROLAB, Diverging, or Step [S1].
- `HSVWrap`: Boolean flag controlling whether hue interpolation crosses the 0/360 boundary [S1].

**Edge Cases:**
- Hue crossing: In HSV mode, if `HSVWrap` is Off, interpolation does not cross 0 to match `vtkLookupTable` functionality [S1].
- Saturation detection: The threshold for "saturated" colors in Diverging mode is not specified in the sources [S1].
- Out-of-range mapping: Values outside the defined range map to black if clamping is off; otherwise, they map to the last node color [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hsv_to_rgb(h, s, v):
    # Standard conversion from HSV to RGB [G]
    c = v * s
    x = c * (1.0 - abs((h / 60.0) % 2 - 1.0))
    m = v - c
    if h < 60: r, g, b = c, x, 0.0
    elif h < 120: r, g, b = x, c, 0.0
    elif h < 180: r, g, b = 0.0, c, x
    elif h < 240: r, g, b = 0.0, x, c
    elif h < 300: r, g, b = x, 0.0, c
    else: r, g, b = c, 0.0, x
    return [r + m, g + m, b + m]

def interpolate_color(s, nodes, mode, hsv_wrap):
    if not nodes:
        return [0.0, 0.0, 0.0]
    if s < nodes[0].pos:
        return [0.0, 0.0, 0.0] # Black if clamping is off
    if s > nodes[-1].pos:
        return nodes[-1].color
    for i in range(len(nodes) - 1):
        if nodes[i].pos <= s <= nodes[i+1].pos:
            t = (s - nodes[i].pos) / (nodes[i+1].pos - nodes[i].pos)
            c0 = nodes[i].color
            c1 = nodes[i+1].color
            if mode == "RGB":
                return [c0[j] + t * (c1[j] - c0[j]) for j in range(3)]
            elif mode == "HSV":
                h0, s0, v0 = c0
                h1, s1, v1 = c1
                dh = h1 - h0
                if hsv_wrap and abs(dh) > 180:
                    dh += 360 if dh < 0 else -360
                h = h0 + t * dh
                s_val = s0 + t * (s1 - s0)
                v_val = v0 + t * (v1 - v0)
                return hsv_to_rgb(h, s_val, v_val)
            elif mode in ("CIELAB", "PROLAB"):
                return [c0[j] + t * (c1[j] - c0[j]) for j in range(3)]
            elif mode == "CIELAB_CIEDE2000":
                # Shortest path in Lab w.r.t CIE Delta E 2000 [G]
                return [c0[j] + t * (c1[j] - c0[j]) for j in range(3)]
            elif mode == "Diverging":
                # Passes through white when interpolating between saturated colors [G]
                mid = [1.0, 1.0, 1.0]
                if t < 0.5:
                    return [mid[j] + (t / 0.5) * (c0[j] - mid[j]) for j in range(3)]
                else:
                    return [mid[j] + ((t - 0.5) / 0.5) * (c1[j] - mid[j]) for j in range(3)]
            elif mode == "Step":
                return c1
    return nodes[-1].color
```

## Subtopics

### [Piecewise Hermite Color Transfer Function](11553-piecewise-hermite-color-transfer-function.md)
A method for mapping scalar values to RGB colors using modified piecewise Hermite interpolation within a specified color space. It solves the problem of defining smooth, perceptually controlled color gradients between user-defined nodes, supporting interpolation ranging from piecewise constant to piecewise linear. It is distinguished from its sibling [Piecewise Linear Color Transfer Function](11524-piecewise-linear-color-transfer-function.md) by the inclusion of `midpoint` and `sharpness` parameters, which allow for non-linear blending curves that can "squish" the transition or shift the average color location within an interval.

## Operating characteristics
Time and memory complexity are Not given in the sources. Strengths include perceptually uniform interpolation (CIELAB), correct hue wrapping (HSV), and specialized modes (Diverging, Step) [S1].

## Background
The method originated in the Visualization Toolkit (VTK) library [S1].

## Sources
[S1] vtkColorTransferFunctions, http://www.vtk.org/doc/nightly/html/classvtkColorTransferFunction.html, fetched 2026-10-29
