# Cosine Palette Color Mapping

Also called: Inigo Quilez Palette

## Overview
Cosine Palette Color Mapping generates smooth color gradients from a normalized scalar input $t \in [0, 1]$ by evaluating a parametric cosine function with distinct phase offsets for each RGB channel [S1, unofficial]. It differs from [Gaussian Transfer Function](4408-gaussian-transfer-function.md) by using periodic trigonometric basis functions rather than bell-shaped curves, and from [Hue Transfer Function](4574-hue-transfer-function.md) by relying on additive channel mixing with fixed phase shifts rather than explicit hue rotation logic [G].

## How it works
**Inputs and Outputs:**
- Input: A normalized scalar value $t \in [0, 1]$.
- Output: An RGB color vector $\mathbf{c} \in [0, 1]^3$.

**Data Structures:**
The method uses four constant vectors $\mathbf{a}, \mathbf{b}, \mathbf{c}, \mathbf{d}$ of size 3, representing the Red, Green, and Blue channels [G].

**Parameters:**
The standard palette uses the following fixed parameters [G]:
- $\mathbf{a} = (0.5, 0.5, 0.5)$
- $\mathbf{b} = (0.5, 0.5, 0.5)$
- $\mathbf{c} = (1.0, 1.0, 1.0)$
- $\mathbf{d} = (0.00, 0.33, 0.67)$

**Formula:**
The color $\mathbf{c}(t)$ is computed as:
$$ \mathbf{c}(t) = \mathbf{a} + \mathbf{b} \cdot \cos\left(2\pi \cdot (\mathbf{c} \cdot t + \mathbf{d})\right) $$
where all operations are performed component-wise across the RGB channels [G].

**Steps:**
1. Clamp the input scalar $t$ to the range $[0, 1]$ [G].
2. Calculate the argument for each channel: $arg_i = 2\pi \cdot (c_i \cdot t + d_i)$ for $i \in \{R, G, B\}$ [G].
3. Compute the cosine of each argument: $val_i = \cos(arg_i)$ [G].
4. Scale by amplitude and add offset: $result_i = a_i + b_i \cdot val_i$ [G].
5. Clamp each channel result to $[0, 1]$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cosine_palette(t: float) -> tuple[float, float, float]:
    a = (0.5, 0.5, 0.5)
    b = (0.5, 0.5, 0.5)
    c = (1.0, 1.0, 1.0)
    d = (0.0, 0.33, 0.67)

    t = max(0.0, min(1.0, t))
    r = a[0] + b[0] * math.cos(2.0 * math.pi * (c[0] * t + d[0]))
    g = a[1] + b[1] * math.cos(2.0 * math.pi * (c[1] * t + d[1]))
    b_ch = a[2] + b[2] * math.cos(2.0 * math.pi * (c[2] * t + d[2]))

    return (max(0.0, min(1.0, r)), max(0.0, min(1.0, g)), max(0.0, min(1.0, b_ch)))
```

**Edge Cases:**
- Input $t$ outside $[0, 1]$ must be clamped before evaluation to prevent unexpected color wrapping [G].
- The phase shifts $(0.0, 0.33, 0.67)$ are chosen to create a smooth transition through the color spectrum without abrupt jumps [G].

## Subtopics

### [Blue-Red Colormap](3921-blue-red-colormap.md)
Converts depth/disparity maps to color using piecewise linear mapping based on this palette.

### [Hue Transfer Function](4574-hue-transfer-function.md)
Uses smoothstep-based hue cycles, differing in channel composition strategy [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, requiring three cosine evaluations and basic arithmetic [G].
- **Memory Complexity:** $O(1)$ for procedural evaluation, or $O(N)$ if pre-baked into a lookup table [G].
- **Strengths:** Not given in the sources [G].
- **Limitations:** Not given in the sources [G].
- **When to use:** Not given in the sources [G].

## Background
The method originates from procedural graphics shader programming [G]. Not given in the sources.

## Sources
[S1] Show HN: Volume rendering 3D data in Three.js and GLSL, https://github.com/SuboptimalEng/volume-rendering, fetched 2026-10-26 (unofficial)
