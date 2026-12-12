# Cosine Palette Color Mapping

Also called: Inigo Quilez Palette

## Overview
Cosine Palette Color Mapping generates smooth color gradients from a normalized scalar input by evaluating a parametric cosine function with distinct phase shifts per RGB channel [S1, unofficial]. It provides a lightweight, procedural alternative to discrete lookup tables for volume rendering transfer functions [G].

## How it works
**Inputs and Outputs:**
- Input: A normalized scalar value $t \in [0, 1]$ representing the data value mapped to the transfer function domain.
- Output: An RGB color vector $\mathbf{r} = (r, g, b)$ where each component is in $[0, 1]$.

**Data Structures:**
The method uses four constant vectors of size 3 (RGB) to define the palette parameters:
- $\mathbf{a}$: Base color offset (vec3).
- $\mathbf{b}$: Amplitude scaling (vec3).
- $\mathbf{c}$: Frequency scaling (vec3).
- $\mathbf{d}$: Phase shift (vec3).

**Formula:**
The color is computed as:
$$ \mathbf{r}(t) = \mathbf{a} + \mathbf{b} \cdot \cos(2\pi (\mathbf{c} \cdot t + \mathbf{d})) $$
where all operations are component-wise and $\mathbf{c}$ denotes the frequency vector [S1, unofficial]. The cosine function returns values in $[-1, 1]$ [G].

**Parameters:**
The standard palette uses the following fixed parameters [S1, unofficial]:
- $\mathbf{a} = (0.5, 0.5, 0.5)$
- $\mathbf{b} = (0.5, 0.5, 0.5)$
- $\mathbf{c} = (1.0, 1.0, 1.0)$
- $\mathbf{d} = (0.00, 0.33, 0.67)$

**Steps:**
1. Clamp input $t$ to $[0, 1]$ to handle out-of-bounds values [G].
2. Compute the argument for each channel: $arg_i = 2\pi (c_i t + d_i)$ for $i \in \{0, 1, 2\}$ [G].
3. Evaluate the cosine for each channel: $val_i = \cos(arg_i)$ [G].
4. Scale by amplitude and add base: $r_i = a_i + b_i \cdot val_i$ [G].
5. Clamp each channel to $[0, 1]$ to handle precision errors or out-of-bounds inputs [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cosine_palette(t: float) -> tuple:
    """
    Generates an RGB color using the Inigo Quilez cosine palette.
    
    Args:
        t: Normalized scalar input in [0, 1].
        
    Returns:
        Tuple (r, g, b) with values in [0, 1].
    """
    # Standard palette parameters
    a = (0.5, 0.5, 0.5)
    b = (0.5, 0.5, 0.5)
    c = (1.0, 1.0, 1.0)
    d = (0.00, 0.33, 0.67)
    
    # Clamp input to [0, 1]
    t = max(0.0, min(1.0, t))
    
    r = 0.0
    g = 0.0
    b_val = 0.0
    
    # Compute RGB channels
    for i in range(3):
        arg = 2.0 * math.pi * (c[i] * t + d[i])
        cos_val = math.cos(arg)
        channel = a[i] + b[i] * cos_val
        # Clamp to [0, 1]
        channel = max(0.0, min(1.0, channel))
        
        if i == 0:
            r = channel
        elif i == 1:
            g = channel
        else:
            b_val = channel
            
    return (r, g, b_val)
```

## Subtopics

### [Blue-Red Colormap](3921-blue-red-colormap.md)
The Blue-Red Colormap converts raw disparity or depth maps into color-coded depth maps for visualization, handling invalid values and normalizing depth to the near-far range. It encodes distance information into a blue-to-red gradient. The method processes raw depth or disparity data through normalization and channel-wise linear mapping.

### [Hue Transfer Function](4574-hue-transfer-function.md)
A procedural transfer function that maps a scalar input value to an RGB color by cycling through hue bands using smoothstep functions. It solves the problem of creating distinct, continuous color regions for scalar data without relying on lookup tables, ensuring smooth transitions between color segments. It differs from [Cosine Palette Color Mapping](3359-cosine-palette-color-mapping.md) by using piecewise linear approximations (smoothstep) rather than trigonometric functions, and from [Blue-Red Colormap](3921-blue-red-colormap.md) by supporting multi-band hue cycling rather than a single gradient.

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, involving a few trigonometric evaluations and arithmetic operations [G].
- **Memory Complexity:** $O(1)$, as it is a parametric function requiring no lookup table storage if evaluated on the fly [G]. If discretized into a LUT, it requires $O(N)$ memory for $N$ entries [G].
- **Strengths:** Produces smooth, continuous gradients with distinct color regions due to phase shifts [G]. Computationally inexpensive [G].
- **Limitations:** The color distribution is fixed by the parameters; custom palettes require tuning $\mathbf{a}, \mathbf{b}, \mathbf{c}, \mathbf{d}$ [G]. Not inherently perceptually uniform without specific parameter choices [G].
- **When to use:** When a smooth, procedural color gradient is needed without storing a large LUT, or when integrating directly into shaders for real-time volume rendering [G].

## Background
The method is attributed to Inigo Quilez, a graphics programmer known for his work on ray marching and procedural shading [S1, unofficial]. It has become a popular technique in the procedural graphics community for generating aesthetically pleasing color maps [G].

## Sources
[S1] Show HN: Volume rendering 3D data in Three.js and GLSL, https://github.com/SuboptimalEng/volume-rendering, fetched 2026-10-26 (unofficial)
