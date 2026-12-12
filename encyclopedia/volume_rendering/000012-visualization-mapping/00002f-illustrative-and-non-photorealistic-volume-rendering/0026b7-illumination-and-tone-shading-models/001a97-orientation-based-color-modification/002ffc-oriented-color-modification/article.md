# Oriented Color Modification


## Overview
Oriented Color Modification alters the color, saturation, value, and transparency of volume samples based on the orientation of the gradient relative to the viewer, using the HSV color space to apply intuitive illustrative techniques [S1]. It sets itself apart from its parent [Orientation-Based Color Modification](798-orientation-based-color-modification.md) by explicitly decreasing the color value (V) as the angle between the gradient and the viewer increases to simulate oriented fading [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume sample color $C_{in}$, volume sample opacity $\alpha_{in}$, gradient vector $\mathbf{g}$ at the sample point, and viewer direction vector $\mathbf{v}$ [S1].
*   **Output:** Modified color $C_{out}$ and modified opacity $\alpha_{out}$ [S1].

**Data Structures:**
*   Vectors $\mathbf{g}$ and $\mathbf{v}$ are 3D floating-point vectors [G].
*   Color is represented in HSV (Hue, Saturation, Value) space for intuitive manipulation [S1].

**Steps:**
1.  **Compute Orientation:** Calculate the angle $\theta$ between $\mathbf{g}$ and $\mathbf{v}$ using $\cos \theta = \frac{\mathbf{g} \cdot \mathbf{v}}{\|\mathbf{g}\| \|\mathbf{v}\|}$ [G].
2.  **Convert to HSV:** Convert $C_{in}$ to HSV components $(H, S, V)$ [G].
3.  **Modulate Value:** Decrease $V$ as $\theta$ increases to simulate oriented fading [S1]. The output follows $V_{out} = V \cdot f(\theta)$, where $f(\theta)$ is a decreasing function of $\theta$ [S1].
4.  **Modulate Saturation and Opacity:** The technique modifies saturation and transparency, but specific formulas are not detailed in the sources [S1].
5.  **Convert Back to RGB:** Convert the modified HSV $(H, S_{out}, V_{out})$ back to RGB to obtain $C_{out}$ [G].

**Formulas:**
*   $\cos \theta = \frac{\mathbf{g} \cdot \mathbf{v}}{\|\mathbf{g}\| \|\mathbf{v}\|}$ computes the orientation cosine [G].
*   $V_{out} = V \cdot f(\theta)$ modulates brightness based on orientation [S1].

**Parameters:**
*   **Fading Function $f(\theta)$:** Controls the rate of value decrease. Not given in the sources [G].
*   **Saturation/Opacity Modulation Functions:** Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **Zero Gradient:** If $\mathbf{g}$ is zero, the orientation is undefined [G].
*   **Viewer Direction:** Ensure $\mathbf{v}$ is normalized before computation [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def oriented_color_modification(color_rgb, alpha_in, gradient, viewer_dir):
    # Normalize vectors
    g_len = math.sqrt(sum(x*x for x in gradient))
    v_len = math.sqrt(sum(x*x for x in viewer_dir))
    g = [gradient[i]/g_len for i in range(3)]
    v = [viewer_dir[i]/v_len for i in range(3)]
    
    # Compute cosine of angle between gradient and viewer
    cos_theta = sum(g[i]*v[i] for i in range(3))
    
    # Convert RGB to HSV
    h, s, v_in = rgb_to_hsv(color_rgb)
    
    # Modulate Value: decrease as angle increases (cos_theta decreases) [S1]
    # Standard linear fade implementation since exact function is not specified [G]
    v_out = v_in * max(0.0, cos_theta)
    
    # Modulate Saturation and Opacity: formulas not specified in sources [S1]
    s_out = s
    alpha_out = alpha_in
    
    # Convert back to RGB
    color_out = hsv_to_rgb(h, s_out, v_out)
    
    return color_out, alpha_out

def rgb_to_hsv(c):
    # Standard RGB to HSV conversion [G]
    r, g, b = c
    max_c = max(r, g, b)
    min_c = min(r, g, b)
    diff = max_c - min_c
    if max_c == 0:
        return 0.0, 0.0, 0.0
    s = diff / max_c
    if diff == 0:
        h = 0.0
    elif max_c == r:
        h = 60.0 * ((g - b) / diff)
    elif max_c == g:
        h = 60.0 * (2.0 + (b - r) / diff)
    else:
        h = 60.0 * (4.0 + (r - g) / diff)
    if h < 0:
        h += 360.0
    return h, s, max_c

def hsv_to_rgb(h, s, v):
    # Standard HSV to RGB conversion [G]
    if s == 0:
        return v, v, v
    h = h / 60.0
    i = int(h)
    f = h - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    if i == 0:
        return v, t, p
    elif i == 1:
        return q, v, p
    elif i == 2:
        return p, v, t
    elif i == 3:
        return p, q, v
    elif i == 4:
        return t, p, v
    else:
        return v, p, q
```

## Subtopics

### IDVR ColAndOpModulator
A modulation step that adjusts the color and opacity of the current sample point prior to adapted compositing [S2, unofficial]. It sets itself apart by explicitly modulating opacity alongside color and calculating a new specular intensity based on modified gradients along cut-away borders [S2, unofficial]. It is used within the Importance-Driven Volume Rendering (IDVR) pipeline to enhance visual clarity in cut-away views [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Not given in the sources [G].
*   **Limitations:** Not given in the sources [G].
*   **When to use:** Not given in the sources [G].

## Background
Oriented Color Modification was introduced as part of the "Volume Illustration" framework by Rheingans et al. in 2001 [S1]. It adapts techniques from technical illustration, such as oriented fading, to volume rendering to help viewers understand the 3D structure of volumetric data [S1]. The method leverages the HSV color space for intuitive control over color attributes [S1].

## Sources
[S1] Volume illustration: nonphotorealistic rendering of volume models, https://www.csee.umbc.edu/~rheingan/pubs/volillus.tvcg01.pdf, fetched 2026-10-27
[S2] Implementation of Importance-Driven Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2005/Thurner-2005-IVR/Thurner-2005-IVR-paper.pdf, fetched 2026-10-29 (unofficial)
