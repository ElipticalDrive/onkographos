# Gaussian Transfer Function

Also called: 3-Gaussian Transfer Function, TransferFunctionWidget3

## Overview
The Gaussian Transfer Function is a parametric method for generating a 4-channel RGBA lookup table (LUT) using three Gaussian basis functions to map scalar volume data to color and opacity [S1, unofficial]. It solves the problem of defining smooth, multi-modal classification boundaries in volume rendering by allowing users to specify centers, widths, and opacities for distinct data regions [S1, unofficial]. It differs from its siblings by explicitly normalizing RGB channels by their maximum value among them to preserve hue relationships when overlapping Gaussian contributions exceed unit intensity, a step not present in [Cosine Palette Color Mapping](3359-cosine-palette-color-mapping.md) or [Sigmoid Function with Jacobian](6497-sigmoid-function-with-jacobian.md) [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Three parameter lists for $j \in \{0, 1, 2\}$: `levels` $[l_0, l_1, l_2]$ (center positions in $[0, 1]$, default $[0.1, 0.5, 0.8]$), `opacities` $[o_0, o_1, o_2]$ (maximum opacity contributions, default $[0.4, 0.1, 0.1]$), and `widths` $[w_0, w_1, w_2]$ (standard deviations, default $[0.1, 0.1, 0.1]$) [S1, unofficial]. The reference implementation uses fixed RGB vectors for each bump: Red, Green, and Blue, obtained via `matplotlib.colors.colorConverter.to_rgb` [S1, unofficial].
*   **Output:** A NumPy array `rgba` of shape $(1024, 4)$, where index $i$ maps to scalar value $t_i = i / 1023.0$ [S1, unofficial].

**Data Structures:**
*   `rgba`: 2D array of shape $(1024, 4)$ [S1, unofficial].
    *   `rgba[i, 0:3]`: RGB color components [S1, unofficial].
    *   `rgba[i, 3]`: Alpha (opacity) component [S1, unofficial].

**Steps:**
1. Initialize `rgba` as a zero-filled array of shape $(1024, 4)$ [G].
2. For each texel index $i$ from $0$ to $1023$:
    a. Compute normalized position $t = i / 1023.0$ [S1, unofficial].
    b. For each Gaussian bump $j \in \{0, 1, 2\}$:
        i. Calculate Gaussian intensity: $I_j = \exp\left(-\left(\frac{t - l_{j}}{w_{j}}\right)^2\right)$ [S1, unofficial].
        ii. Add color contribution: `rgba[i, 0:3] += C_j * o_{j} * I_j` [S1, unofficial].
        iii. Add opacity contribution: `rgba[i, 3] += o_{j} * I_j` [S1, unofficial].
    c. Normalize RGB channels: Let $M = \max(\text{rgba}[i, 0], \text{rgba}[i, 1], \text{rgba}[i, 2])$ [S1, unofficial]. If $M > 0$, divide `rgba[i, 0:3]` by $M$ to preserve hue relationships and prevent overflow [S1, unofficial].
3. Clamp all values in the `rgba` array to $[0, 1]$ [S1, unofficial].
4. Return `rgba` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_gaussian_transfer_function(levels, opacities, widths):
    N = 1024
    rgba = np.zeros((N, 4))
    colors = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    for i in range(N):
        t = i / 1023.0
        for j in range(3):
            intensity = np.exp(-((t - levels[j]) / widths[j]) ** 2)
            rgba[i, 0:3] += colors[j] * opacities[j] * intensity
            rgba[i, 3] += opacities[j] * intensity
        max_rgb = np.max(rgba[i, 0:3])
        if max_rgb > 0:
            rgba[i, 0:3] /= max_rgb
    rgba = np.clip(rgba, 0.0, 1.0)
    return rgba
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If `rgba[i, 0:3].max()` is $0$ (no Gaussian contributes color), division results in NaN [S1, unofficial]. The reference implementation performs the division unconditionally, leaving NaNs in the array [S1, unofficial]. The corrected pseudocode guards against this by checking `max_rgb > 0` before division [G].

## Subtopics

### [Explorable Image Representation](6507-explorable-image-representation.md)
A method that pre-renders scalar data into multi-layered 2D images, decoupling interaction from 3D data. It is chosen when computational resources are limited and interactive exploration of layer transparency is required without re-rendering.

## Operating characteristics
*   **Time and memory complexity:** Not given in the sources [S1, unofficial].
*   **Measured performance:** Not given in the sources [S1, unofficial].
*   **Strengths and limitations:** Simple parameterization with three bumps; fixed color mapping to Red, Green, Blue in the reference implementation [S1, unofficial].
*   **When to use:** When a user needs to define three distinct scalar ranges with specific colors and opacities in a volume renderer that supports LUT-based classification [S1, unofficial].

## Background
The method originates from the `ipyvolume` library, specifically the `TransferFunctionWidget3` class, which provides a Python-based implementation for generating transfer functions using matplotlib colors [S1, unofficial]. It was developed as part of the interactive volume visualization tools for Jupyter notebooks [S1, unofficial]. It differs from `TransferFunctionJsBumps` by computing the RGBA texture in Python rather than relying on a JavaScript-based model [S1, unofficial].

## Sources
[S1] https://github.com/maartenbreddels/ipyvolume/blob/master/ipyvolume/transferfunction.py, fetched 2026-10-29 (unofficial)
