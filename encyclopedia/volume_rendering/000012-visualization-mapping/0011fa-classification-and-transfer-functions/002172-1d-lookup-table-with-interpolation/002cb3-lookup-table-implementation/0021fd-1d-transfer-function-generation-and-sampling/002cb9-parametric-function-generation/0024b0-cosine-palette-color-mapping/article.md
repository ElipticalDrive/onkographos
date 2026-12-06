# Cosine Palette Color Mapping

Also called: Inigo Quilez Palette

## Overview
Cosine Palette Color Mapping generates a smooth color gradient from a normalized scalar input using a parametric cosine function with distinct phase offsets for each RGB channel [S1, unofficial]. It maps a scalar $t \in [0, 1]$ to an RGBA vector using a single continuous trigonometric equation, building on [Parametric Function Generation](5349-parametric-function-generation.md) [G]. It differs from sibling methods like the [Gaussian Transfer Function](4408-gaussian-transfer-function.md) and [Sigmoid Function with Jacobian](6497-sigmoid-function-with-jacobian.md) by using trigonometric interference rather than probability distributions or logistic curves [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A normalized scalar value $t \in [0, 1]$, typically derived from voxel data via the parent [1D Transfer Function Generation and Sampling](2689-1d-transfer-function-generation-and-sampling.md) method [G].
- Output: An RGBA vector $\mathbf{C} = (R, G, B, \alpha)$. The RGB components are computed via the palette function; $\alpha$ is typically set to 1.0 or determined by a separate opacity transfer function [G].

**Data Structures:**
The method relies on four constant 3D vectors representing R, G, B channels [S1, unofficial]:
- $\mathbf{a}$: Base color offset.
- $\mathbf{b}$: Amplitude scaling.
- $\mathbf{c}$: Frequency scaling.
- $\mathbf{d}$: Phase shift.

**Numbered Steps:**
1. Receive normalized scalar input $t \in [0, 1]$ [S1, unofficial].
2. Compute the phase vector $\mathbf{p} = \mathbf{c} \cdot t + \mathbf{d}$ using component-wise multiplication and addition [S1, unofficial].
3. Evaluate the cosine function component-wise: $\mathbf{v} = \cos(2\pi \cdot \mathbf{p})$ [S1, unofficial].
4. Scale by amplitude and add base offset: $\mathbf{C}_{rgb} = \mathbf{a} + \mathbf{b} \cdot \mathbf{v}$ [S1, unofficial].
5. Clamp each RGB component to $[0, 1]$ and combine with $\alpha$ to form the output vector [G].

**Parameters:**
The standard parameters defined by Inigo Quilez are [S1, unofficial]:
- $\mathbf{a} = (0.5, 0.5, 0.5)$
- $\mathbf{b} = (0.5, 0.5, 0.5)$
- $\mathbf{c} = (1.0, 1.0, 1.0)$
- $\mathbf{d} = (0.00, 0.33, 0.67)$

**Formula:**
The color $\mathbf{C}_{rgb}$ is calculated as [S1, unofficial]:
$$ \mathbf{C}_{rgb} = \mathbf{a} + \mathbf{b} \cdot \cos\left(2\pi \cdot (\mathbf{c} \cdot t + \mathbf{d})\right) $$
Where:
- $\cdot$ denotes component-wise multiplication [S1, unofficial].
- $\cos$ is applied component-wise [S1, unofficial].
- $2\pi$ is the constant $2 \times \pi$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cosine_palette(t: float) -> tuple:
    # Define constant vectors [S1, unofficial]
    a = (0.5, 0.5, 0.5)
    b = (0.5, 0.5, 0.5)
    c = (1.0, 1.0, 1.0)
    d = (0.00, 0.33, 0.67)
    
    # Step 2: Compute phase vector p = c * t + d
    phase_r = c[0] * t + d[0]
    phase_g = c[1] * t + d[1]
    phase_b = c[2] * t + d[2]
    
    # Step 3: Evaluate cosine component-wise: v = cos(2π * p)
    cos_r = math.cos(2 * math.pi * phase_r)
    cos_g = math.cos(2 * math.pi * phase_g)
    cos_b = math.cos(2 * math.pi * phase_b)
    
    # Step 4: Scale by amplitude and add base offset: C = a + b * v
    r = a[0] + b[0] * cos_r
    g = a[1] + b[1] * cos_g
    b_ch = a[2] + b[2] * cos_b
    
    # Step 5: Clamp to [0, 1] to handle potential precision issues or out-of-bounds t [G]
    r = max(0.0, min(1.0, r))
    g = max(0.0, min(1.0, g))
    b_ch = max(0.0, min(1.0, b_ch))
    
    return (r, g, b_ch)
```

**Edge Cases and Pitfalls:**
- **Input Range:** The formula assumes $t \in [0, 1]$ [S1, unofficial]. If $t$ falls outside this range, the colors may wrap or produce unintended hues [G]. Clamping $t$ or the output is recommended [G].
- **Alpha Channel:** This method only defines RGB [S1, unofficial]. Opacity must be handled separately [G].

## Subtopics

### [Blue-Red Colormap](3921-blue-red-colormap.md)
Converts depth/disparity maps to color-coded gradients using linear channel mapping, distinct from the trigonometric approach of Cosine Palette. Choose when visualizing distance information.

### [Hue Transfer Function](4574-hue-transfer-function.md)
Maps scalars to RGB by cycling hue bands using smoothstep functions, distinct from the continuous cosine interference of Cosine Palette. Choose when piecewise linear interpolation is preferred.

## Operating characteristics
Not given in the sources [S1, unofficial].

## Background
The method was described by Inigo Quilez [S1, unofficial].

## Sources
[S1] Show HN: Volume rendering 3D data in Three.js and GLSL, https://github.com/SuboptimalEng/volume-rendering, fetched 2026-10-26 (unofficial)
