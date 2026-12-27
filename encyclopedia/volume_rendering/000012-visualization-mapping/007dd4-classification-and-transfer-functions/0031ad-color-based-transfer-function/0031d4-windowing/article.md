# Windowing

Also called: Window Specification, Window/Level

## Overview
Windowing is a classification and transfer function technique that maps a specific range of scalar data values (the "window") to a linear ramp of output colors or opacities, while mapping values outside this range to boundary colors (typically black or white) [S1, unofficial]. It solves the problem of visualizing specific tissue types or data ranges within a volume by isolating contrast from background noise or irrelevant structures [S1, unofficial]. It differs from its parent [Color-Based Transfer Function](6581-color-based-transfer-function.md) by using a simple linear ramp rather than arbitrary color mappings, and from [Clamping](11530-clamping.md) by explicitly defining linear ramps and material distributions rather than just truncating values [G].

## How it works
**Inputs and Outputs:**
*   Input: A scalar data value $x$.
*   Parameters: Window center $c$, window width $w$ (where $w \ge 1$) [S1, unofficial].
*   Output: A color value $C$ in the range $[0, 1]$ [S1, unofficial].

**Data Structures:**
Not given in the sources.

**Steps:**
1.  Define the window boundaries based on the center $c$ and width $w$. The lower bound is $c - 0.5 - (w-1)/2$ and the upper bound is $c - 0.5 + (w-1)/2$ [S1, unofficial].
2.  Compare the input value $x$ against these boundaries [S1, unofficial].
3.  If $x$ is below the lower bound, output 0 (black) [S1, unofficial].
4.  If $x$ is above the upper bound, output 1 (white) [S1, unofficial].
5.  If $x$ is within the window, linearly interpolate the value to the range $[0, 1]$ [S1, unofficial].

**Formula:**
The mapping is defined by the following piecewise function [S1, unofficial]:

$$
C = \begin{cases} 
0 & \text{if } x \le c - 0.5 - \frac{w-1}{2} \\
1 & \text{if } x > c - 0.5 + \frac{w-1}{2} \\
\frac{x - (c - 0.5)}{w - 1} + 0.5 & \text{otherwise}
\end{cases}
$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def windowing(x, c, w):
    """
    Maps scalar value x to color C in [0, 1] using window center c and width w.
    """
    if w == 1:
        return 0.5  # [G] Guard against division by zero; source assumes w > 1 for interpolation
    lower_bound = c - 0.5 - (w - 1) / 2
    upper_bound = c - 0.5 + (w - 1) / 2
    if x <= lower_bound:
        return 0.0
    elif x > upper_bound:
        return 1.0
    else:
        return (x - (c - 0.5)) / (w - 1) + 0.5
```

**Parameters:**
*   $c$ (center): The midpoint of the window [S1, unofficial].
*   $w$ (width): The range of values mapped to the full output spectrum. Must be $\ge 1$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   If $w=1$, the denominator in the linear interpolation becomes 0. [G] Implementation should guard against division by zero if $w$ is user-controlled.
*   Values outside the window are mapped to hard boundaries (0 or 1), which can create sharp discontinuities if the data contains noise near the window edges [S1, unofficial].

## Subtopics

### [Channel Window and Transfer Function Initialization](8807-channel-window-and-transfer-function-initialization.md)
Channel Window and Transfer Function Initialization establishes the initial mapping from scalar volume data values to RGBA colors and opacities for display [G]. It solves the problem of visualizing specific tissue types or data ranges by defining a "window" (contrast) and "level" (brightness) or by assigning fixed transfer functions to specific data channels [G]. It differs from its parent [Windowing](6611-windowing.md) by focusing on the setup of these parameters for multi-channel or multi-material volumes, and from [Clamping](11530-clamping.md) by explicitly defining linear ramps and material distributions rather than just truncating values [G].

### [Clamping](11530-clamping.md)
Clamping is a technique to handle scalar values outside the defined transfer function range by mapping them to boundary colors or black. It differs from the default behavior of mapping out-of-range values to black by instead saturating them to the boundary colors of the transfer function, ensuring that extreme values remain visible rather than disappearing into the background.

### Narrow Interval Weighting
Narrow Interval Weighting is a weighting function that is 1 for values in a specific narrow range and 0 elsewhere, used to focus error reduction on salient intervals [S2]. It differs from wide interval weighting by covering only the minimal interval widths needed to cover non-transparent portions of color-opacity transfer functions, yielding results closer to ground truth [S2]. It is chosen when minimizing RMS error for specific data features is prioritized over global coverage [S2]. A key pitfall is that artifacts are typical of block-wise downsampling, with a smoothing effect on the data and discontinuities at block (or subvolume) boundaries [S2]. For the QVAPOR variable of the climate test data set, RMS error increases as the interval width increases from 0.1 to 0.9, demonstrating that narrower intervals require fewer samples to reconstruct the volume with a given level of error [S2].

## Operating characteristics
**Time and Memory Complexity:**
The method is $O(1)$ in time and memory per voxel, as it involves simple arithmetic operations [S1, unofficial].

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
*   Strengths: Simple to implement and understand; effective for isolating specific tissue types or data ranges using histogram guidance [S1, unofficial].

**When to use it and when not:**
Use when visualizing specific scalar ranges or tissue types guided by data histograms [S1, unofficial].

## Background
Windowing originated as one of the simplest transfer functions in volume visualization, mapping a range of data values to a linear ramp of grayscales [S1, unofficial]. It is commonly defined by its center and width, and histograms of data values are often used to guide the selection of appropriate window parameters for different tissue types (e.g., fat, tissue, bone) [S1, unofficial].

## Sources
[S1] PDF Direct Volume Rendering - KTH, https://www.kth.se/social/files/565e35dff27654457fb84363/08_VolumeRendering.pdf, fetched 2026-10-27 (unofficial)
[S2] Histogram spectra for multivariate time-varying volume LOD selection, https://zenodo.org/records/1275223, fetched 2026-10-26
