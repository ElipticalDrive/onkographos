# Smoothstep Interpolation
Also called: Cubic Hermite Spline Interpolation (Smoothstep), Perlin Smoothstep, smoothstep

## Overview
Smoothstep is a cubic Hermite spline interpolation method used to fade values between two edges to prevent popping artifacts in volume rendering and lighting [S1, S2, unofficial]. It sets itself apart from linear interpolation by providing smooth first derivatives at the boundaries [G].

## How it works
**Inputs and Outputs:**
- Input: A scalar value $x$, a lower edge $e_0$, and an upper edge $e_1$.
- Output: A scalar value $y \in [0, 1]$ representing the interpolated result.

**Data Structures:**
The method operates on scalar values without requiring complex data structures [G].

**Steps:**
1. Normalize the input $x$ to the range $[0, 1]$ relative to the edges $e_0$ and $e_1$ [S2, S3, unofficial].
2. Apply the cubic polynomial to the normalized value [S2, S3, unofficial].

**Formula:**
Let $t$ be the normalized interpolation factor:
$$ t = \text{clamp}\left(\frac{x - e_0}{e_1 - e_0}, 0.0, 1.0\right) $$
The result $y$ is:
$$ y = t^2 (3 - 2t) $$
This maps $0 \to 0$ and $1 \to 1$ [S1, S3, unofficial].

**Parameters:**
- $e_0$: Lower edge. Typical values depend on the transfer function's domain (e.g., density or scalar field values) [G].
- $e_1$: Upper edge. Must be distinct from $e_0$ to avoid division by zero [G].

**Edge Cases and Pitfalls:**
- If $e_0 = e_1$, the division is undefined. Implementers should handle this as a special case, typically returning $0$ or $1$ depending on context, or ensuring $e_0 \neq e_1$ [G].
- Precision issues may arise if $x$ is very close to $e_0$ or $e_1$ due to floating-point rounding, though clamping mitigates out-of-bounds results [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def smoothstep(e0: float, e1: float, x: float) -> float:
    if e0 == e1:
        return 0.0 if x <= e0 else 1.0
    t = (x - e0) / (e1 - e0)
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return t * t * (3.0 - 2.0 * t)
```

## Subtopics

### [Transfer Function](1272-transfer-function.md)
Defines the mapping from scalar values to color and opacity. Smoothstep is often used within transfer functions to create smooth transitions between material classes [G].

### [Cubic Spline Transfer Function](1811-cubic-spline-transfer-function.md)
Uses higher-order splines for more complex shapes. Smoothstep is a specific cubic case with fixed boundary conditions, simpler to implement but less flexible than general cubic splines [G].

### [Piecewise Linear Interpolation (Lookup Table)](2643-piecewise-linear-interpolation-lookup-table.md)
Uses straight lines between points. Smoothstep provides smoother derivatives than linear interpolation, reducing visual artifacts [G].

### [Target Value Configuration](3046-target-value-configuration.md)
Specifies the values at control points. Smoothstep uses these as edges $e_0$ and $e_1$ [G].

### [Lookup Table Implementation](5347-lookup-table-implementation.md)
Discusses storage and retrieval. Smoothstep can be precomputed into a LUT or computed on-the-fly [G].

### [2D Transfer Function with Gradient Magnitude](5491-2d-transfer-function-with-gradient-magnitude.md)
Extends transfer functions to include gradient information. Smoothstep can be applied to individual dimensions or combined [G].

### [3D Transfer Function](5777-3d-transfer-function.md)
Uses three scalar inputs. Smoothstep can be applied independently to each dimension [G].

### [Generic Operators](10489-generic-operators.md)
General-purpose functions. Smoothstep is a specific operator for interpolation [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample [G].
- **Memory Complexity:** $O(1)$ [G].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Provides smooth transitions, preventing visual artifacts like popping [S1, S2, unofficial]. Simple to implement and computationally inexpensive [G].
- **Limitations:** Fixed boundary conditions (zero derivative at edges) may not suit all artistic requirements [G].
- **When to use:** When smooth transitions between material classes are needed without the complexity of higher-order splines [G].
- **When not to use:** When complex, non-monotonic transfer function shapes are required, or when higher-order continuity ($C^2$) is necessary [G].

## Background
The method is based on cubic Hermite interpolation, which ensures that the function and its first derivative are continuous at the boundaries [G]. It is used for fading lighting samples in and out to prevent popping artifacts [S1, S2, unofficial].

## Sources
[S1] A Minecraft-alpha-style voxel game written in Rust with a custom engine, https://github.com/dollspace-gay/Wildforge, fetched 2026-10-26 (unofficial)
[S2] TakTikFR/Volumetric-Path-Tracing, https://github.com/TakTikFR/Volumetric-Path-Tracing, fetched 2026-10-26 (unofficial)
[S3] mingtu149411/Noise-Cloud, https://github.com/mingtu149411/Noise-Cloud, fetched 2026-10-27 (unofficial)
