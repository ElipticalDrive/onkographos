# Polynomial Smooth Minimum

Also called: SDF Smin, smoothmin, Quilez smin, Smooth Minimum, Quilez smooth min, Polynomial smoothmin

## Overview

Polynomial Smooth Minimum is a differentiable blending operator for two Signed Distance Function (SDF) values, creating a smooth union of shapes without the sharp edges inherent in the standard boolean `min` operation [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial][S6, unofficial][S8, unofficial]. It interpolates the distance values with a smooth polynomial controlled by a blending radius parameter $k$, allowing primitives to merge organically [S4, unofficial][S7, unofficial].

## How it works

**Inputs and Outputs:**
- Input: Two scalar distance values $a$ and $b$ (the SDF values of two primitives at a point), and a scalar smoothing radius $k \ge 0$ [S5, unofficial].
- Output: A single scalar distance value representing the blended SDF [S1, unofficial].

**Data Structures:**
- No complex data structures are required; the operation is element-wise on scalar floats [G].

**Parameters:**
- $k$: The blending radius or smoothness factor. It controls the width of the transition zone between the two shapes [S7, unofficial].
  - Typical values: 0.2 or 0.3 [S5, unofficial].
  - Source [S12, unofficial] uses $k=32$ for an exponential variant, while the polynomial variants cited in [S1, unofficial][S2, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S8, unofficial] use $k$ as a direct radius [S1, unofficial][S5, unofficial].

**Formulas:**
There are two primary polynomial formulations found in the sources [S1, unofficial][S5, unofficial].

1.  **Quilez's Quadratic Smooth Minimum (Linear Mix Form):**
    This is the most frequently cited "Quilez smin" in the provided sources [S1, unofficial][S2, unofficial][S4, unofficial][S6, unofficial][S8, unofficial].
    
    Let $h$ be a blending weight:
    $$ h = \text{clamp}\left(0.5 + 0.5 \cdot \frac{b - a}{k}, 0.0, 1.0\right) $$
    
    The result is:
    $$ d_{smooth} = a \cdot h + b \cdot (1 - h) - k \cdot h \cdot (1 - h) $$
    
    Another equivalent form found in [S5, unofficial] uses a different $h$ definition based on the absolute difference:
    $$ h = \frac{\max(k - |a - b|, 0)}{k} $$
    $$ d_{smooth} = \min(a, b) - h^2 \cdot k \cdot 0.25 $$
    
    The sources [S1, unofficial][S2, unofficial][S4, unofficial][S6, unofficial][S8, unofficial] use the linear mix formulation. [S5, unofficial] uses the min-correction formulation. Both are cited as "Polynomial Smooth Minimum" or "Quilez smin" [S1, unofficial][S5, unofficial].

2.  **Power Mean Approximation (Alternative Polynomial):**
    [S9, unofficial][S10, unofficial] cite a blending function:
    $$ d_{smooth} = \left( \frac{a^k b^k}{a^k + b^k} \right)^{1/k} $$
    This is often used for $k > 0$. However, the term "Polynomial Smooth Minimum" in the context of "Quilez smin" primarily refers to the quadratic approximation above [S1, unofficial][S5, unofficial].

**Numbered Steps (Quilez Quadratic Form):**
1.  Check if $k$ is effectively zero. If $k \le 10^{-6}$, return $\min(a, b)$ to avoid division by zero and revert to hard union [S5, unofficial].
2.  Calculate the intermediate blend factor $h$:
    $$ h = \text{clamp}\left(0.5 + 0.5 \cdot \frac{b - a}{k}, 0.0, 1.0\right) $$
3.  Calculate the linear interpolation between $a$ and $b$ using $h$ [S4, unofficial]. Note that `mix(b, a, h)` is $b + h(a - b) = a \cdot h + b \cdot (1 - h)$ [S4, unofficial].
4.  Subtract the quadratic correction term $k \cdot h \cdot (1 - h)$ from the linear interpolation [S1, unofficial][S2, unofficial].
5.  Return the result.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def polynomial_smooth_minimum(a: float, b: float, k: float) -> float:
    """
    Computes the polynomial smooth minimum of two SDF values a and b
    using the quadratic approximation (Quilez smin).
    
    Args:
        a: Distance value of the first primitive.
        b: Distance value of the second primitive.
        k: Smoothing radius. Must be >= 0.
        
    Returns:
        Blended distance value.
    """
    # Guard against division by zero and revert to hard min if k is negligible
    if k <= 1e-6:
        return min(a, b)
    
    # Calculate blend factor h
    h = 0.5 + 0.5 * (b - a) / k
    if h < 0.0:
        h = 0.0
    elif h > 1.0:
        h = 1.0
        
    # Linear interpolation: mix(b, a, h) = b + h * (a - b)
    # Which is equivalent to: a * h + b * (1 - h)
    linear_mix = a * h + b * (1.0 - h)
    
    # Subtract quadratic correction term
    result = linear_mix - k * h * (1.0 - h)
    
    return result
```

**Edge Cases and Pitfalls:**
- **$k=0$**: Division by zero in the calculation of $h$. Must be handled by falling back to `min(a, b)` [S5, unofficial].
- **Continuity**: The function is differentiable, avoiding the sharp discontinuities of standard boolean operations [S3, unofficial][S6, unofficial][S8, unofficial].

## Subtopics

### Polynomial Smooth Maximum
Polynomial Smooth Maximum implements smooth intersection of SDFs [S5, unofficial]. It negates the inputs, applies smooth minimum, and negates the result: $\text{smax}(a, b, k) = -\text{smin}(-a, -b, k)$ [S3, unofficial]. Using the min-correction formulation from [S5, unofficial]:
$$ h = \frac{\max(k - |a - b|, 0)}{k} $$
$$ \text{smax}(a, b, k) = \max(a, b) + h^2 \cdot k \cdot 0.25 $$
This is used for smooth intersections or to create "blobby" unions where the material expands [S5, unofficial].

### Min
Returns the minimum of two values [S13]. Inputs are $a$ and $b$ [S13].

## Operating characteristics

- **Time Complexity**: $O(1)$. The operation involves a constant number of arithmetic operations (addition, subtraction, multiplication, division, clamp) [G].
- **Memory Complexity**: $O(1)$. No additional memory is allocated [G].
- **Strengths**: Provides smooth, organic transitions between shapes [S4, unofficial][S7, unofficial]. Differentiable, allowing for gradient-based optimization or smooth normals [S3, unofficial].
- **Limitations**: The resulting distance field is an approximation rather than a true Euclidean distance field [G].
- **When to use**: When organic, metaball-like merging of primitives is desired [S4, unofficial][S7, unofficial].

## Background

The Polynomial Smooth Minimum, specifically the quadratic approximation known as "Quilez smin", was popularized by Íñigo Quilez in his article "Blending SDF Geometry" [S6, unofficial][S8, unofficial]. It is used in ray marching to combine SDFs [S1, unofficial][S2, unofficial]. It serves as a practical alternative to the exponential smooth minimum (which uses $-\frac{\ln(e^{-ka} + e^{-kb})}{k}$) [S12, unofficial], offering a balance between smoothness and computational efficiency [G]. The method is used to create complex, organic shapes from simple primitives [S4, unofficial][S7, unofficial].

## Sources

[S1] haydenparker3/3D-Sphere-Tracing, https://github.com/haydenparker3/3D-Sphere-Tracing, fetched 2026-10-26 (unofficial)
[S2] ollituohenmaa/raymarching-pathtracer, https://github.com/ollituohenmaa/raymarching-pathtracer, fetched 2026-10-26 (unofficial)
[S3] arguskern/lumina-graphics-lab, https://github.com/arguskern/lumina-graphics-lab, fetched 2026-10-26 (unofficial)
[S4] MohammadHossinzehi/sdf-raymarcher, https://github.com/MohammadHossinzehi/sdf-raymarcher, fetched 2026-10-26 (unofficial)
[S5] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
[S6] PDF Further Graphics - University of Cambridge, https://www.cl.cam.ac.uk/teaching/1920/FGraphics/1.%20Ray%20Marching%20and%20Signed%20Distance%20Fields.pdf, fetched 2026-10-27 (unofficial)
[S7] Painting with Math: A Gentle Study of Raymarching, https://blog.maximeheckel.com/posts/painting-with-math-a-gentle-study-of-raymarching/, fetched 2026-10-27 (unofficial)
[S8] Sample - Ray Marching and Signed Distance Functions, https://github.com/ComputeNode/cyfra/pull/13, fetched 2026-10-27 (unofficial)
[S9] Ray Marching with Signed Distance Fields - Scribd, https://www.scribd.com/document/831412915/1-Ray-Marching-and-Signed-Distance-Fields, fetched 2026-10-27 (unofficial)
[S10] GPU Ray Marching Techniques, https://www.scribd.com/document/814069988/5-GPU-Ray-Marching, fetched 2026-10-28 (unofficial)
[S11] Ray Marching with Three.js Guide, https://www.scribd.com/document/882338593/Ray-Marching-in-Three-js, fetched 2026-10-28 (unofficial)
[S12] Volumetric Rendering: Signed Distance Functions - Alan Zucconi, https://www.alanzucconi.com/2016/07/01/signed-distance-functions/, fetched 2026-10-28 (unofficial)
[S13] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
