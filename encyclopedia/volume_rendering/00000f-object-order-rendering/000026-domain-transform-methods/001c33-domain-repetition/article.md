# Domain Repetition

Also called: Infinite Repetition (Domain Repetition), Modular Repetition, Periodization, Tiling via modulo

## Overview
Domain Repetition is a technique to create infinite repetitions of an object in space by wrapping coordinates using modulo arithmetic [S1, unofficial][S3, unofficial]. It maps input positions into a fundamental repeating cell, allowing infinite tiling without increasing geometric complexity [S3, unofficial]. Unlike primitive blending, it creates hard, periodic boundaries via modulo arithmetic [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A point $p$ in 3D space (typically the ray-marched position) and a cell size vector $c$ defining the repetition period in each dimension [S3, unofficial][S4, unofficial].
*   **Output:** A transformed point $q$ mapped into the fundamental repeating cell, centered at the origin, which is passed to the base primitive distance function [S3, unofficial].

**Data Structures:**
*   The method operates on standard floating-point vectors [G].

**Steps:**
1.  **Modulo Operation:** Compute the remainder of the input coordinates divided by the cell size. In GLSL, `mod(p, c)` returns values in the range $[0, c)$ [S3, unofficial].
2.  **Centering:** Subtract half the cell size from the result to center the coordinate within the cell in the range $[-0.5c, 0.5c)$ [S3, unofficial][S4, unofficial]. This aligns the periodic cell with symmetric distance functions centered at the origin [S3, unofficial].
3.  **Evaluation:** Pass the transformed point $q$ to the base primitive distance function (e.g., `cube`, `sphere`) [S1, unofficial][S3, unofficial].

**Formulas:**
For a cell size $c$ (scalar or vector):
$$ q = \text{mod}(p, c) - 0.5 \cdot c $$
For a period of 1 in the x and z planes (common in 2D tiling):
$$ p'_x = \text{mod}(p_x, 1) - 0.5 $$
$$ p'_z = \text{mod}(p_z, 1) - 0.5 $$
Every symbol: $p$ is the input point, $c$ is the cell size/period, $q$ is the transformed point, $\text{mod}$ is the modulo operator.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def domain_repetition(p, c):
    """
    Maps point p into the fundamental repeating cell of size c, centered at origin.
    p and c are sequences of floats (e.g., lists or arrays of length 3).
    Python's % operator implements the modulo operation for floats.
    """
    q = [p[i] % c[i] - 0.5 * c[i] for i in range(len(p))]
    return q

def repeated_primitive(p, c, primitive_func):
    """
    Evaluates a primitive at infinite repetitions of p.
    primitive_func is a callable that takes a point and returns a distance.
    """
    q = domain_repetition(p, c)
    return primitive_func(q)
```

**Parameters:**
*   `c`: Cell size. Not given in the sources.
*   `primitive_func`: The base signed distance function (SDF) for the shape to be repeated [S1, unofficial][S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Singularities:** If the function values at the boundaries of the cell do not match (e.g., $f(0) \neq f(c)$), singularities or discontinuities are created at the boundaries [S2, unofficial]. This is particularly problematic for functions like $f(x)=x$ [S2, unofficial].
*   **Raymarching Artifacts:** Distorting the distance field via domain repetition can cause artifacts in raymarching [S1, unofficial]. A mitigation is to step shorter in the raymarching function than the distance field returns [S1, unofficial].
*   **Sphere Tracing Specificity:** This method relies on the property of Sphere Tracing that it finds the intersection based solely on the distance to the nearest instance, ignoring the ray direction [S3, unofficial].

## Subtopics

### [Space Repetition](1677-space-repetition.md)
Repeats a primitive across space by mapping input position into a periodic cell using modulo arithmetic. Creates hard, periodic boundaries via modulo arithmetic, allowing infinite instances without increasing geometric complexity. It is often described as "cheating" because it allows repeating objects "for free" without explicitly instantiating them [G].

### [Polar Modulo](3358-polar-modulo.md)
Repeats a 2D pattern around the origin by applying modulo arithmetic to the angular coordinate rather than Cartesian coordinates, enabling radial symmetry. Unlike Space Repetition which tiles in linear space, Polar Modulo creates concentric or angular sectors.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Infinite tiling without increasing geometric complexity; simple implementation; works with any SDF [S3, unofficial].
*   **Limitations:** Creates discontinuities at boundaries if the base function is not periodic [S2, unofficial]; artifacts in raymarching if step size is not adjusted [S1, unofficial]; not suitable for non-SDF rendering methods that rely on explicit geometry [S3, unofficial].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Domain Repetition is a technique widely used in raymarching and signed distance field (SDF) rendering [S1, unofficial][S3, unofficial]. It is described as a "domain operation" that creates infinite repetition by mapping input coordinates into a fundamental repeating cell [S3, unofficial]. The technique is often attributed to iq (Inigo Quilez) in the context of SDF articles [S3, unofficial]. It is also related to the concept of periodization in wavelet theory, where functions are defined on a torus to construct decomposition and reconstruction operators [S2, unofficial].

## Sources
[S1] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S2] Multiresolution representation and compression of surfaces and volumes, https://doi.org/10.3929/ethz-a-004086690, fetched 2026-10-26 (unofficial)
[S3] [SphereTracing:領域操作関数]ハニカム構造, https://qiita.com/keim_at_si/items/856f995418192118bedc, fetched 2026-10-26 (unofficial)
[S4] Ray Marching and Signed Distance Functions — GLSL in the..., https://www.mysimulator.uk/content/articles/ray-marching-sdf.html, fetched 2026-10-29 (unofficial)
