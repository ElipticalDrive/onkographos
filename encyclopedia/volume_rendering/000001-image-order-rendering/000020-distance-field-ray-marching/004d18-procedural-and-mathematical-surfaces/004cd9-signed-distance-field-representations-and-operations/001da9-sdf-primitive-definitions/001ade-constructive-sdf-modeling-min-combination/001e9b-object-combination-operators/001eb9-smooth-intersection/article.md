# Smooth Intersection

Also called: Round Intersection, S-Intersection, Smooth SDF Operations

## Overview
Smooth Intersection is a constructive SDF operator that blends the overlap of two shapes to produce rounded edges, serving as a smooth approximation of the boolean CSG intersection [S1, unofficial][S2, unofficial][S3, unofficial]. It interpolates the distance field between two inputs within a blending radius $k$ (also denoted $r$) [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Inputs: Two signed distance values $a$ and $b$, and a scalar blending parameter $k$ (also denoted $r$) [S1, unofficial][S2, unofficial][S3, unofficial].
- Output: A single scalar signed distance value [S1, unofficial][S2, unofficial].

**Data Structures:**
- Not given in the sources.

**Numbered Steps and Formulas:**
Two formulations are provided in the sources [S1, unofficial][S2, unofficial][S3, unofficial].
1. **Polynomial Blend Formulation** [S1, unofficial][S2, unofficial]:
   - Calculate $h = \text{clamp}(0.5 - 0.5 \cdot \frac{b - a}{k}, 0.0, 1.0)$ [S1, unofficial][S2, unofficial].
   - Calculate the blended distance: $d = \text{mix}(b, a, h) + k \cdot h \cdot (1.0 - h)$ [S1, unofficial][S2, unofficial].
   - Return $d$.
   - Where $\text{mix}(x, y, t) = x \cdot (1 - t) + y \cdot t$ [S1, unofficial][S2, unofficial].
2. **Conditional Geometric Formulation** [S3, unofficial]:
   - Calculate $m = \max(a, b)$.
   - If $-a < k$ AND $-b < k$:
     - Calculate $f = \max(m, -(k - \sqrt{(k+a)^2 + (k+b)^2}))$ [S3, unofficial].
     - Return $f$.
   - Otherwise:
     - Return $m$.

**Parameters:**
- $k$ (or $r$): The blending radius or smoothness parameter [S1, unofficial][S2, unofficial]. Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
- A critical constraint for all operators in this family is Lipschitz continuity [S1, unofficial][S2, unofficial]. If the gradients of the two input SDFs are off by more than 30 degrees, or if the surfaces are parallel and close to each other, the Lipschitz condition may no longer hold, causing ray marching artifacts [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def smooth_intersection(a: float, b: float, k: float) -> float:
    """
    Computes a smooth intersection of two SDF values a and b with blending radius k [S1, unofficial][S2, unofficial].
    """
    # Guard for degenerate radius [G]
    if k <= 0:
        return max(a, b)
    
    # Calculate blend factor h
    h = 0.5 - 0.5 * ((b - a) / k)
    if h < 0.0:
        h = 0.0
    elif h > 1.0:
        h = 1.0
        
    # Mix the distances: mix(b, a, h) = b*(1-h) + a*h
    mixed_dist = b * (1.0 - h) + a * h
    
    # Add quadratic correction term
    correction = k * h * (1.0 - h)
    
    return mixed_dist + correction
```

## Subtopics

### Smooth Intersection (Point Record)
Performs a smooth intersection on two point records, interpolating material properties based on the blend factor [S4, unofficial]. It extends the scalar smooth intersection to a struct containing distance, position, and material attributes [S4, unofficial]. It is chosen when rendering multi-material scenes where smooth boolean operations are required and material attributes must transition smoothly across the boundary [S4, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] skmhrk1209/Sphere-Tracing-PyTorch3D, https://github.com/skmhrk1209/Sphere-Tracing-PyTorch3D, fetched 2026-10-26 (unofficial)
[S3] tdhooper/glsl-marching-cubes, https://github.com/tdhooper/glsl-marching-cubes, fetched 2026-10-26 (unofficial)
[S4] nschaievitch/sdf-editor, https://github.com/nschaievitch/sdf-editor, fetched 2026-10-26 (unofficial)
[S5] JamesRicher/TerminalSignedDistanceFieldRenderer, https://github.com/JamesRicher/TerminalSignedDistanceFieldRenderer, fetched 2026-10-27 (unofficial)
[S6] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
