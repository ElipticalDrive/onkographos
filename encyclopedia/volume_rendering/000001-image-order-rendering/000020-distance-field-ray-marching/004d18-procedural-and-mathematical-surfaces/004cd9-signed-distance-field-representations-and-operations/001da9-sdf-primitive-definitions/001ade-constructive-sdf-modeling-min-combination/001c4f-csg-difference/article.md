# CSG Difference
Also called: SDF Difference, Subtraction of SDFs, CSG Subtraction
## Overview
The CSG Difference operation subtracts one implicit shape from another, resulting in a volume that is solid where the second function is solid, except where the first function is solid [S1, unofficial]. It serves as the fundamental boolean subtraction operator for Signed Distance Fields (SDFs) [S2, unofficial]. Unlike [Object Combination Operators](1801-object-combination-operators.md) which may offer union or intersection, or [Smooth SDF Composition](2685-smooth-sdf-composition.md) which provides continuous blending, the standard CSG Difference produces a sharp boundary defined by the maximum of the negated first distance and the second distance [S2, unofficial].
## How it works
### Inputs and Outputs
- **Inputs**: Two scalar SDF values, $d_A(p)$ and $d_B(p)$, evaluated at a point $p$ in 3D space. $d_A$ is the subtrahend (the shape to be removed) and $d_B$ is the minuend (the target shape) [S2, unofficial].
- **Output**: A new scalar SDF value, $d_{diff}(p)$, representing the distance to the surface of the subtracted volume [S1, unofficial].

### Data Structures
The operation is strictly point-wise and requires no persistent data structures beyond the scalar inputs and output [G].

### Steps and Formula
1. Evaluate the distance to the surface of the first shape (subtrahend) at point $p$: $d_A(p)$ [G].
2. Evaluate the distance to the surface of the second shape (minuend) at point $p$: $d_B(p)$ [G].
3. Negate the distance of the first shape: $-d_A(p)$ [G]. This inversion flips the inside/outside relationship, effectively turning the solid region of $A$ into a void region relative to the subtraction logic [G].
4. Compute the maximum of the negated first distance and the second distance:
   $$d_{diff}(p) = \max(-d_A(p), d_B(p))$$
   This matches the scalar sample notation $S(p) = \max(S_b(p), -S_a(p))$ and the vector sample notation $V(p) = \max(V_b(p), -V_a(p))$ [S1, unofficial]. The operation carves shape 1 out of shape 2 [S2, unofficial].

### Parameters
- No additional parameters are required for the standard sharp difference [G].

### Edge Cases and Pitfalls
- **Precision**: Near the boundary where $-d_A(p) \approx d_B(p)$, floating-point precision errors can cause artifacts; ensure epsilon thresholds in downstream ray marching are consistent [G].
- **Degenerate Input**: If $d_A$ and $d_B$ are identical, the result is zero everywhere, representing complete subtraction [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def csg_difference(d_a: float, d_b: float) -> float:
    """
    Computes the CSG difference of two SDF values.
    d_a: Distance to the shape being subtracted.
    d_b: Distance to the shape being carved.
    Returns: Distance to the resulting boolean difference.
    """
    return max(-d_a, d_b)
```

## Subtopics

### [Smooth Subtraction](1840-smooth-subtraction.md)
Smooth Subtraction provides a smooth approximation of the boolean subtraction operation (A minus B) for two signed distance fields, controlled by a blending parameter $k$. It blends the subtraction of one shape from another to approximate the CSG difference. Choose this when you need rounded edges or filleted cuts rather than sharp boolean intersections.

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Not given in the sources.
- **Limitations**: Not given in the sources.
- **When to use**: Not given in the sources.
- **When not to use**: Not given in the sources.
## Background
Constructive Solid Geometry (CSG) is a modeling technique that constructs complex 3D models by combining simple primitive shapes using boolean operations [G]. The specific formula $\max(-d_1, d_2)$ is a standard result in SDF algebra, derived from the properties of distance fields under boolean operations [S2, unofficial].
## Sources
[S1] https://github.com/swiftcoder/isosurface, https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
[S2] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
