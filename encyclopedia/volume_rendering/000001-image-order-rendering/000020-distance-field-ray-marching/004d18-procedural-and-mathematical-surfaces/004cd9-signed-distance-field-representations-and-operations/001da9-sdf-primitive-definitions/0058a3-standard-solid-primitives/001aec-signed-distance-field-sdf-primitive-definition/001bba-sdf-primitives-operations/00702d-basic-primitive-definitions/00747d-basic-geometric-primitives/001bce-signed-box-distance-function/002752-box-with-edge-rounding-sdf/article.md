# Box with Edge Rounding SDF
Also called: Box with Edge Rounding, Rounded Box Distance Function, Rounded Box SDF, SDF Primitive: Box with Edge Rounding, sdBoxRounded

## Overview
Computes the signed distance to a box with rounded edges, defined by half-extents $b$ and edge radius $e$ [S1, unofficial]. It differs from the [Signed Box Distance Function](1092-signed-box-distance-function.md) by replacing sharp corners with spherical fillets [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Query point $p \in \mathbb{R}^3$, box half-extents $b \in \mathbb{R}^3$, rounding radius $e \in \mathbb{R}$.
- Output: Signed distance $d$ (and object identifier $1$ in some implementations) [S2, unofficial].

**Data Structures:**
- $p$: `vec3` (float x, y, z).
- $b$: `vec3` (float x, y, z), representing half-width, half-height, half-depth.
- $e$: `float`, the radius of the rounding.

**Steps:**
1. Compute the absolute coordinates of the point relative to the box center minus the half-extents: $q = |p| - b$.
2. Clamp negative components to zero to isolate the region outside the box faces: $q_{pos} = \max(q, 0.0)$.
3. Compute the Euclidean length of the resulting vector: $d_{raw} = \|q_{pos}\|$.
4. Subtract the rounding radius: $d = d_{raw} - e$.
5. Return the distance and object identifier [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sd_rounded_box(p: Vec3, b: Vec3, e: float) -> float:
    # Step 1: Absolute coordinates minus half-extents
    q = abs(p) - b
    # Step 2: Clamp negative components to zero
    q_pos = max(q, 0.0)
    # Step 3: Compute Euclidean length
    d_raw = length(q_pos)
    # Step 4: Subtract rounding radius
    d = d_raw - e
    # Note: Sources provide this unsigned outer-shell formula; signed interior handling requires standard box SDF logic [G].
    return d
```

**Parameters:**
- $e$ (or $r$): Rounding radius. Typical values depend on $b$. $e$ should be $< \min(b_x, b_y, b_z)$.

**Edge Cases:**
- $e = 0$: Reduces to the [Signed Box Distance Function](1092-signed-box-distance-function.md) [G].
- $e \ge \min(b_x, b_y, b_z)$: The box corners overlap, degenerating the shape into a capsule or sphere [G].
- Precision: Near boundaries where face distance transitions to edge/corner distance, the function is $C^1$ continuous, but numerical precision issues can arise if $e$ is very small relative to floating-point epsilon [G].

## Subtopics

### Rounded Box2D SDF
Computes the signed distance to a 2D rounded rectangle using the formula $\text{box2d}(p, b - r) - r$ [S3, unofficial]. It is used for 2D implicit modeling [S3, unofficial].

### Unsigned Rounded Box SDF
Computes the unsigned distance from a point to an axis-aligned box with rounded corners using $d = \|\max(|p| - b, 0)\| - r$ [S4, unofficial]. It returns negative values if the point is inside the rounded box [S4, unofficial].

## Operating characteristics
- Time Complexity: $O(1)$ [G].
- Memory Complexity: $O(1)$ [G].
- Performance: Extremely fast for real-time ray marching due to fixed arithmetic operations and a single square root [G].
- Strengths: Smooth geometry, continuous normals, simple parameterization [G].
- Limitations: Cannot represent sharp features; rounding radius limits aspect ratio [G].

## Background
The function is a standard primitive in procedural geometry and ray marching, implemented in various GLSL and Rust SDF libraries [S2, unofficial][S3, unofficial][S4, unofficial].

## Sources
[S1] erbenpeter/sdf, https://github.com/erbenpeter/sdf, fetched 2026-10-26 (unofficial)
[S2] 5 – Raymarching: Floor + Rounded Box, http://www.geeks3d.com/20130524/building-worlds-with-distance-functions-in-glsl-raymarching-glslhacker-tutorial-opengl/5/, fetched 2026-10-26 (unofficial)
[S3] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
[S4] marklundin/glsl-sdf-primitives, https://github.com/marklundin/glsl-sdf-primitives, fetched 2026-10-26 (unofficial)
