# Rectangle Signed Distance Function

Also called: 2D Rectangle SDF, sdRect

## Overview
Computes the exact Euclidean distance from a query point to the boundary of an axis-aligned rectangle centered at the origin in 2D space [S1, unofficial]. It differs from its siblings by operating strictly in 2D and returning a signed distance that is positive outside, negative inside, and zero on the boundary [G].

## How it works
**Inputs:**
- $p$: Query point in 2D space [S1, unofficial].
- $hsize$: Half-extents of the axis-aligned rectangle centered at the origin [S1, unofficial].

**Outputs:**
- $d$: Signed distance. Positive outside, negative inside, zero on boundary [G].

**Data Structures:**
- Vectors $p$ and $hsize$ are 2-component floating-point vectors [S1, unofficial].

**Steps:**
1. Calculate the displacement vector $dv$ from the rectangle's boundary to the query point:
   $$dv = |p| - hsize$$
   where $|p|$ is the component-wise absolute value of $p$ [S1, unofficial].
2. Calculate the distance to the exterior (or zero if inside):
   $$outside = \|\max(dv, 0)\|$$
   where $\max(dv, 0)$ applies the maximum operator component-wise, and $\|\cdot\|$ is the Euclidean norm [S1, unofficial].
3. Calculate the distance to the interior (or zero if outside):
   $$inside = \min(\max(dv_x, dv_y), 0)$$
   [S1, unofficial].
4. Return the sum:
   $$d = outside + inside$$
   [S1, unofficial].

**Parameters:**
- Typical values: Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision issues may arise if $p$ is very close to the boundary and floating-point errors cause sign flips [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sdRect(p_x, p_y, hsize_x, hsize_y):
    dv_x = abs(p_x) - hsize_x
    dv_y = abs(p_y) - hsize_y
    outside_dist = math.sqrt(max(dv_x, 0.0) ** 2 + max(dv_y, 0.0) ** 2)
    inside_dist = min(max(dv_x, dv_y), 0.0)
    return outside_dist + inside_dist
```

## Subtopics

### Cube Signed Distance Function
A 3D extension of the rectangle SDF for a cube centered at the origin with side length 2.0 (half-extents of 1.0) [S2, unofficial]. It follows the same logic: $d = \|\max(d, 0)\| + \min(\max(d_x, d_y, d_z), 0)$ where $d = |p| - 1.0$ [S2, unofficial].

### Box Frame SDF
A primitive SDF representing a hollow box frame [S3, unofficial]. It is defined by dimensions $(x, y, z)$ and a thickness parameter [S3, unofficial]. In the source implementation, it is identified by `op_id 5` and stored in an `SdfOpSpecificBlock` where `vec4s[0]` holds dimensions and `floats[0]` holds thickness [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ constant time. Requires a few arithmetic operations, a square root, and comparisons [G].
- **Memory Complexity:** $O(1)$ auxiliary space [G].
- **Strengths:** Exact distance calculation; no approximation errors; efficient for ray marching in 2D [G].
- **Limitations:** Limited to axis-aligned rectangles. For rotated rectangles, the [Oriented Box2D SDF](4370-oriented-box2d-sdf.md) is required [G].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] erbenpeter/sdf, https://github.com/erbenpeter/sdf, fetched 2026-10-26 (unofficial)
[S2] markpmlim/RaymarchingAndSDF, https://github.com/markpmlim/RaymarchingAndSDF, fetched 2026-10-27 (unofficial)
[S3] holger-kibur/sdf, https://github.com/holger-kibur/sdf, fetched 2026-10-27 (unofficial)
