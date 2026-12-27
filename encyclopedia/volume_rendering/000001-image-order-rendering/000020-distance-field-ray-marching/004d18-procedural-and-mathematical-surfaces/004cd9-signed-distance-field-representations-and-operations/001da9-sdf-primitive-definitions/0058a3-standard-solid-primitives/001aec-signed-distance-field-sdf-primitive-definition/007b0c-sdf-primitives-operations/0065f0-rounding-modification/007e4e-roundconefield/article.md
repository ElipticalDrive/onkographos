# RoundConeField
Also called: Convex Hull of Two Spheres SDF, Round Cone SDF, Rounded Cone SDF

## Overview
RoundConeField computes the exact signed distance to a cone with rounded edges, defined by a base radius $r_1$, a top radius $r_2$, and a height $h$ [S1, S2, unofficial]. It is mathematically equivalent to the convex hull of two spheres [S2, unofficial]. Unlike approximate unions or smoothed blends, this method provides an exact signed distance field (SDF) with gradients pointing along the direction to the nearest feature [S2, unofficial]. It is chosen when geometric precision and smooth, feature-aligned normals are required for ray marching or mesh extraction, avoiding the junction swelling artifacts common in binary polynomial smooth unions [S2, unofficial].

## How it works
**Inputs:**
- Point $p = (x, y, z)$ in local space.
- Base radius $r_1$.
- Top radius $r_2$.
- Height $h$.

**Outputs:**
- Signed distance $d$.

**Data Structures:**
- No persistent data structures. The computation is stateless and evaluates per point [G].
- Evaluation precision: Computed in `f64` (double precision) and rounded once to `f32` (single precision) to ensure batching independence [S2, unofficial].

**Steps:**
1. **Coordinate Transformation:** Compute the 2D radial distance in the $xy$-plane and preserve the $z$-coordinate as the axial coordinate [S1, unofficial].
   $$ q_x = \sqrt{x^2 + y^2}, \quad q_z = z $$
2. **Cone Geometry Parameters:** Compute the slope components of the cone's side profile [S1, unofficial].
   $$ b = \frac{r_1 - r_2}{h} $$
   $$ a = \sqrt{1 - b^2} $$
3. **Projection and Distances:** Compute the projection of $q$ onto the cone's side normal vector and the distances to the base and top sphere centers [S1, unofficial].
   $$ k = -q_x b + q_z a $$
   $$ c_1 = \sqrt{q_x^2 + q_z^2} - r_1 $$
   $$ c_2 = \sqrt{q_x^2 + (q_z - h)^2} - r_2 $$
   $$ c_3 = q_x a + q_z b - r_1 $$
4. **Distance Calculation:** The signed distance is determined by which region the point falls into, based on the projection $k$ [S1, unofficial]:
   $$ d = \begin{cases} c_1 & \text{if } k < 0 \\ c_2 & \text{if } k > a \cdot h \\ c_3 & \text{otherwise} \end{cases} $$
   - $k < 0$: The point is "behind" the base plane relative to the cone's slope; distance is to the base sphere.
   - $k > a \cdot h$: The point is "above" the top plane relative to the cone's slope; distance is to the top sphere.
   - Otherwise: The point is in the side region; distance is to the conical surface.
5. **Gradient Calculation:** Gradients point along the direction to the nearest feature [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def round_cone_field(p, r1, r2, h):
    x, y, z = p
    qx = math.sqrt(x*x + y*y)
    qz = z
    b = (r1 - r2) / h
    a = math.sqrt(1 - b * b)
    k = -qx * b + qz * a
    c1 = math.sqrt(qx*qx + qz*qz) - r1
    c2 = math.sqrt(qx*qx + (qz - h)*(qz - h)) - r2
    c3 = qx * a + qz * b - r1
    if k < 0:
        d = c1
    elif k > a * h:
        d = c2
    else:
        d = c3
    return d
```

**Edge Cases and Pitfalls:**
- **Degenerate Spheres:** If one of the spheres is contained within the other or has radius 0, the field handles this degenerate case by effectively treating the larger sphere as the dominant feature [S2, unofficial].
- **Precision:** Evaluation must be performed in `f64` and rounded to `f32` only at the end to ensure consistent results across different batch sizes or hardware [S2, unofficial].
- **Interval Calculation:** For bounding box checks, intervals are sound due to convexity and the 1-Lipschitz bound. The maximum distance in a box is at a corner, and the minimum is at least the center value minus the half-diagonal, or the segment-box distance minus the larger radius. These intervals are widened outward by an explicit `f64` margin, scaled by the side region's conditioning as the cone nears containment [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per point. The calculation involves a constant number of arithmetic operations and square roots [G].
- **Memory Complexity:** $O(1)$. No auxiliary data structures are required [G].
- **Strengths:** Exact signed distance; smooth gradients; no junction artifacts; handles degenerate cases.
- **Limitations:** Only applicable to cones with circular bases and tops. Cannot represent non-circular or tapered features with varying cross-sections other than linear interpolation between two circles [G].
- **When to use:** When exact SDFs are required for cones, especially in ray marching or implicit modeling where normal accuracy is critical [G].

## Background
The RoundConeField is based on the mathematical property that a round cone is the convex hull of two spheres [S2, unofficial]. The region classification method is attributed to Quilez [S2, unofficial]. The implementation details, including precision handling and interval calculation for bounding boxes, were documented in the `exedra` Rust library's pull request adding capsule and round-cone fields [S2, unofficial].

## Sources
[S1] Show HN: 3D Meshes of Signed Distance Functions in Python, https://github.com/fogleman/sdf, fetched 2026-11-02 (unofficial)
[S2] Add capsule and round-cone fields with an N-ary smooth union, https://github.com/forest-rs/exedra/pull/95, fetched 2026-11-03 (unofficial)
