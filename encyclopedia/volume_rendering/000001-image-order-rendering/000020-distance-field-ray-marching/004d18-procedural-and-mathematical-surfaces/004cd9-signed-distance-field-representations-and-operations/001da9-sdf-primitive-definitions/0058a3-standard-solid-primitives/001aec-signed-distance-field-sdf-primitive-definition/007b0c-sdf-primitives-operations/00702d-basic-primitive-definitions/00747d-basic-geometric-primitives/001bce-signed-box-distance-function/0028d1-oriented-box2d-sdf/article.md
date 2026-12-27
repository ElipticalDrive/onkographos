# Oriented Box2D SDF
Also called: Rotated Box2D SDF

## Overview
Computes the signed Euclidean distance from a 2D point to a line segment of arbitrary length and thickness, effectively representing a 2D box with rounded corners oriented along the segment axis [S1, unofficial]. It differs from the [Unsigned Box Distance Function](3750-unsigned-box-distance-function.md) by providing signed output and from the [Signed Box Distance Function](1092-signed-box-distance-function.md) by operating in 2D with a specific segment-based orientation rather than a general 3D box.

## How it works
**Inputs:**
- Point $p$ (2D vector)
- Segment endpoints $a, b$ (2D vectors)
- Full thickness $th$ (scalar, width perpendicular to segment $[a, b]$) [S1, unofficial]

**Outputs:**
- Signed distance $d$ (scalar)

**Data Structures:**
- 2D vectors with `x` and `y` components. No complex packing required [G].

**Steps:**
1. Calculate segment length $l = \|b - a\|$ [S1, unofficial].
2. **Edge Case:** If $l \le 10^{-6}$, the segment is degenerate [S1, unofficial]. Return the distance to a circle centered at $a$ with radius $th \cdot 0.5$: $\|p - a\| - th \cdot 0.5$ [S1, unofficial].
3. Calculate unit direction $\mathbf{dir} = (b - a) / l$ [S1, unofficial].
4. Calculate relative vector $\mathbf{q} = p - (a + b) \cdot 0.5$ [S1, unofficial].
5. Rotate $\mathbf{q}$ into the local frame aligned with $\mathbf{dir}$:
   $$local.x = \mathbf{dir}.x \cdot q.x + \mathbf{dir}.y \cdot q.y$$
   $$local.y = -\mathbf{dir}.y \cdot q.x + \mathbf{dir}.x \cdot q.y$$ [S1, unofficial]
6. Calculate half-extents $h = (l \cdot 0.5, th \cdot 0.5)$ [S1, unofficial].
7. Return the standard 2D axis-aligned box SDF evaluated at $\mathbf{local}$ with half-extents $h$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def oriented_box2d_sdf(p, a, b, th):
    # Step 1: Segment length
    diff_x = b[0] - a[0]
    diff_y = b[1] - a[1]
    l = math.hypot(diff_x, diff_y)
    
    # Step 2: Degenerate case
    if l <= 1e-6:
        return math.hypot(p[0] - a[0], p[1] - a[1]) - (th * 0.5)
    
    # Step 3: Unit direction
    dir_x = diff_x / l
    dir_y = diff_y / l
    
    # Step 4: Relative vector from segment center
    center_x = (a[0] + b[0]) * 0.5
    center_y = (a[1] + b[1]) * 0.5
    q_x = p[0] - center_x
    q_y = p[1] - center_y
    
    # Step 5: Rotate into local frame
    local_x = dir_x * q_x + dir_y * q_y
    local_y = -dir_y * q_x + dir_x * q_y
    
    # Step 6: Half extents
    h_x = l * 0.5
    h_y = th * 0.5
    
    # Step 7: Standard 2D box SDF [G]
    dx = abs(local_x) - h_x
    dy = abs(local_y) - h_y
    outside = math.hypot(max(dx, 0.0), max(dy, 0.0))
    inside = min(max(dx, dy), 0.0)
    
    return outside + inside
```

**Parameters:**
- `th`: Full thickness perpendicular to the segment. Must be non-negative [S1, unofficial].
- `1e-6`: Threshold for degenerate segment detection [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Degenerate Segment:** If $a \approx b$, the direction vector is undefined. The method falls back to a circle distance [S1, unofficial].
- **Precision:** Division by small $l$ causes instability. The threshold $10^{-6}$ prevents division by zero [S1, unofficial].
- **Zero Thickness:** If $th = 0$, the shape collapses to a line segment. The function still computes distance to the segment spine [G].

## Subtopics

### Deformed Box Signed Distance Function
A variant representing a glass panel with variable thickness and surface perturbations [S2]. It constructs an SDF by deforming an axis-aligned box SDF using elevation profiles $f$ and $g$ for the front and back faces [S2]. The thickness $t(\mathbf{x})$ is defined as $t + f(\mathbf{x}_x, \mathbf{x}_y)$ for $\mathbf{x}_z > 0$ and $t + g(\mathbf{x}_x, \mathbf{x}_y)$ otherwise, where $f$ and $g$ are differentiable functions (e.g., procedural noise or grayscale images) [S2]. This allows modeling hand-blown glass with bubbles and surface irregularities [S2]. However, replacing $t$ with $t(\mathbf{x})$ in the standard box SDF definition creates a discontinuity around $x_z = 0$ and inaccurate distance evaluation near the center plane [S2].

## Operating characteristics
- **Time Complexity:** $O(1)$. Constant number of arithmetic operations [G].
- **Memory Complexity:** $O(1)$. No auxiliary data structures [G].
- **Strengths:** Efficient primitive for 2D ray marching; handles arbitrary orientation and thickness; robust to degenerate inputs [S1, unofficial].
- **Limitations:** Only applicable in 2D; assumes uniform thickness along the segment; not suitable for complex 3D box orientations directly [G].
- **When to use:** When rendering 2D shapes with rounded corners defined by a central spine or segment [S1, unofficial].
- **When not to use:** For 3D boxes or non-uniform thickness profiles [G].

## Background
The Oriented Box2D SDF is documented in the `sdf-math-rs` repository [S1, unofficial]. The specific handling of degenerate segments as circles is a practical implementation detail from [S1, unofficial].

## Sources
[S1] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
[S2] Parabolic Sphere Tracing of Signed Distance Fields for Old Glass Modelling and Rendering, https://doi.org/10.1109/tvcg.2025.3613853, fetched 2026-11-05
