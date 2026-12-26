# Elongation


## Overview
Elongation is a domain manipulation operator for Signed Distance Functions (SDFs) that modifies the query position vector to stretch or taper a primitive along a specific axis [S1, unofficial]. It solves the problem of creating elongated or tapered geometric shapes from standard primitives without altering the underlying primitive definition [S1, unofficial]. It sets itself apart from siblings like [SDF Rounding](1829-sdf-rounding.md) (which modifies distance values) and [Finite Repetition](2869-finite-repetition.md) (which tiles space) by operating directly on spatial coordinates to scale or shear the shape's extent [S1, unofficial].

## How it works
**Inputs:** A query point $\mathbf{p} \in \mathbb{R}^3$ and a height parameter $h$.
**Outputs:** The signed distance $d$ at the transformed point.

**Data Structures:**
*   $\mathbf{p}$: Input position vector $(p_x, p_y, p_z)$.
*   $\mathbf{q}$: Intermediate transformed position vector $(q_x, q_y, q_z)$.
*   $s, t, m$: Scalar intermediates for elongation and interpolation.

**Steps:**
1.  **Compute Scale Factor:** Calculate $m = h^2 + 0.25$ [S1, unofficial].
2.  **Symmetry Handling:** Take absolute values of $p_x$ and $p_z$, reorder them so $p_x \ge p_z$, and subtract $0.5$ from both [S1, unofficial].
3.  **Transform Position:** Map the modified coordinates to $\mathbf{q}$ using:
    $$ q_x = p_z $$
    $$ q_y = h \cdot p_y - 0.5 \cdot p_x $$
    $$ q_z = h \cdot p_x + 0.5 \cdot p_y $$
    [S1, unofficial].
4.  **Compute Elongation Offset:** Calculate $s = \max(-q_x, 0.0)$ [S1, unofficial].
5.  **Compute Interpolation Factor:** Calculate $t = \text{clamp}((q_y - 0.5 \cdot p_z) / (m + 0.25), 0.0, 1.0)$ [S1, unofficial].
6.  **Evaluate Quadratic Forms:** Compute $a = m(q_x + s)^2 + q_y^2$ and $b = m(q_x + 0.5t)^2 + (q_y - mt)^2$ [S1, unofficial].
7.  **Select Distance Squared:** If $\min(q_y, -q_x m - q_y 0.5) > 0.0$, set $d^2 = 0.0$; otherwise, set $d^2 = \min(a, b)$ [S1, unofficial].
8.  **Final Distance:** Compute $d = \sqrt{(d^2 + q_z^2) / m} \cdot \text{sign}(\max(q_z, -p_y))$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def elongation_sdf(p, h):
    px, py, pz = p[0], p[1], p[2]
    m = h**2 + 0.25
    px, pz = abs(px), abs(pz)
    px, pz = max(px, pz), min(px, pz)
    px, pz = px - 0.5, pz - 0.5
    qx = pz
    qy = h * py - 0.5 * px
    qz = h * px + 0.5 * py
    s = max(-qx, 0.0)
    t = clamp((qy - 0.5 * pz) / (m + 0.25), 0.0, 1.0)
    a = m * (qx + s)**2 + qy**2
    b = m * (qx + 0.5 * t)**2 + (qy - m * t)**2
    cond = min(qy, -qx * m - qy * 0.5) > 0.0
    d_sq = 0.0 if cond else min(a, b)
    d = sqrt((d_sq + qz**2) / m) * sign(max(qz, -py))
    return d
```

**Edge Cases:**
*   Division by zero is avoided since $m \ge 0.25$ for all real $h$ [G].
*   Degenerate input where $h=0$ simplifies the transformation but does not cause numerical instability [G].

## Subtopics

### [End-point Corrector](4063-end-point-corrector.md)
The End-point Corrector addresses radius shrinkage and field variation divergence near skeleton end-points in vector field visualization. It forces an additional sampling position near end-points to increase the correlation between the minima of individual primitives and the global field. Alternatively, it adjusts the start and end points of a streamline to account for line width, either by expanding from the midpoint or by setting fixed bounds.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
