# Finite Repetition
Also called: Bounded Tiling, Finite Domain Repetition, Limited Repetition

## Overview
Finite Repetition creates a bounded, tiled instance of a base Signed Distance Function (SDF) within a specified limit $\mathbf{l}$ along each axis, preventing the infinite periodicity found in standard tiling operators [S1, S2, unofficial]. Unlike [Infinite Repetition via Dual Offset](14771-infinite-repetition-via-dual-offset.md) or standard infinite tiling, this method clamps the replication count to a finite range, making it suitable for rendering localized clusters of objects without artifacts at infinity [S1, S2, unofficial].

## How it works
**Inputs:** Query point $\mathbf{p} \in \mathbb{R}^3$, period vector $\mathbf{c} \in \mathbb{R}^3$ defining cell dimensions, and limit vector $\mathbf{l} \in \mathbb{R}^3$ defining the maximum replication count per axis [S2, unofficial].
**Outputs:** Transformed position $\mathbf{p}'$ mapped to the nearest valid cell within $[-\mathbf{l}, \mathbf{l}]$ [S2, unofficial].
**Data Structures:** Vectors $\mathbf{p}, \mathbf{c}, \mathbf{l}$ are 3-component floating-point vectors [G].
**Steps:**
1. Divide $\mathbf{p}$ by $\mathbf{c}$ and round to the nearest integer to find the raw cell index [S1, S2, unofficial].
2. Clamp the cell index to the finite limits: $\mathbf{q} = \text{clamp}(\text{round}(\mathbf{p}/\mathbf{c}), -\mathbf{l}, \mathbf{l})$ [S2, unofficial].
3. Map the point back to the local coordinate system of the clamped cell: $\mathbf{p}' = \mathbf{p} - \mathbf{c} \cdot \mathbf{q}$ [S2, unofficial].
4. Evaluate the base SDF at $\mathbf{p}'$: $d = d_{\text{base}}(\mathbf{p}')$ [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def repeat_finite(p: Vec3, c: Vec3, l: Vec3) -> Vec3:
    """Maps p to the nearest cell within bounds [-l, l] with period c."""
    q_raw = (p / c).round()
    q = q_raw.clamp(-l, l)
    p_prime = p - c * q
    return p_prime
```
**Parameters:** $\mathbf{c}$ must be non-zero to avoid division by zero [G]. $\mathbf{l}$ must be non-negative; if $\mathbf{l} = \mathbf{0}$, all points are clamped to the origin cell [G].
**Edge Cases:**
*   **Zero Period:** Division by zero in $\mathbf{p}/\mathbf{c}$ if any component of $\mathbf{c}$ is $0$ [G].
*   **Boundary Precision:** Rounding errors near half-integer boundaries of cells may cause jitter if $\mathbf{p}$ is extremely close to a cell boundary [G].
*   **Limit Exceedance:** Points outside the limit $\mathbf{l}$ are mapped to the boundary cell (index $\pm \mathbf{l}$), not discarded [S2, unofficial].

## Subtopics

### [Infinite Repetition via Dual Offset](14771-infinite-repetition-via-dual-offset.md)
Creates a perfect, interlocking hexagonal honeycomb pattern by combining two offset rectangular repetition grids. It is computationally more expensive than skew-based approaches but allows different shape functions or properties per column. Choose it when seamless interlocking hexagonal tiling is required without boundary artifacts.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per query, involving basic arithmetic operations (division, rounding, clamping, subtraction) [G].
*   **Memory Complexity:** $O(1)$, requiring no auxiliary data structures [G].
*   **Measured Performance and Scaling:** Not given in the sources.
*   **Strengths:** Efficiently renders bounded clusters and avoids infinite recursion or memory issues associated with infinite tiling [G].
*   **Limitations:** Creates sharp discontinuities in the derivative of the SDF at the boundaries of the limit $\mathbf{l}$, which may affect ray marching convergence or shading smoothness at the edges of the tiled region [G].
*   **When to use:** When a localized, finite number of repeated objects is needed [G].
*   **When not to use:** When infinite periodicity is required (use [Infinite Repetition via Dual Offset](14771-infinite-repetition-via-dual-offset.md) or standard infinite tiling) or when seamless interlocking patterns are needed without boundary artifacts [G].

## Background
Not given in the sources.

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
