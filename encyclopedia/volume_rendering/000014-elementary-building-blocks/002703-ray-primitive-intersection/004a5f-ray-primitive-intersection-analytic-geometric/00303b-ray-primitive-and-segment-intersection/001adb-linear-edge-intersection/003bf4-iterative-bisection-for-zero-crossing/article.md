# Iterative Bisection for Zero-Crossing

Also called: Bisection Zero-Crossing, Zero Crossing Approximation

## Overview
This method finds the point where a Signed Distance Function (SDF) assumes the isovalue $c=0$ along an edge exhibiting a material change, reduced to finding a value $t \in [0,1]$ representing the relative intersection point [S1]. It distinguishes itself from [Linear Edge Intersection](868-linear-edge-intersection.md) by using iterative numerical approximation rather than analytic linear interpolation to handle non-linear SDF variations [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Two grid vertices with known world positions and SDF values $d_1, d_2$. The edge is valid only if one vertex is solid ($d \le c$) and the other is air ($d > c$), indicating a material change [S1].
*   **Output:** A scalar $t \in [0,1]$ representing the relative intersection point [S1].

**Data Structures:**
No complex structures are required. The algorithm operates on scalar values and simple interval bounds [G].

**Parameters:**
*   Maximum iterations: $N_{max} = 8$ [S1].
*   Sub-interval size threshold: $\epsilon_{size} = 10^{-6}$ [S1].
*   Density value bias: $\epsilon_{val} = 10^{-2}$ [S1].

**Steps:**
1.  Identify edges with material change (one solid, one air) [S1].
2.  Initialize the search interval $[t_{min}, t_{max}] = [0, 1]$ [G].
3.  Loop for $i$ from 1 to $N_{max}$:
    a. Calculate midpoint: $t_{mid} = (t_{min} + t_{max}) / 2$ [G].
    b. Sample the SDF at the corresponding world position to get $d_{mid}$ [S1].
    c. Check for termination conditions: if $|d_{mid} - c| \le \epsilon_{val}$ or $(t_{max} - t_{min}) \le \epsilon_{size}$, return $t_{mid}$ [S1].
    d. Determine the new sub-interval: if $d_{mid}$ and $d_1$ are on the same side of $c$, set $t_{min} = t_{mid}$, else set $t_{max} = t_{mid}$ [G].
4.  If the loop completes without early termination, return the last calculated $t_{mid}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def iterative_bisection_zero_crossing(v1_pos, v2_pos, v1_sdf, v2_sdf, isovalue=0.0):
    # Check for material change
    is_v1_solid = v1_sdf <= isovalue
    is_v2_solid = v2_sdf <= isovalue
    if is_v1_solid == is_v2_solid:
        return None  # No zero crossing on this edge

    t_min = 0.0
    t_max = 1.0
    t_mid = 0.5
    max_iter = 8
    size_thresh = 1e-6
    val_thresh = 1e-2

    for _ in range(max_iter):
        # [G] Linear interpolation of position is standard for sampling location
        mid_pos = v1_pos + t_mid * (v2_pos - v1_pos)
        mid_sdf = SDF(mid_pos)  # [G] Evaluates the SDF at the given world position

        if abs(mid_sdf - isovalue) <= val_thresh:
            return t_mid
        if (t_max - t_min) <= size_thresh:
            return t_mid

        mid_diff = mid_sdf - isovalue
        v1_diff = v1_sdf - isovalue
        if (mid_diff > 0 and v1_diff > 0) or (mid_diff < 0 and v1_diff < 0):
            t_min = t_mid
        else:
            t_max = t_mid
        t_mid = (t_min + t_max) / 2
    return t_mid
```

**Edge Cases and Pitfalls:**
*   **Multiple Crossings:** The method assumes only one material change per edge. If the grid resolution is insufficient to capture smaller details, multiple zero-crossings on a single edge will be lost, and only the first or dominant one is found [S1].
*   **Precision:** Rounding errors in floating-point arithmetic may prevent the function from ever reaching exactly zero, necessitating the bias threshold [S1].

## Subtopics

### Adaptive Zero-Crossing Sampling
A variant used in ray-marching contexts rather than grid-edge extraction [S2]. It identifies the first zero-crossing along a camera ray by placing 1024 dense samples between near and far limits [S2]. If found, it refines the region with 24 sparse samples before the crossing, 48 dense samples around the crossing, and 8 sparse samples after [S2]. If no crossing is found, it places 80 uniform samples [S2].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per edge, as the iteration count is fixed at 8 [S1]. Each step requires one SDF evaluation [G].
*   **Memory Complexity:** $O(1)$ [G].
*   **Performance:** The method converges slowly compared to Newton-Raphson but is robust and guaranteed to converge for continuous functions [G].
*   **Strengths:** Robustness; handles non-linear SDFs better than linear interpolation [S1].
*   **Limitations:** Slower convergence; requires SDF sampling; loses sub-grid detail if resolution is low [S1].
*   **When to use:** When the SDF is not analytically differentiable or when robustness against non-linearities is prioritized over speed [G].
*   **When not to use:** When high-frequency details are expected but grid resolution is low, as multiple crossings will be missed [S1].

## Background
The method relies on the bisection method (binary search), described in literature as one of the most effective methods for finding real zeros of continuous functions [S1]. The specific safeguards (8 iterations, $10^{-6}$ size threshold, $10^{-2}$ value bias) were introduced to allow early termination due to the slow convergence of the bisection method and rounding errors from internal number representation [S1].

## Sources
[S1] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S2] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28
