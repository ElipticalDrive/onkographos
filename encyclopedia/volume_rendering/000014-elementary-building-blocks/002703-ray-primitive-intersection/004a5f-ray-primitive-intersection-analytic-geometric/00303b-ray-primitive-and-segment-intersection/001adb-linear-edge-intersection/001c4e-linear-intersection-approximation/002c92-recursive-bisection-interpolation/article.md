# Recursive Bisection Interpolation

Also called: Midpoint Refinement, Surface Shifting

## Overview
Recursive Bisection Interpolation refines the position of an isosurface intersection on a grid edge by recursively bisecting the edge until the midpoint crosses the isovalue, thereby reducing geometric holes between different Levels of Detail (LODs) [S1, S2, unofficial]. It differs from its parent, [Linear Intersection Approximation](1232-linear-intersection-approximation.md), which uses the geometric midpoint regardless of scalar values, by incorporating volume data to ensure the vertex location is consistent with the underlying field, preventing physical movement of objects sitting on the terrain when LOD changes [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Edge endpoints $a$ and $b$ (3D coordinates), their scalar field values $value_a$ and $value_b$, the target isovalue $iso$, and a boolean flag `surface_shift` to enable the method [S1, unofficial].
*   **Output:** The precise 3D coordinate $p$ of the intersection point on the edge [S1, S2, unofficial].

**Data Structures:**
No complex data structures are required; the method operates on scalar values and vector coordinates passed recursively.

**Steps:**
1.  If `surface_shift` is disabled, fall back to standard linear interpolation [S1, unofficial].
2.  Compute the geometric midpoint $c = \frac{a + b}{2}$ [S1, unofficial].
3.  Sample the scalar field value at the midpoint, $value_c$ [S1, unofficial].
4.  Check if the isovalue lies in the left half $[a, c]$ by evaluating $(value_a - iso)(value_c - iso) < 0$ [S1, unofficial].
    *   If true, recurse on the half-edge $[a, c]$ with values $value_a$ and $value_c$ [S1, unofficial].
5.  Else, check if the isovalue lies in the right half $[b, c]$ by evaluating $(value_b - iso)(value_c - iso) < 0$ [S1, unofficial].
    *   If true, recurse on the half-edge $[b, c]$ with values $value_b$ and $value_c$ [S1, unofficial].
6.  If neither condition is met (the midpoint does not cross the isovalue, or the function is monotonic without crossing at the midpoint), return the standard linear interpolation result for the current edge $[a, b]$ [S1, unofficial].

**Formulas:**
*   Midpoint: $c = \frac{a + b}{2}$
*   Crossing Check: $(value_a - iso)(value_c - iso) < 0$
*   Linear Interpolation (Fallback): $p = a + \frac{iso - value_a}{value_b - value_a}(b - a)$ [S1, unofficial]

**Parameters:**
*   `surface_shift` (int/bool): A flag (0 or 1) to enable recursive bisection interpolation instead of standard linear interpolation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** If $value_c$ is extremely close to $iso$, floating-point errors may cause the crossing check to fail incorrectly, leading to a fallback to linear interpolation which might not be precise enough for LOD transitions [S1, S2, unofficial].
*   **Non-monotonic fields:** If the scalar field is not monotonic along the edge, the bisection method may converge to a local intersection rather than the global one, or fail to find a crossing if the midpoint happens to land on a local extremum [G]. The method assumes a single crossing or that the linear fallback is acceptable.
*   **Infinite Recursion:** The method must have a base case or maximum depth to prevent infinite recursion if the midpoint value equals the isovalue exactly due to precision issues [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def recursive_bisection_interpolation(a, b, value_a, value_b, iso, surface_shift):
    # If disabled, use standard linear interpolation
    if not surface_shift:
        return linear_interpolation(a, b, value_a, value_b, iso)

    # Compute midpoint
    c = (a + b) / 2.0
    
    # Sample value at midpoint
    value_c = sample_field(c)
    
    # Check if isovalue is in the left half [a, c]
    if (value_a - iso) * (value_c - iso) < 0:
        return recursive_bisection_interpolation(a, c, value_a, value_c, iso, surface_shift)
    
    # Check if isovalue is in the right half [b, c]
    if (value_b - iso) * (value_c - iso) < 0:
        return recursive_bisection_interpolation(b, c, value_b, value_c, iso, surface_shift)
    
    # Fallback to linear interpolation if midpoint doesn't cross
    return linear_interpolation(a, b, value_a, value_b, iso)

def linear_interpolation(a, b, value_a, value_b, iso):
    # Standard linear interpolation formula
    # Handle division by zero if value_a == value_b
    if value_a == value_b:
        return a # Or midpoint, depending on convention
    t = (iso - value_a) / (value_b - value_a)
    return a + t * (b - a)

def sample_field(point):
    # Implementation depends on the specific volume data structure
    # This is a placeholder for the actual sampling logic
    pass
```

## Subtopics

### [Extended Time Lag for Parallel Boundaries](5675-extended-time-lag-for-parallel-boundaries.md)
A geometric constraint technique used during hierarchical isosurface extraction to prevent refinement dependencies and topological artifacts at the interfaces of adjacent sub-blocks. It extends the standard time lag method by enforcing a local inclusion check against block boundaries, ensuring that edge contractions do not create geometric inconsistencies between neighbors. Unlike the original time lag which applies globally, this extension specifically targets the borders of current sub-blocks to maintain consistency in parallel or partitioned rendering environments.

## Operating characteristics
*   **Time Complexity:** $O(\log(1/\epsilon))$ where $\epsilon$ is the desired precision, as the edge is bisected recursively. In the worst case, it may fall back to linear interpolation, which is $O(1)$.
*   **Memory Complexity:** $O(\log(1/\epsilon))$ stack space for recursion.
*   **Performance:** Slower than linear interpolation due to recursive sampling, but necessary for high-quality LOD transitions [S1, S2, unofficial].
*   **Strengths:** Eliminates holes between LODs and prevents terrain shifting when changing resolution [S2, unofficial].
*   **Limitations:** Requires access to higher-resolution field data for sampling midpoints [S2, unofficial]. May be computationally expensive for large volumes if not optimized.
*   **When to use:** When visual continuity across LOD boundaries is critical, such as in terrain rendering or dynamic isosurface extraction [S1, S2, unofficial].
*   **When not to use:** When performance is paramount and visual artifacts at LOD boundaries are acceptable, or when the scalar field is not available at higher resolutions.

## Background
Recursive Bisection Interpolation, also known as Surface Shifting, was introduced in the context of the Transvoxel algorithm to address the issue of geometric holes and vertex shifting between different Levels of Detail in isosurface extraction [S2, unofficial]. It was implemented in various OpenGL-based marching cubes/tetrahedra frameworks to improve the visual quality of dynamic volume rendering [S1, unofficial].

## Sources
[S1] AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, https://github.com/AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, fetched 2026-10-27 (unofficial)
[S2] Transvoxel, http://users.csc.calpoly.edu/~zwood/teaching/csc572/final17/tcdahl/index.html, fetched 2026-10-28 (unofficial)
