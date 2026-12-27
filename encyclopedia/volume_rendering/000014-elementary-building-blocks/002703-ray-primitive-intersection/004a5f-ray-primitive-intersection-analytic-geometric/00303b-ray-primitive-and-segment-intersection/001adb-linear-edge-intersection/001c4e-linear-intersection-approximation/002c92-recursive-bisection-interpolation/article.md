# Recursive Bisection Interpolation

Also called: Midpoint Refinement, Surface Shifting

## Overview
Recursive Bisection Interpolation refines the position of an isosurface intersection on a grid edge by recursively bisecting the edge until the midpoint crosses the isovalue, thereby reducing geometric holes between different Levels of Detail (LODs) [S1, unofficial]. It remedies holes between two LODs by ensuring triangle vertices do not shift up or down when changing LOD, which prevents physical movement of objects sitting on the terrain [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Edge endpoints $a$ and $b$ (3D coordinates), their scalar field values $value_a$ and $value_b$, the target isovalue $iso$, a boolean flag `surface_shift` to enable the method, and a reference to the volume grid for sampling [S1, unofficial].
*   **Output:** The precise 3D coordinate $p$ of the intersection point on the edge [S1, S2, unofficial].

**Data Structures:**
The method operates on scalar values and vector coordinates passed recursively, requiring no complex data structures beyond the volume grid for sampling [G].

**Steps:**
1.  If `surface_shift` is disabled, fall back to standard linear interpolation [S1, unofficial].
2.  Compute the geometric midpoint $c = \frac{a + b}{2}$ [S1, unofficial].
3.  Sample the scalar field value at the midpoint, $value_c$ [S1, unofficial].
4.  Check if the isovalue lies in the left half $[a, c]$ by evaluating $(value_a - iso)(value_c - iso) < 0$ [S1, unofficial].
    *   If true, recurse on the half-edge $[a, c]$ with values $value_a$ and $value_c$ [S1, unofficial].
5.  Else, check if the isovalue lies in the right half $[b, c]$ by evaluating $(value_b - iso)(value_c - iso) < 0$ [S1, unofficial].
    *   If true, recurse on the half-edge $[b, c]$ with values $value_b$ and $value_c$ [S1, unofficial].
6.  If neither condition is met, return the standard linear interpolation result for the current edge $[a, b]$ [S1, unofficial].

**Formulas:**
*   Midpoint: $c = \frac{a + b}{2}$ [S1, unofficial]
*   Crossing Check: $(value_a - iso)(value_c - iso) < 0$ [S1, unofficial]
*   Linear Interpolation (Fallback): $p = a + \frac{iso - value_a}{value_b - value_a}(b - a)$ [S1, unofficial]

**Parameters:**
*   `surface_shift` (int/bool): A flag (0 or 1) to enable recursive bisection interpolation instead of standard linear interpolation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Base Case / Max Depth:** The recursion requires a termination condition, such as a maximum depth or a tolerance threshold, to prevent infinite loops when the midpoint value equals the isovalue exactly due to precision issues [G].
*   **Non-monotonic Fields:** If the scalar field is not monotonic along the edge, the bisection method may converge to a local intersection rather than the global one, or fail to find a crossing if the midpoint lands on a local extremum [G]. The method assumes a single crossing or that the linear fallback is acceptable [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def recursive_bisection_interpolation(a, b, value_a, value_b, iso, surface_shift, grid, max_depth=10, tol=1e-6):
    # If disabled, use standard linear interpolation
    if not surface_shift:
        return linear_interpolation(a, b, value_a, value_b, iso)

    # Base case to prevent infinite recursion or handle flat regions
    if max_depth <= 0 or abs(value_a - value_b) < tol:
        return linear_interpolation(a, b, value_a, value_b, iso)

    # Compute midpoint
    c = (a + b) / 2.0

    # Sample value at midpoint from volume grid [G]
    value_c = sample_volume(c, grid)

    # Handle exact midpoint match to avoid falling through to linear interpolation
    if abs(value_c - iso) < tol:
        return c

    # Check if isovalue is in the left half [a, c]
    if (value_a - iso) * (value_c - iso) < 0:
        return recursive_bisection_interpolation(a, c, value_a, value_c, iso, surface_shift, grid, max_depth - 1, tol)

    # Check if isovalue is in the right half [b, c]
    if (value_b - iso) * (value_c - iso) < 0:
        return recursive_bisection_interpolation(b, c, value_b, value_c, iso, surface_shift, grid, max_depth - 1, tol)

    # Fallback to linear interpolation if midpoint doesn't cross
    return linear_interpolation(a, b, value_a, value_b, iso)

def linear_interpolation(a, b, value_a, value_b, iso):
    # Standard linear interpolation formula
    if abs(value_b - value_a) < 1e-9:
        return (a + b) / 2.0
    t = (iso - value_a) / (value_b - value_a)
    return a + t * (b - a)

def sample_volume(point, grid):
    # Sample scalar field at point from the volume grid [G]
    # Assumes a 3D array `grid` is accessible or passed as context
    return grid[int(point.x)][int(point.y)][int(point.z)]
```

## Subtopics

### [Extended Time Lag for Parallel Boundaries](5675-extended-time-lag-for-parallel-boundaries.md)
A geometric constraint technique used during hierarchical isosurface extraction to prevent refinement dependencies and topological artifacts at the interfaces of adjacent sub-blocks. It extends the standard time lag method by enforcing a local inclusion check against block boundaries, ensuring that edge contractions do not create geometric inconsistencies between neighbors. Unlike the original time lag which applies globally, this extension specifically targets the borders of current sub-blocks to maintain consistency in parallel or partitioned rendering environments.

## Operating characteristics
*   **Strengths:** Eliminates holes between LODs and prevents terrain shifting when changing resolution [S2, unofficial].
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Used to reduce geometric holes between different LODs and prevent terrain/object shifting when changing resolution [S1, S2, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Recursive Bisection Interpolation, also known as Surface Shifting, was introduced in the context of the Transvoxel algorithm to address the issue of geometric holes and vertex shifting between different Levels of Detail in isosurface extraction [S2, unofficial]. It was implemented in various OpenGL-based marching cubes/tetrahedra frameworks to improve the visual quality of dynamic volume rendering [S1, unofficial].

## Sources
[S1] AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, https://github.com/AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, fetched 2026-10-27 (unofficial)
[S2] Transvoxel, http://users.csc.calpoly.edu/~zwood/teaching/csc572/final17/tcdahl/index.html, fetched 2026-10-28 (unofficial)
