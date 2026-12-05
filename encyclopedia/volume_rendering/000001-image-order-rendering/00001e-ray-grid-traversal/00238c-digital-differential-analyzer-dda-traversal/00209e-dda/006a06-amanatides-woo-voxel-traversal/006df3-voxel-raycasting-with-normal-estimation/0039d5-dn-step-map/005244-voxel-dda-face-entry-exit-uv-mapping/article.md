# Voxel DDA Face Entry/Exit UV Mapping

Also called: Face Entry/Exit UV Mapping

## Overview
This method computes the normalized entry and exit UV coordinates of a ray within a voxel during Digital Differential Analyzer (DDA) traversal, enabling smooth terrain rendering by determining if the ray passes through voxel content or exits [S1, unofficial]. It sets itself apart from standard DDA by integrating geometric UV extraction directly into the traversal step to support surface smoothing logic, rather than merely tracking voxel indices [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Entry mask indicating the face (X, Y, or Z) the ray enters, ray direction, voxel bounds, and intersection point [S1, unofficial]. (Exact input signature is Not given in the sources.)
*   **Output:** Normalized UV coordinates $(u, v)$ representing the position on the voxel face [S1, unofficial].

**Data Structures:**
*   **Entry Mask:** A flag indicating the entry face (X, Y, or Z) [S1, unofficial].
*   **UV Coordinates:** Floating-point values in the range $[0, 1]$ [S1, unofficial].

**Steps:**
1. Check the entry mask to determine which face (X, Y, or Z) the ray enters the voxel [S1, unofficial].
2. If entering from the left or back, set the start UV to the back face and interpolate toward the center [S1, unofficial].
3. If entering from the right or front, set the start UV to the front face and interpolate toward the right/center [S1, unofficial].
4. Ensure all coordinate math uses floating-point types to prevent terrain vertices from failing to connect across voxel edges [S1, unofficial].

**Formulas:**
Not given in the sources. The method relies on mapping the intersection point to $[0, 1]$ and adjusting the interpolation direction based on the entry face and ray direction [S1, unofficial].

**Parameters:**
*   **Precision:** Floating-point types are mandatory [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Integer Division:** Using integer division for UV coordinate calculations causes terrain vertices to fail to connect across voxel edges [S1, unofficial].
*   **Directionality:** The interpolation direction must match the ray's entry direction; otherwise, UVs will not interpolate correctly toward the center [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_face_uv(entry_face, ray_direction, voxel_min, voxel_max, intersection_point):
    # Map intersection point to [0, 1] range on the entry face using floating-point arithmetic [S1, unofficial]
    if entry_face == 'X':
        u = (intersection_point.y - voxel_min.y) / (voxel_max.y - voxel_min.y)
        v = (intersection_point.z - voxel_min.z) / (voxel_max.z - voxel_min.z)
    elif entry_face == 'Y':
        u = (intersection_point.x - voxel_min.x) / (voxel_max.x - voxel_min.x)
        v = (intersection_point.z - voxel_min.z) / (voxel_max.z - voxel_min.z)
    elif entry_face == 'Z':
        u = (intersection_point.x - voxel_min.x) / (voxel_max.x - voxel_min.x)
        v = (intersection_point.y - voxel_min.y) / (voxel_max.y - voxel_min.y)
    else:
        raise ValueError("Unknown entry face")

    # Adjust UV orientation based on entry direction for smoothing [S1, unofficial]
    # If entering from left/back (negative axis), interpolate from back/left face toward center
    # If entering from right/front (positive axis), interpolate from front/right face toward center
    # Note: The exact interpolation formula is not given in the sources [S1, unofficial]
    if entry_face == 'X':
        if ray_direction.x < 0:
            u = 1.0 - u
    elif entry_face == 'Y':
        if ray_direction.y < 0:
            v = 1.0 - v
    elif entry_face == 'Z':
        if ray_direction.z < 0:
            v = 1.0 - v

    return u, v
```

## Subtopics

### [Voxel Entry/Exit UV Calculation for DDA Raymarching](22274-voxel-entry-exit-uv-calculation-for-dda-raymarching.md)
This method computes the normalized entry and exit UV coordinates of a ray within a voxel during Digital Differential Analyzer (DDA) traversal, enabling smooth terrain rendering by determining if the ray passes through voxel content or exits. It sets itself apart from standard DDA by integrating geometric UV extraction directly into the traversal step to support surface smoothing logic, rather than merely tracking voxel indices.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Smooth terrain with voxel DDA raymarching, https://www.youtube.com/watch?v=CxoC0E7inUg, fetched 2026-10-25 (unofficial)
