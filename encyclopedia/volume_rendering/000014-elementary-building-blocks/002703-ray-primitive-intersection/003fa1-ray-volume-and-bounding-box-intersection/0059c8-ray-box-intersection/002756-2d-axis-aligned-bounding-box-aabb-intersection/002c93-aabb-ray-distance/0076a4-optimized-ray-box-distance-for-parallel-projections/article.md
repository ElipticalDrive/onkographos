# Optimized Ray-Box Distance for Parallel Projections

Also called: Distance Computation for Entry and Exit Points, Parallel Projection Ray-Box Distance

## Overview
This method computes the distance along a ray direction between entry and exit points on an axis-aligned bounding box for parallel projection volume rendering [S1, unofficial]. It replaces the standard Euclidean distance formula with case-specific arithmetic shortcuts that exploit parallel ray geometry and octree level scaling [S1, unofficial].

## How it works
**Inputs:**
- Entry point $a = (a_x, a_y, a_z)$ and exit point $b = (b_x, b_y, b_z)$ on the box surface [S1, unofficial].
- Bounding box corners defined as front-left-lower and rear-right-upper [S1, unofficial].
- Octree level $i$ of the node [S1, unofficial].
- Precomputed intersection length $d_0$ of the ray with the entire dataset's bounding box [S1, unofficial].
- Direction cosines $\cos \alpha, \cos \beta, \cos \gamma$ representing the cosines of the angles between the ray and the X, Y, and Z axes respectively [S1, unofficial].

**Outputs:**
- Distance $d$ along the ray from $a$ to $b$ [S1, unofficial].

**Data Structures:**
- Direction cosines $\cos \alpha, \cos \beta, \cos \gamma$ [S1, unofficial].

**Steps:**
1. Detect if the ray passes through opposite faces or adjacent faces sharing a common edge [S1, unofficial].
2. Calculate distance using the appropriate formula [S1, unofficial].

**Formulas:**
- Opposite faces: $d_i = d_0 / (i + 1)$ [S1, unofficial].
- Adjacent faces (edge parallel to X): $d = (b_x - a_x) \cos \alpha$ [S1, unofficial].
- Adjacent faces (edge parallel to Y): $d = (b_y - a_y) \cos \beta$ [S1, unofficial].
- Adjacent faces (edge parallel to Z): $d = (b_z - a_z) \cos \gamma$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimized_ray_box_distance(a, b, front_left_lower, rear_right_upper, i, d0, cos_alpha, cos_beta, cos_gamma):
    # Step 1: Detect Case 1 (Opposite Faces)
    # Entry point has at least two coordinates equal to front-left-lower corner
    # Exit point has at least two coordinates equal to rear-right-upper corner
    a_match_min = sum(1 for k in range(3) if abs(a[k] - front_left_lower[k]) < 1e-9)
    b_match_max = sum(1 for k in range(3) if abs(b[k] - rear_right_upper[k]) < 1e-9)

    if a_match_min >= 2 and b_match_max >= 2:
        # Case 1: Opposite faces
        return d0 / (i + 1)

    # Step 2: Detect Case 2 (Adjacent faces sharing a common edge)
    # Edge parallel to X-axis: y and z coordinates match
    if abs(a[1] - b[1]) < 1e-9 and abs(a[2] - b[2]) < 1e-9:
        return (b[0] - a[0]) * cos_alpha
    # Edge parallel to Y-axis: x and z coordinates match
    elif abs(a[0] - b[0]) < 1e-9 and abs(a[2] - b[2]) < 1e-9:
        return (b[1] - a[1]) * cos_beta
    # Edge parallel to Z-axis: x and y coordinates match
    elif abs(a[0] - b[0]) < 1e-9 and abs(a[1] - b[1]) < 1e-9:
        return (b[2] - a[2]) * cos_gamma
    else:
        # The source does not specify a fallback for invalid intersections [G]
        raise ValueError("Intersection case not recognized")
```

**Parameters:**
- $d_0$: Precomputed intersection length with the root bounding box [S1, unofficial].
- $i$: Octree level index, starting at 0 for the root [S1, unofficial].
- $\cos \alpha, \cos \beta, \cos \gamma$: Direction cosines of the parallel ray [S1, unofficial].

**Edge Cases:**
- Zero ray direction requires a guard to avoid division by zero [G].
- Floating-point equality checks require epsilon tolerance to handle numerical inaccuracies [G].

## Operating characteristics
The method replaces the computationally expensive Euclidean distance formula with simple arithmetic operations (subtraction, multiplication, division) [S1, unofficial]. It is applicable only to parallel projections and requires precomputed $d_0$ and direction cosines [S1, unofficial]. Use for interactive volume rendering with parallel projection and octree-based spatial subdivision [S1, unofficial]. Do not use for perspective projections [S1, unofficial].

## Background
This method was introduced in an octree-based multiresolution approach for volume data sets [S1, unofficial]. It addresses computational bottlenecks in ray-box intersection length calculations during octree traversal [S1, unofficial].

## Sources
[S1] An octree-based multiresolution approach supporting interactive rendering of very large volume data sets, https://escholarship.org/uc/item/44p5z0p4, fetched 2026-10-26 (unofficial)
