# Optimized Ray-Box Distance for Parallel Projections

Also called: Distance Computation for Entry and Exit Points, Parallel Projection Ray-Box Distance

## Overview
This method computes the distance along a ray direction between entry and exit points on an axis-aligned bounding box for parallel projection volume rendering [S1, unofficial]. It replaces the standard Euclidean distance formula with case-specific arithmetic shortcuts that exploit parallel ray geometry and octree level scaling [S1, unofficial].

## How it works
**Inputs:**
- Ray direction vector $\vec{r} = (r_x, r_y, r_z)$ [S1, unofficial].
- Bounding box defined by minimum corner $min = (min_x, min_y, min_z)$ and maximum corner $max = (max_x, max_y, max_z)$ [S1, unofficial].
- Entry point $a = (a_x, a_y, a_z)$ and exit point $b = (b_x, b_y, b_z)$ on the box surface [S1, unofficial].
- Octree level $i$ of the node [S1, unofficial].
- Precomputed intersection length $d_0$ of the ray with the entire dataset's bounding box [S1, unofficial].

**Outputs:**
- Distance $d$ along the ray from $a$ to $b$ [S1, unofficial].

**Data Structures:**
- Direction cosines $\cos \alpha, \cos \beta, \cos \gamma$ representing the cosines of the angles between the ray and the X, Y, and Z axes respectively [S1, unofficial].

**Steps:**
1. Compute direction cosines from the normalized ray direction [S1, unofficial].
2. Detect if the ray passes through opposite faces or adjacent faces sharing a common edge [S1, unofficial].
3. Calculate distance using the appropriate formula [S1, unofficial].

**Formulas:**
- Opposite faces: $d_i = d_0 / (i + 1)$ [S1, unofficial].
- Adjacent faces (edge parallel to X): $d = (b_x - a_x) \cos \alpha$ [S1, unofficial].
- Adjacent faces (edge parallel to Y): $d = (b_y - a_y) \cos \beta$ [S1, unofficial].
- Adjacent faces (edge parallel to Z): $d = (b_z - a_z) \cos \gamma$ [S1, unofficial].

**Pseudocode:**
```python
def optimized_ray_box_distance(a, b, min_corner, max_corner, i, d0, ray_dir):
    # Step 1: Compute direction cosines
    mag = (ray_dir[0]**2 + ray_dir[1]**2 + ray_dir[2]**2)**0.5
    if mag == 0:
        return 0.0 # Guard against zero-length ray [G]
    cos_alpha = ray_dir[0] / mag
    cos_beta = ray_dir[1] / mag
    cos_gamma = ray_dir[2] / mag

    # Step 2: Detect Case 1 (Opposite Faces)
    a_match_min = sum(1 for k in range(3) if abs(a[k] - min_corner[k]) < 1e-9)
    b_match_max = sum(1 for k in range(3) if abs(b[k] - max_corner[k]) < 1e-9)

    if a_match_min >= 2 and b_match_max >= 2:
        # Case 1: Opposite faces
        return d0 / (i + 1)
    else:
        # Case 2: Adjacent faces sharing an edge
        if abs(a[1] - b[1]) < 1e-9 and abs(a[2] - b[2]) < 1e-9:
            return (b[0] - a[0]) * cos_alpha
        elif abs(a[0] - b[0]) < 1e-9 and abs(a[2] - b[2]) < 1e-9:
            return (b[1] - a[1]) * cos_beta
        elif abs(a[0] - b[0]) < 1e-9 and abs(a[1] - b[1]) < 1e-9:
            return (b[2] - a[2]) * cos_gamma
        else:
            # Fallback not specified in sources [G]
            return 0.0
```

**Parameters:**
- $d_0$: Precomputed intersection length with the root bounding box [S1, unofficial].
- $i$: Octree level index, starting at 0 for the root [S1, unofficial].
- $\cos \alpha, \cos \beta, \cos \gamma$: Direction cosines of the parallel ray [S1, unofficial].

**Edge Cases:**
- Zero ray direction requires a guard to avoid division by zero [G].
- Floating-point equality checks require epsilon tolerance to handle numerical inaccuracies [G].

## Operating characteristics
Time complexity is $O(1)$ per ray-box intersection [S1, unofficial]. It replaces a square root and three subtractions/squarings with simple arithmetic operations [S1, unofficial]. Memory complexity is $O(1)$ additional storage for direction cosines [S1, unofficial]. Strengths include avoiding the computationally expensive Euclidean formula [S1, unofficial]. Limitations include applicability only to parallel projections and the requirement of precomputed $d_0$ and direction cosines [S1, unofficial]. Use this method for interactive volume rendering with parallel projection and octree-based spatial subdivision [S1, unofficial]. Do not use it for perspective projections [S1, unofficial].

## Background
This method was introduced in an octree-based multiresolution approach for volume data sets [S1, unofficial]. It addresses computational bottlenecks in ray-box intersection length calculations during octree traversal [S1, unofficial].

## Sources
[S1] An octree-based multiresolution approach supporting interactive rendering of very large volume data sets, https://escholarship.org/uc/item/44p5z0p4, fetched 2026-10-26 (unofficial)
