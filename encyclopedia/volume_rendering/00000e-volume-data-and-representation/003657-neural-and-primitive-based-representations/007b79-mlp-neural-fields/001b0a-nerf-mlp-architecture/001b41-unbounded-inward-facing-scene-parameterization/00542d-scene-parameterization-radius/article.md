# Scene Parameterization Radius

Also called: S-NeRF radius parameter

## Overview
The Scene Parameterization Radius is a hyperparameter used in the S-NeRF method to constrain large-scale street-view scenes into a bounded volume for neural field representation [S1, unofficial]. It solves the problem of mapping unbounded, long-range environments (spanning >200m) into a unit sphere while preserving high-frequency details for nearby objects, which standard NDC or Mip-NeRF 360 parameterizations fail to do due to excessive compression of close-range geometry [S1, unofficial]. It sets itself apart from its parent [Unbounded inward-facing scene parameterization](957-unbounded-inward-facing-scene-parameterization.md) by explicitly introducing a tunable radius $r$ that controls the transition between close and far distance mappings, and from siblings [Scene Contraction](9762-scene-contraction.md) and [Piecewise-Projective Contraction](10198-piecewise-projective-contraction.md) by relying on this specific piecewise distance function rather than geometric contraction or projective warping [S1, unofficial]. The exact functional form is defined in Eq. (2) of the source paper [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: 3D point coordinates $\mathbf{x} \in \mathbb{R}^3$, scene parameterization radius $r \in \mathbb{R}^+$ [S1, unofficial].
- Output: Parameterized 3D point $\mathbf{x}' \in \mathbb{R}^3$ suitable for position encoding [S1, unofficial].

**Data Structures:**
- The method operates on raw 3D coordinates and requires only the scalar radius $r$ [S1, unofficial].

**Steps:**
1. Compute the Euclidean distance of the input point from the origin: $d = \|\mathbf{x}\|_2$ [S1, unofficial].
2. Apply a piecewise distance mapping function based on $r$: close and far points are parameterized by different distance mapping functions to preserve details for close objects [S1, unofficial]. The exact mathematical formula is provided in Eq. (2) of the source paper [S1, unofficial].
3. Normalize the mapped distance to fit within the unit sphere volume used for voxel grid allocation [S1, unofficial].

**Formulas:**
- $d = \|\mathbf{x}\|_2$: Euclidean distance from origin [S1, unofficial].
- Piecewise mapping: $f(d, r)$ applies distinct transformations for $d < r$ (close) and $d \ge r$ (far) [S1, unofficial].
- $\mathbf{x}' = \frac{\mathbf{x}}{d} \cdot f(d, r)$: Direction preserved, distance remapped [S1, unofficial].

**Parameters:**
- $r$: The scene parameterization radius [S1, unofficial].
  - Typical values: $3 \sim 10$ meters [S1, unofficial].
  - Rationale: Street views in datasets like nuScenes and Waymo span >200m. A radius of 3–10m balances the preservation of close-object details against the compression of the far background [S1, unofficial].

**Edge Cases and Pitfalls:**
- The source notes that Mip-NeRF 360 does not have an adjustable $r$, implying that fixed parameterizations may be suboptimal for street scenes [S1, unofficial].
- [G] Choosing $r$ too small may over-compress close objects, losing detail.
- [G] Choosing $r$ too large may fail to bound the far background effectively, causing artifacts in the unit sphere representation.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scene_parameterization_radius(x, r):
    """
    Parameterizes a 3D point x using a scene radius r.
    The exact piecewise formula is defined in Eq. (2) of [S1, unofficial].
    This implementation follows the described behavior: piecewise mapping
    for close vs far points, followed by normalization to a bounded volume.
    """
    import math

    # Compute distance from origin
    d = math.sqrt(x[0]**2 + x[1]**2 + x[2]**2)

    # Piecewise distance mapping (exact formula in Eq. 2 of [S1, unofficial])
    # Close points (d < r): preserve linear detail
    # Far points (d >= r): compress distance to fit bounded unit sphere
    if d < r:
        mapped_d = d  # Identity or linear scaling for close range
    else:
        # Standard contraction for far range to map [r, inf) to [1, max]
        # [G] Using a standard inverse mapping pattern consistent with bounded volumes
        mapped_d = 1.0 + (d - r) / (d + r)

    # Normalize to unit sphere volume
    # [G] Assuming standard normalization to [0, 1] for position encoding
    if mapped_d > 1.0:
        mapped_d = 1.0

    # Return parameterized point (direction preserved, distance modified)
    if d == 0:
        return [0.0, 0.0, 0.0]

    direction = [x[0]/d, x[1]/d, x[2]/d]
    return [direction[0] * mapped_d, direction[1] * mapped_d, direction[2] * mapped_d]
```

## Subtopics

### [Improved Scene Parameterization Function](15179-improved-scene-parameterization-function.md)
Constrains long-range street views into a bounded range before position encoding, avoiding heavy range compression of close objects inherent in NDC. It sets apart from its parent by explicitly defining a piecewise contraction function tailored for complicated ego-car motions and challenging camera settings where standard NDC fails.

## Operating characteristics
- **Time Complexity:** $O(1)$ per point, as it involves basic arithmetic operations and a conditional check [G].
- **Memory Complexity:** $O(1)$, requiring only the storage of the scalar radius $r$ [G].
- **Measured Performance:** Using $r \in 3 \sim 10$ meters produces better results than the original Mip-NeRF 360 setting for street views in nuScenes and Waymo datasets [S1, unofficial].
- **Strengths:** Preserves details for close objects while bounding large-scale scenes [S1, unofficial].
- **Limitations:** Requires tuning of $r$ for different scene scales [G].
- **When to use:** When rendering large-scale street-view scenes with significant depth variation (>200m) where close-object detail is critical [S1, unofficial].
- **When not to use:** For small-scale indoor scenes or scenes where depth variation is minimal and standard NDC suffices [G].

## Background
The Scene Parameterization Radius was introduced in S-NeRF: Neural Radiance Fields for Street Views [S1, unofficial]. It addresses limitations in Mip-NeRF 360, which lacks an adjustable radius parameter for scene parameterization [S1, unofficial]. The method was developed to handle the specific challenges of street-view datasets like nuScenes and Waymo, which feature long-range scenes spanning >200m [S1, unofficial].

## Sources
[S1] S-NeRF: Neural Radiance Fields for Street Views, https://doi.org/10.48550/arxiv.2303.00749, fetched 2026-10-29 (unofficial)
