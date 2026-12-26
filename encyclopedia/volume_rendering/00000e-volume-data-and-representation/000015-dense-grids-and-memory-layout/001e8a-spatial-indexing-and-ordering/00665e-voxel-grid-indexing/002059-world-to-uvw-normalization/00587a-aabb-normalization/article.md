# AABB Normalization
## Overview
AABB Normalization maps continuous 3D world coordinates into a normalized range of $[-1, 1]^3$ based on an Axis-Aligned Bounding Box (AABB) [S1, unofficial]. It builds on [World to UVW Normalization](2229-world-to-uvw-normalization.md) [S1, unofficial].
## How it works
**Inputs:**
- `pts`: A 3D vector of world coordinates $(x, y, z)$ to be normalized.
- `aabb`: An AABB defined by two 3D vectors: `min` (lower bounds) and `max` (upper bounds).

**Outputs:**
- `pts_norm`: A 3D vector in the range $[-1, 1]^3$.

**Data Structures:**
- `aabb`: Typically stored as two `vec3` or `float[3]` arrays. Not given in the sources.

**Steps:**
1. Compute the relative position of the point within the box: $relative = pts - min$ [S1, unofficial].
2. Scale the relative position by the inverse span: $scaled = relative \times \frac{2}{max - min}$ [S1, unofficial].
3. Shift the range to $[-1, 1]$ by subtracting 1: $pts\_norm = scaled - 1$ [S1, unofficial].

**Formula:**
The normalization is performed independently for each axis using the following linear transformation [S1, unofficial]:

$$
pts\_norm = (pts - min) \times \frac{2}{max - min} - 1
$$

Where:
- $pts$ is the input point vector.
- $min$ is the lower bound vector of the AABB [S1, unofficial].
- $max$ is the upper bound vector of the AABB [S1, unofficial].
- The operations are component-wise.

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def normalize_aabb(pts, aabb_min, aabb_max):
    """
    Normalizes world coordinates to [-1, 1] range based on AABB.
    """
    span = [aabb_max[i] - aabb_min[i] for i in range(3)]
    # [G] Guard against division by zero if span is zero
    span = [s if s != 0.0 else 1.0 for s in span]
    return [(2.0 * (pts[i] - aabb_min[i]) / span[i]) - 1.0 for i in range(3)]
```

## Subtopics

### AABB Face Normal Determination
This variant determines the face normal of an AABB cube given a position vector relative to the cube center [S2, unofficial]. It is used in ray-AABB intersection tests to identify which face was hit [S2, unofficial].
- **Definition:** Returns the face normal of an AABB cube given a position vector `v` relative to the cube center [S2, unofficial].
- **Method:** Compute the sign vector `s = sign(v)` and the absolute vector `a = abs(v)` [S2, unofficial]. Determine the dominant axis by comparing absolute components: if $a.z > a.y$, check if $a.z > a.x$; if so, the normal is $(0, 0, s.z)$ [S2, unofficial]. Else if $a.y > a.x$, the normal is $(0, s.y, 0)$ [S2, unofficial]. Otherwise, the normal is $(s.x, 0, 0)$ [S2, unofficial].
- **Implementation:** Often implemented using nested `mix` and `step` functions in GLSL to select the normal component corresponding to the largest absolute coordinate [S2, unofficial].
- **When to use:** When ray-AABB intersection is required and the specific hit face normal is needed for shading or CSG operations [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S2] GitHub - Sondro/SDFEditor: Signed Distance Field CSG Editor, https://github.com/Sondro/SDFEditor, fetched 2026-11-16 (unofficial)
