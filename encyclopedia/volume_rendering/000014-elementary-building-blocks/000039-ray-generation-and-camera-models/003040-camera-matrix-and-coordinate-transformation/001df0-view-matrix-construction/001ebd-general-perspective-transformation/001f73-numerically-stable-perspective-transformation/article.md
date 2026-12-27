# Numerically Stable Perspective Transformation

Also called: Eye-offset perspective, Non-origin eye transformation

## Overview
A perspective transformation technique that positions the camera eye away from the world origin to prevent floating-point errors in screen-z values when translating vertices, which otherwise cause ordering inconsistencies during compositing of thousands of closely spaced triangles [S1]. It sets apart from standard perspective (eye at origin) by establishing a geometric basis where the eye is offset, ensuring numerical stability for large-scale volume rendering without resorting to double precision [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Screen-space z coordinate ($z_t$), eye offset parameter ($e_o$), and projection plane depth ($z_t$) [S1].
*   **Outputs:** World-space z coordinate ($z_v$) and world distances between points on a sight line [S1].

**Data Structures:**
Not given in the sources [G].

**Steps:**
1.  **Shift the camera eye position:** Move the eye away from the world origin to establish a new geometric basis [S1]. The eye is located at $(0, 0, e_o - z_t)$ and the projection plane is at $z = -z_t$ [S1].
2.  **Convert coordinates:** Apply the derived numerically stable equations to convert screen-space coordinates to world-space coordinates [S1].
3.  **Subdivide and Interpolate:** Subdivide large nodal regions on the fly and interpolate data to their corners until nodes cover a reasonably small number of pixels [S1]. This avoids color-interpolation inaccuracies produced by hardware Gouraud shading [S1].

**Formulas:**
The relationship between world-z ($z_v$) and screen-z ($z_t$) is defined by the eye offset $e_o$ [S1]. To invert the mapping, solve for $z_v$ [S1]:

$$ z_v = \frac{e_o z_t}{e_o - z_t} $$

The world distance between two points on a sight line is inversely proportional to the cosine of the angle $\theta$ between the sight line and the screen-z axis [S1]:

$$ z_{v2} - z_{v1} = \frac{z_{t2} - z_{t1}}{\cos(\theta)} $$

Where:
*   $z_{v1}, z_{v2}$: World-z coordinates of two points [S1].
*   $z_{t1}, z_{t2}$: Screen-space z-values of the two points [S1].
*   $\theta$: Angle between the sight line and the screen-z axis [S1].

A numerically stable form for the difference in world-z is given by [S1]:

$$ z_{v2} - z_{v1} = \frac{e_o (z_{t2} - z_{t1})}{(e_o - z_{t2})(e_o - z_{t1})} $$

**Parameters:**
*   $e_o$: Eye offset parameter. Not given in the sources [G].
*   $z_t$: Translation depth. Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **Standard Perspective Errors:** Using standard perspective (eye at origin) causes substantial relative floating-point errors in screen-z when vertices are translated far from the origin, leading to ordering inconsistencies during compositing [S1].
*   **Double Precision Rejection:** Double precision is rejected due to unacceptable memory overhead [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def numerically_stable_perspective_transform(z_t, e_o):
    # Convert screen-space z to world-space z using eye-offset perspective [S1]
    if abs(z_t - e_o) < 1e-9:
        raise ValueError("z_t cannot equal e_o to avoid division by zero")
    z_v = (e_o * z_t) / (e_o - z_t)
    return z_v

def world_distance_on_sight_line(z_t1, z_t2, e_o):
    # Calculate the world distance between two points on a sight line [S1]
    if abs(z_t1 - e_o) < 1e-9 or abs(z_t2 - e_o) < 1e-9:
        raise ValueError("z_t values cannot equal e_o")
    numerator = e_o * (z_t2 - z_t1)
    denominator = (e_o - z_t2) * (e_o - z_t1)
    if abs(denominator) < 1e-9:
        raise ValueError("Denominator is zero")
    return numerator / denominator
```

## Subtopics

### Accurate Ray Starting Point
A technique to maintain high precision for the eye position in VR painting by carefully maintaining canvas-to-VR, VR-to-HMD, and HMD-to-eye coordinate transformations, avoiding naive floating-point usage in canvas coordinates which causes snapping and erratic distances [S2, unofficial]. It sets apart from naive approaches by keeping positioning error sufficiently small through local coordinate frames [S2, unofficial]. Choose it when rendering high-resolution VR painting where head position snapping causes extreme discomfort [S2, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [G].
*   **Measured Performance:** On a curvilinear multi-grid, the method was compared on single and multiple processors [S1]. Performance data for specific resolutions and scenes is not provided in the sources [G].
*   **Scaling:** Not given in the sources [G].
*   **Strengths and Limitations:** Prevents floating-point errors in screen-z for large translations without the memory overhead of double precision [S1]. Requires on-the-fly subdivision of nodal regions to avoid color-interpolation inaccuracies [S1].
*   **When to Use:** Use when compositing thousands of closely spaced triangles far from the origin where standard perspective causes ordering inconsistencies [S1].
*   **When Not to Use:** Not given in the sources [G].

## Background
The method addresses issues with standard computer graphics software perspective transformations, which assume the eye is at the origin and cause relative floating-point errors when translating vertices far from the origin [S1]. It was applied to curvilinear multi-grids with single and multiple processors [S1].

## Sources
[S1] Hierarchical and parallelizable direct volume rendering for irregular and multiple grids, https://doi.org/10.1109/visual.1996.567606, fetched 2026-10-24
[S2] CanvoX: High-resolution VR Painting in Large Volumetric Canvas, https://archive.org/details/arxiv-1704.02724, fetched 2026-10-29 (unofficial)
