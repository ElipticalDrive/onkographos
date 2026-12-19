# Transparent-opaque Boundary Shader


## Overview
The transparent-opaque boundary shader combines the logic of the boundary shader and the transparent boundary shader into a single shader, allowing different thresholds for opaque and transparent boundaries [S1]. It solves the problem of defining distinct visual boundaries for different material densities within a single rendering pass, enabling the user to control the visibility of internal structures versus outer surfaces simultaneously [G]. It differs from the standard boundary shader by supporting two independent threshold values rather than one [S1].

## How it works
**Inputs and Outputs:**
*   Input: Volume data (3D grid of scalar values), ray origin, ray direction, opaque threshold ($T_{opaque}$), transparent threshold ($T_{transparent}$) [G].
*   Output: Pixel color and opacity [G].

**Data Structures:**
*   Thresholds: Two scalar values, $T_{opaque}$ and $T_{transparent}$ [S1].

**Steps:**
1.  Trace the ray through the volume data at a fixed step size [G].
2.  Check the volume value at the current sample point against $T_{opaque}$ and $T_{transparent}$ [G].
3.  If the value exceeds $T_{opaque}$, treat this as the opaque boundary. Interpolate the exact position where the value equals $T_{opaque}$ using the last lower measured value [S1].
4.  If the value exceeds $T_{transparent}$ but not $T_{opaque}$, treat this as the transparent boundary. Interpolate the exact position where the value equals $T_{transparent}$ using the last lower measured value [S1].
5.  Illuminate the pixel based on the interpolated position, the precomputed volume normal at that point, and lighting settings [S1].
6.  Combine the results from the opaque and transparent boundary detections into a single pixel color [G].

**Parameters:**
*   Opaque threshold ($T_{opaque}$): Threshold for opaque boundary detection [S1].
*   Transparent threshold ($T_{transparent}$): Threshold for transparent boundary detection [S1].

**Edge Cases and Pitfalls:**
*   Precision issues may arise if the volume values are close to the thresholds, requiring careful interpolation [G].
*   If $T_{opaque} \le T_{transparent}$, the opaque boundary will always be detected first or simultaneously, potentially overriding the transparent boundary [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def transparent_opaque_boundary_shader(ray_origin, ray_direction, volume_data, T_opaque, T_transparent, step_size, max_t):
    t = 0.0
    # Initialize previous values to be below thresholds to prevent division by zero on the first step
    prev_val_opaque = T_opaque - 1.0
    prev_val_transparent = T_transparent - 1.0
    hit_opaque = False
    hit_transparent = False
    pos_opaque = None
    pos_transparent = None

    while t < max_t:
        pos = ray_origin + ray_direction * t
        val = sample_volume(volume_data, pos)

        if not hit_opaque and val >= T_opaque:
            t_hit = t - step_size * (val - T_opaque) / (val - prev_val_opaque)
            pos_opaque = ray_origin + ray_direction * t_hit
            hit_opaque = True

        if not hit_transparent and val >= T_transparent:
            t_hit = t - step_size * (val - T_transparent) / (val - prev_val_transparent)
            pos_transparent = ray_origin + ray_direction * t_hit
            hit_transparent = True

        prev_val_opaque = val
        prev_val_transparent = val
        t += step_size

    col_opaque = (0.0, 0.0, 0.0, 0.0)
    col_transparent = (0.0, 0.0, 0.0, 0.0)

    if hit_opaque:
        n_opaque = compute_normal(volume_data, pos_opaque)
        col_opaque = apply_lighting(pos_opaque, n_opaque)

    if hit_transparent:
        n_transparent = compute_normal(volume_data, pos_transparent)
        col_transparent = apply_lighting(pos_transparent, n_transparent)

    alpha = col_opaque[3] + col_transparent[3] * (1.0 - col_opaque[3])
    final_color = (
        col_opaque[0] + col_transparent[0] * (1.0 - col_opaque[3]),
        col_opaque[1] + col_transparent[1] * (1.0 - col_opaque[3]),
        col_opaque[2] + col_transparent[2] * (1.0 - col_opaque[3]),
        alpha
    )
    return final_color

def sample_volume(data, pos):
    return data[int(pos.x), int(pos.y), int(pos.z)]

def compute_normal(data, pos):
    dx = data[int(pos.x)+1, int(pos.y), int(pos.z)] - data[int(pos.x)-1, int(pos.y), int(pos.z)]
    dy = data[int(pos.x), int(pos.y)+1, int(pos.z)] - data[int(pos.x), int(pos.y)-1, int(pos.z)]
    dz = data[int(pos.x), int(pos.y), int(pos.z)+1] - data[int(pos.x), int(pos.y), int(pos.z)-1]
    return (dx, dy, dz)

def apply_lighting(pos, normal):
    return (0.8, 0.8, 0.8, 1.0)
```

## Subtopics

### [Shaded Surface Display (SSD)](21962-shaded-surface-display-ssd.md)
Shaded Surface Display (SSD) is a surface rendering technique that creates a 3D visual illustration of CT volumetric data from any desired perspective, providing a sensation of three-dimensionality superior to other volume rendering techniques. It differs from direct volume rendering by discarding internal data and rendering only the surface, relying on gray-scale shading rather than color assignment based on tissue classification.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Allows simultaneous visualization of opaque and transparent boundaries with different thresholds [S1].
*   **Limitations:** The specific method for combining the opaque and transparent boundary results is not detailed in the sources [S1].
*   **When to use:** When distinct visual boundaries for different material densities are needed in a single pass [S1].
*   **When not to use:** When a single threshold is sufficient or when the combination of opaque and transparent boundaries is not required [S1].

## Background
The transparent-opaque boundary shader is part of a family of shaders that includes the boundary shader, transparent boundary shader, cross-section shader, maximum shader, and cloud shader [S1]. The boundary shader, which it extends, traces the ray until its value exceeds a user-defined threshold, interpolates the exact threshold position, and illuminates the pixel based on position, precomputed volume normal, and lighting settings [S1].

## Sources
[S1] Volume Rendering in Architecture: Overlapping and combining 3d voxel volume data with 3d building models, https://doi.org/10.52842/conf.ecaade.2012.1.719, fetched 2026-10-26
