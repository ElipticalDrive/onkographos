# Spherical Harmonics Raycaster (Shell Density)

Also called: SH Shell Volume Rendering, Shell Density Raycasting

## Overview
A volumetric raycasting method that renders a shell-shaped density field defined by spherical harmonics (specifically $Y_{l3,m0}$), using additive color accumulation, normalization, and saturation-based early termination [S1, unofficial]. It differs from [Volumetric Rendering with Spherical Harmonics](4962-volumetric-rendering-with-spherical-harmonics.md) by restricting the density function to a specific harmonic degree and using a binary shell thickness model rather than continuous density gradients [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position (`camPos`), ray direction (`rayDirection`), ray start distance (`startT`), ray end distance (`endT`), step size (`stepSize`), shell thickness (`thickness`), saturation threshold (`saturationThreshold`) [S1, unofficial].
*   **Outputs:** Final color (`finalColor`), a `float4` with normalized RGB and alpha=1.0 [S1, unofficial].

**Data Structures:**
*   `finalColor`: `float4` (R, G, B, A) [S1, unofficial].
*   `location`: `float3` representing the current ray position [S1, unofficial].
*   `current_t`: `float` representing the current distance along the ray [S1, unofficial].
*   `isSaturated`: `bool` flag for early termination [S1, unofficial].

**Spherical Harmonics Definitions:**
The density field is based on the spherical harmonic $Y_{l3,m0}$ [S1, unofficial]. The general form for $Y_{l,0}$ depends on the polar angle $\theta$ [S1, unofficial]. The specific functions are [S1, unofficial]:

$$ Y_{l1,m0}(\theta) = \frac{1}{2} \sqrt{\frac{3}{\pi}} \cos(\theta) $$

$$ Y_{l2,m0}(\theta) = \frac{1}{4} \sqrt{\frac{5}{\pi}} (3\cos^2(\theta) - 1) $$

$$ Y_{l3,m0}(\theta) = \frac{1}{4} \sqrt{\frac{7}{\pi}} (5\cos^3(\theta) - 3\cos(\theta)) $$

**Parameters:**
*   `thickness`: `float`, default `0.4f` [S1, unofficial].
*   `saturationThreshold`: `int`, default `0` [S1, unofficial].

**Algorithm Steps:**
1. Initialize `finalColor` to `(0, 0, 0, 0)` [S1, unofficial].
2. Initialize `location` to `camPos + startT * rayDirection` [S1, unofficial].
3. Initialize `current_t` to `startT` [S1, unofficial].
4. Initialize `isSaturated` to `false` [S1, unofficial].
5. Loop while `current_t < endT` and `!isSaturated`: update `location` by adding `stepSize * rayDirection`, increment `current_t` by `stepSize` [S1, unofficial].
6. If `isInside(extent, location)`: transform `location` to spherical coordinates, compute `density = densityFunc(coords)`, compute `color = colorFunc(density)`, add to `finalColor += color`, check saturation [S1, unofficial].
7. Check saturation: `isSaturated = finalColor.r() > saturationThreshold || finalColor.g() > saturationThreshold || finalColor.b() > saturationThreshold`, where `saturationThreshold = 0` [S1, unofficial].
8. Normalize `finalColor`: `normalizer = max(1.0f, max(R, max(G, B)))`, `finalColor /= normalizer`, set alpha to `1.0f` [S1, unofficial].
9. Return `finalColor` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def spherical_harmonic_l3_m0(theta):
    """Computes Y_l3_m0(theta) = (1/4) * sqrt(7/pi) * (5*cos^3(theta) - 3*cos(theta)) [S1, unofficial]."""
    cos_theta = math.cos(theta)
    return 0.25 * math.sqrt(7.0 / math.pi) * (5.0 * cos_theta**3 - 3.0 * cos_theta)

def density_func(val, r, thickness):
    """Computes density based on the shell condition [S1, unofficial]."""
    if abs(2.0 * abs(val) - r) < thickness:
        # Evidence: Returns 1 if val < 0, -1 if val >= 0, 0 otherwise
        return 1.0 if val < 0 else -1.0
    return 0.0

def color_func(density):
    """Returns color based on density sign [S1, unofficial]."""
    if density > 0:
        return (0.0, 0.0, 1.0, 1.0)
    elif density < 0:
        return (1.0, 1.0, 0.0, 1.0)
    return (0.0, 0.0, 0.0, 1.0)

def is_inside_extent(extent_min, extent_max, location):
    """Standard axis-aligned bounding box containment check [G]."""
    return (extent_min[0] <= location[0] <= extent_max[0] and
            extent_min[1] <= location[1] <= extent_max[1] and
            extent_min[2] <= location[2] <= extent_max[2])

def raycast(cam_pos, ray_dir, start_t, end_t, step_size, thickness, saturation_threshold, extent_min, extent_max):
    """Renders the SH Shell Volume [S1, unofficial]."""
    final_color = [0.0, 0.0, 0.0, 0.0]
    location = [
        cam_pos[0] + start_t * ray_dir[0],
        cam_pos[1] + start_t * ray_dir[1],
        cam_pos[2] + start_t * ray_dir[2]
    ]
    current_t = start_t
    is_saturated = False

    while current_t < end_t and not is_saturated:
        location = [
            location[0] + step_size * ray_dir[0],
            location[1] + step_size * ray_dir[1],
            location[2] + step_size * ray_dir[2]
        ]
        current_t += step_size

        if is_inside_extent(extent_min, extent_max, location):
            r = math.sqrt(location[0]**2 + location[1]**2 + location[2]**2)
            if r == 0.0:
                continue
            theta = math.acos(max(-1.0, min(1.0, location[2] / r)))
            phi = math.atan2(location[1], location[0])

            val = spherical_harmonic_l3_m0(theta)
            density = density_func(val, r, thickness)
            color = color_func(density)

            final_color[0] += color[0]
            final_color[1] += color[1]
            final_color[2] += color[2]

            if (final_color[0] > saturation_threshold or
                final_color[1] > saturation_threshold or
                final_color[2] > saturation_threshold):
                is_saturated = True

    normalizer = max(1.0, max(final_color[0], max(final_color[1], final_color[2])))
    final_color[0] /= normalizer
    final_color[1] /= normalizer
    final_color[2] /= normalizer
    final_color[3] = 1.0

    return final_color
```

**Edge Cases and Pitfalls:**
*   **Camera Inside Sphere:** If the camera is inside the sphere and the ray intersects the sphere boundary at `t1 > 0` but `t0 <= 0`, the raymarch should start at `t=0.0` instead of `t0` [S1, unofficial].
*   **Zero Radius:** If `r=0` (camera at origin), `acos` is undefined [G].
*   **Precision:** Floating point precision in `acos` and `atan2` can affect the shell boundary detection [G].
*   **Saturation Threshold:** With `saturationThreshold = 0`, any positive RGB accumulation triggers early termination immediately [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** Not given in the sources. [G]
*   **Scaling:** Not given in the sources. [G]
*   **Strengths and Limitations:** Not given in the sources. [G]
*   **When to Use/Not:** Not given in the sources. [G]

## Background
This method is derived from the `VolumetricRayCasting-GL` repository by Balázs Banto [S1, unofficial]. It is part of a broader set of techniques for volumetric rendering using spherical harmonics [S1, unofficial]. The specific use of $Y_{l3,m0}$ for shell density is a specialized application within this framework [S1, unofficial].

## Sources
[S1] balazsbanto/VolumetricRayCasting-GL, https://github.com/balazsbanto/VolumetricRayCasting-GL, fetched 2026-10-26 (unofficial)
