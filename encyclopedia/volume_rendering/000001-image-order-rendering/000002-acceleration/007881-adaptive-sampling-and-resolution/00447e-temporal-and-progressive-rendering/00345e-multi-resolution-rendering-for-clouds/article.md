# Multi-Resolution Rendering for Clouds
Also called: Low-resolution first rendering for clouds, Progressive resolution cloud rendering

## Overview
Multi-resolution rendering for clouds limits the total number of volume samples by initially rendering the cloud volume at a low resolution to identify regions requiring detailed sampling, then accumulating the final image with higher-resolution passes in those specific areas [S1, unofficial]. This approach distinguishes itself from its siblings by using spatial resolution adaptation to guide sample allocation rather than relying on temporal accumulation or checkerboard patterns [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Volumetric density field $\rho(\mathbf{x})$, camera parameters, target resolution $R_{target}$, low resolution $R_{low}$, coarse step count $N_{coarse}$, fine step count $N_{fine}$, and density threshold $\tau$.
*   **Output:** Final composited image $I_{final}$.

**Data Structures:**
*   **Low-Resolution Buffer ($B_{low}$):** 2D array of size $R_{low} \times R_{low}$ storing RGBA values [G].
*   **High-Resolution Buffer ($B_{high}$):** 2D array of size $R_{target} \times R_{target}$ storing RGBA values [G].
*   **Refinement Mask ($M$):** 2D boolean array of size $R_{target} \times R_{target}$ indicating pixels requiring high-resolution sampling [G].
*   **Accumulation Buffer ($A$):** 2D array of size $R_{target} \times R_{target}$ for the final output [G].

**Steps:**
1.  **Low-Resolution Pass:** Render the cloud volume into $B_{low}$ using a coarse sampling strategy (e.g., fewer samples per ray, larger step sizes) [S1, unofficial].
2.  **Analysis:** Identify regions in $B_{low}$ that contain significant cloud density or high-frequency detail [S1, unofficial].
3.  **High-Resolution Pass:** Render the cloud volume into $B_{high}$, restricting expensive sampling to the regions identified in Step 2 [S1, unofficial].
4.  **Accumulation:** Combine the low-resolution render with the high-resolution passes to produce the final image with fewer overall samples [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def multi_resolution_cloud_rendering(density_field, camera, R_low, R_target, N_coarse, N_fine, threshold):
    # Initialize buffers with zeros to prevent NoneType iteration errors
    B_low = [[0.0, 0.0, 0.0, 0.0] for _ in range(R_low * R_low)]
    B_high = [[0.0, 0.0, 0.0, 0.0] for _ in range(R_target * R_target)]
    M = [[False] * R_target for _ in range(R_target)]
    A = [[0.0, 0.0, 0.0, 0.0] for _ in range(R_target * R_target)]

    # Step 1: Low-resolution pass
    for y in range(R_low):
        for x in range(R_low):
            origin, direction = camera.get_ray(x, y, R_low)
            color, opacity = raymarch(density_field, origin, direction, N_coarse)
            B_low[y * R_low + x] = [color[0], color[1], color[2], opacity]

    # Step 2: Identify regions needing refinement
    for y in range(R_low):
        for x in range(R_low):
            if B_low[y * R_low + x][3] > threshold:
                h_x_start = int(x * R_target / R_low)
                h_y_start = int(y * R_target / R_low)
                h_x_end = int((x + 1) * R_target / R_low)
                h_y_end = int((y + 1) * R_target / R_low)
                for hy in range(h_y_start, h_y_end):
                    for hx in range(h_x_start, h_x_end):
                        M[hy][hx] = True

    # Step 3: High-resolution pass
    for y in range(R_target):
        for x in range(R_target):
            if M[y][x]:
                origin, direction = camera.get_ray(x, y, R_target)
                color, opacity = raymarch(density_field, origin, direction, N_fine)
                B_high[y * R_target + x] = [color[0], color[1], color[2], opacity]

    # Step 4: Accumulation
    for y in range(R_target):
        for x in range(R_target):
            if M[y][x]:
                A[y * R_target + x] = B_high[y * R_target + x]
            else:
                lx = int(x * R_low / R_target)
                ly = int(y * R_low / R_target)
                A[y * R_target + x] = B_low[ly * R_low + lx]

    return A

def raymarch(density_field, origin, direction, steps):
    color = [0.0, 0.0, 0.0]
    opacity = 0.0
    t = 0.0
    dt = 1.0 / steps
    for _ in range(steps):
        pos = [origin[0] + direction[0] * t, origin[1] + direction[1] * t, origin[2] + direction[2] * t]
        density = density_field.sample(pos)
        alpha = 1.0 - math.exp(-density * dt)
        color[0] += (1.0 - opacity) * alpha * density
        color[1] += (1.0 - opacity) * alpha * density
        color[2] += (1.0 - opacity) * alpha * density
        opacity += alpha * (1.0 - opacity)
        t += dt
    return color, opacity
```

**Parameters:**
*   $R_{low}$: Low resolution. Not given in the sources.
*   $R_{target}$: Target resolution. Not given in the sources.
*   $N_{coarse}$: Number of samples per ray in the low-res pass. Not given in the sources.
*   $N_{fine}$: Number of samples per ray in the high-res pass. Not given in the sources.
*   $\tau$: Threshold for determining if a region needs refinement. Not given in the sources.

**Edge Cases and Pitfalls:**
*   Not given in the sources.

## Subtopics

### [Iteratively Increasing Resolution](9448-iteratively-increasing-resolution.md)
Iteratively Increasing Resolution is a rendering strategy that reduces render times by starting from a lower resolution and gradually increasing it to the target resolution. It solves the problem of high computational cost in iterative intersection algorithms (like sphere tracing) by performing coarse passes first and refining only where necessary. It is distinguished from its siblings by its reliance on cone-tracing to guarantee that no surface intersections are skipped when jumping between resolutions.

### [Quarter-Resolution Temporal Upsampling](20378-quarter-resolution-temporal-upsampling.md)
Quarter-Resolution Temporal Upsampling is an optimization technique for real-time volumetric cloud rendering that reduces computational load by rendering to a buffer at one-quarter resolution (1/16th of total pixels) and upscaling to full resolution using temporal reprojection and pixel jittering to maintain visual fidelity. Unlike selective fragment rendering which stalls GPU waves by drawing sparse pixels, this method renders a full quarter-resolution image, utilizing all threads efficiently while avoiding wave stalls. It sets itself apart from standard bilinear upsampling by using jitter and temporal blending to fill missing gaps, preserving detail over 16 frames rather than simply stretching the low-res image.

## Operating characteristics
*   **Time Complexity:** Theoretical complexity is reduced compared to full high-resolution rendering, as high-resolution sampling is only performed in relevant regions. However, the exact complexity depends on the distribution of cloud density and the efficiency of the refinement mask computation. Not given in the sources.
*   **Memory Complexity:** Requires storage for both low-resolution and high-resolution buffers, plus the refinement mask. Not given in the sources.
*   **Measured Performance:** The author of the source material suspected the technique could be "very effective" but did not implement it, so no measured performance data is available [S1, unofficial].
*   **Strengths:** Potential for significant performance gains in scenes with large empty areas or simple cloud structures [G].
*   **Limitations:** Implementation complexity, potential for artifacts at resolution boundaries, and overhead of managing multiple passes [G].
*   **When to Use:** Suitable for offline rendering or high-quality real-time rendering where performance is critical and cloud density is sparse or variable [G].
*   **When Not to Use:** Not suitable for simple scenes where the overhead of multi-resolution management outweighs the benefits, or for real-time applications with strict latency constraints where implementation complexity is a barrier [G].

## Background
The concept of multi-resolution rendering for clouds was discussed in the context of efficient volumetric cloud rendering on the three.js forum [S1, unofficial]. The author of the post considered the technique but did not implement it, suspecting it could be very effective [S1, unofficial]. The idea is to use a low-resolution pass to guide a more expensive high-resolution pass, thereby limiting the total number of samples required [S1, unofficial].

## Sources
[S1] Efficient volumetric clouds - Resources - three.js forum, https://discourse.threejs.org/t/efficient-volumetric-clouds/66067, fetched 2026-10-29 (unofficial)
