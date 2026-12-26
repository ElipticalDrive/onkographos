# Cone-Footprint LOD and Step Sizing

Also called: cone LOD, cone-footprint LOD

## Overview
Cone-Footprint LOD replaces fixed step counts with sample density proportional to the screen-space footprint of a voxel rather than camera distance, effectively reducing stationary shimmer and aliasing [S1, unofficial]. It sets itself apart from distance-based LOD methods by dynamically matching the sampling rate to the projected pixel area at the current march distance [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Ray origin $O$, ray direction $D$, entry distance $t_{min}$, exit distance $t_{max}$, local voxel size $V_{local}$, pyramid mip levels $L=0 \dots N$, and tuning parameters $STEP\_QUALITY$ and $SKIP\_CHECK\_STRIDE$ [S1, unofficial].
*   **Outputs:** A sequence of sample positions and values along the ray, terminated when $t \ge t_{max}$ or a skip condition is met [S1, unofficial].

**Data Structures**
*   **Pyramid Mips:** A hierarchy of voxel grids stored in deviation space, where level $l$ has texel size $V_{local} \cdot 2^l$ [S1, unofficial].
*   **Ray State:** Current distance $t$, current LOD level $lod$, and iteration counter $i$ [S1, unofficial].

**Parameters**
*   $STEP\_QUALITY = 2.0$: Multiplier for the base step size; $1.0$ causes a $+68\%$ cost increase with no visible quality gain [S1, unofficial].
*   $SKIP\_CHECK\_STRIDE = 4$: Frequency of pyramid skip checks [S1, unofficial].
*   $STEP\_COUNT = 256$: Maximum iteration safety cap, increased from $128$ [S1, unofficial].

**Algorithm Steps**
1.  **Initialization:** Set $t = t_{min}$, $i = 0$. Compute initial LOD using a perspective footprint calculation that returns the mip level $l$ where the texel size approximates the screen-space footprint of a pixel at distance $t$ [S1, unofficial][G].
2.  **Main Loop:** While $t < t_{max}$ and $i < STEP\_COUNT$:
    a. **Skip Check:** If $i \pmod{SKIP\_CHECK\_STRIDE} == 0$, evaluate the pyramid data at current $lod$ to determine if the ray traverses a low-contrast or empty region using in-shader contrast/trim uniforms [S1, unofficial]. If the skip condition is met:
       * Calculate the exit distance of the current skip cell, $t_{skip\_exit}$ [S1, unofficial].
       * Jump $t$ to $t_{skip\_exit}$ and apply a re-jitter offset using the ray's own hash salted by iteration count to prevent stationary banding from synchronized exit-plane landing [S1, unofficial].
       * Update $lod$ based on the new $t$ [S1, unofficial].
       * Increment $i$ and continue to the next iteration [S1, unofficial].
    b. **Step Sizing:** Compute the base step length from the current LOD: $lod\_step = V_{local} \cdot 2^{lod} \cdot STEP\_QUALITY$ [S1, unofficial]. Compute the safety floor to prevent truncation at large tiers: $floor\_step = \frac{t_{max} - t}{STEP\_COUNT - i}$ [S1, unofficial]. Determine the actual step length: $step\_length = \max(lod\_step, floor\_step)$ [S1, unofficial].
    c. **Sampling:** Sample the volume texture at position $P = O + t \cdot D$ using the current $lod$ and linear mipmap filtering to blend fractional cone-LOD values and avoid hard detail-shell edges [S1, unofficial].
    d. **Advance:** $t = t + step\_length$, $i = i + 1$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cone_footprint_march(ray_origin, ray_direction, t_min, t_max, voxel_size_local, pyramid, step_quality=2.0, skip_check_stride=4, step_count=256, fov_radians=1.0, screen_width=1920, image_width=1920):
    t = t_min
    i = 0
    samples = []
    lod = _compute_cone_lod(t, ray_direction, voxel_size_local, fov_radians, screen_width, image_width)
    while t < t_max and i < step_count:
        if i % skip_check_stride == 0:
            if _evaluate_skip_region(t, ray_direction, pyramid, lod):
                t_skip_exit = _compute_cell_exit_t(t, ray_direction, pyramid, lod)
                t = t_skip_exit + _compute_jitter(ray_origin, i) * 1e-6
                lod = _compute_cone_lod(t, ray_direction, voxel_size_local, fov_radians, screen_width, image_width)
                i += 1
                continue
        lod_step = voxel_size_local * (2 ** lod) * step_quality
        remaining_steps = step_count - i
        floor_step = (t_max - t) / remaining_steps
        step_length = max(lod_step, floor_step)
        sample_position = ray_origin + t * ray_direction
        value = pyramid.sample_lod(sample_position, lod, mipmap_filter='linear')
        samples.append(value)
        t += step_length
        i += 1
    return samples

def _compute_cone_lod(t, ray_direction, voxel_size_local, fov_radians, screen_width, image_width):
    # Standard perspective footprint LOD calculation [G]
    pixel_size = t * math.tan(fov_radians / 2.0) * (screen_width / image_width)
    if pixel_size <= 0:
        return 0
    lod = math.log2(pixel_size / voxel_size_local)
    return max(0, min(int(lod), pyramid.max_level))

def _evaluate_skip_region(t, ray_direction, pyramid, lod):
    # In-shader contrast/trim uniform evaluation [S1, unofficial]
    return pyramid.evaluate_skip(t, ray_direction, lod)

def _compute_cell_exit_t(t, ray_direction, pyramid, lod):
    # Ray-cube intersection exit point for the current pyramid cell [G]
    return pyramid.compute_exit_t(t, ray_direction, lod)

def _compute_jitter(ray_origin, iteration):
    # Deterministic hash salted by iteration count [S1, unofficial]
    h = 0
    for c in ray_origin:
        h = (h * 31 + int(c * 1000)) & 0xFFFFFFFF
    return ((h + iteration) % 1000) / 1000.0
```

**Edge Cases and Pitfalls**
*   **Truncation:** $STEP\_COUNT=256$ can truncate a ray mid-cube at large tiers because honest LOD-driven steps near the camera are voxel-sized, and $256$ of them fall short of a large-tier cube's diagonal [S1, unofficial]. The per-iteration step floor guarantees every ray reaches $t_{max}$ [S1, unofficial].
*   **Banding:** The skip-jump's direct $t = skipExitT + \epsilon$ re-synchronizes every ray that skipped the same pyramid cell onto that cell's exit plane, causing stationary banding [S1, unofficial]. Re-jittering on resume with the ray's own hash, salted by iteration count, breaks this correlation [S1, unofficial].
*   **Mipmap Filtering:** The WebGPU default `mipmapFilter: 'nearest'` causes fractional cone-LOD to snap between mips instead of blending, creating hard detail-shell edges [S1, unofficial]. The sampler must be set to `mipmapFilter: 'linear'` to fix this [S1, unofficial].
*   **Redundant Checks:** Near the camera, LOD-0 steps are voxel-sized, making re-testing membership every step redundant [S1, unofficial]. Throttling the skip check to every 4th iteration ($SKIP\_CHECK\_STRIDE=4$) optimizes performance without quality loss [S1, unofficial].

## Operating characteristics
*   **Performance:** The method recovers most of the skip-adversarial regression from previous tasks [S1, unofficial]. In paired A/B testing, total merged time dropped from $9.8\text{ms}$ (Task 5) to $8.8\text{ms}$ (Task 6) in a volume-inside scenario [S1, unofficial]. Single-run absolute performance numbers can exhibit up to $5\times$ swings, so paired A/B methodology is recommended [S1, unofficial].
*   **Adaptivity:** Skip cutoffs are derived in-shader from live contrast/trim uniforms, allowing slider changes to retune skipping without rebuilds [S1, unofficial].
*   **Limitations:** Requires a pyramid structure stored in deviation space [S1, unofficial]. Tuning parameters ($STEP\_QUALITY$, $SKIP\_CHECK\_STRIDE$) are critical for performance/quality balance [S1, unofficial]. $STEP\_QUALITY=1.0$ increases cost by $68\%$ with no visible quality gain compared to $2.0$ [S1, unofficial].

## Background
This method was developed as part of the Skymap project's volume raymarch acceleration efforts, specifically addressing aliasing and performance in GPU-based volume rendering [S1, unofficial]. It was introduced in Pull Request #556 by rulkens, co-authored with Claude Fable, in August 2026 [S1, unofficial]. The technique builds on earlier work in GPU pyramids and TF-adaptive skipping [S1, unofficial].

## Sources
[S1] feat(volumes): raymarch acceleration — GPU pyramids, TF-adaptive skipping, cone LOD, https://github.com/rulkens/skymap/pull/556, fetched 2026-10-28 (unofficial)
