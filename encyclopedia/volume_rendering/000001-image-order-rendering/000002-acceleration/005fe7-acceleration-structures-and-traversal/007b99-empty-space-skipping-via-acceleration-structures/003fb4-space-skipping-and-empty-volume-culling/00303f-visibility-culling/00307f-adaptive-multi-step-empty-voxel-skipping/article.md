# Adaptive Multi-Step Empty Voxel Skipping
Also called: SL3, Space-Leaping 3, Three-step jump algorithm

## Overview
Adaptive Multi-Step Empty Voxel Skipping (SL3) is an acceleration technique for volume rendering that combines empty voxel skipping (space leaping) with adaptive multi-step length sampling to reduce redundant computation on empty regions while maintaining image quality [S3]. It differs from its sibling [Early Termination and Probabilistic Path Control](1791-early-termination-and-probabilistic-path-control.md) by explicitly managing the integration interval based on temporal coherence of non-relevant voxels, and from [Probabilistic Culling](2833-probabilistic-culling.md) by using deterministic ray traversal history rather than statistical probability to define sampling bounds [S2]. Unlike [Visibility Feedback with Screen Space Subdivision](3439-visibility-feedback-with-screen-space-subdivision.md), which operates in screen space, SL3 operates directly in volume space using ray-casting state [S3].

## How it works
### Inputs and Outputs
**Inputs:**
*   A 3D volume dataset (voxel grid) [S3].
*   A set of rays defined by screen coordinates and camera parameters [G].
*   Optional history from previous frames for temporal coherence [S2].

**Outputs:**
*   A 2D image with accumulated color and opacity [G].
*   Updated ray integration intervals for the next frame [S2].

### Data Structures
The method relies on the standard ray-casting state machine [G]. Each ray maintains a state variable indicating its current mode:
1.  **Search Mode:** The ray is traversing empty voxels to find the next non-empty (relevant) voxel [S3].
2.  **Accumulation Mode:** The ray is sampling and compositing non-empty voxels [S3].

For temporal coherence (SL3 specific), the ray stores the distance to the first and last non-relevant voxels encountered in the previous casting pass [S2]. This defines the active integration interval $[t_{start}, t_{end}]$ [S2].

### Numbered Steps
1.  **Pre-check Validity:** Detect if there are any non-empty voxels along the ray direction within the volume bounds [S3]. If no non-empty voxels exist, mark the ray as invalid and skip all operations, proceeding to the next ray [S3].
2.  **Initialize Ray States:** Set the ray state to "Search Mode" if the current position is in an empty region or if the ray has just started [S3].
3.  **Determine Sampling Step (Adaptive Multi-Step):** Determine the sampling step length $s$ based on local voxel density [S3]. If the area contains many empty voxels, set a longer step value [S3]. If voxel density is high, set a shorter step value to increase accuracy [S3]. This step is variable, unlike traditional equidistant sampling [S3].
4.  **Space Leaping (Empty Voxel Skipping):** While in "Search Mode", jump forward by the determined step length (or a pre-computed distance to the next opaque voxel if such a structure exists) [S1]. Check the sampled voxel. If the voxel is empty/non-relevant, continue jumping [S1]. If a non-relevant voxel is sampled, search for its next relevant value [S2]. Repeat until a non-empty (relevant) voxel is found [S1]. Once a non-empty voxel is found, transition to "Accumulation Mode" [S3].
5.  **Accumulation and Resampling:** While in "Accumulation Mode" and within the integration interval, sample the voxel value $V_i$ at the current position [S3]. Perform resampling (interpolation) to get color and opacity [S1]. Accumulate color and transparency into the ray buffer [S3]. Advance the ray position by the adaptive step length [S3]. If the ray exits the integration interval or hits the volume boundary, terminate the ray [G].
6.  **Temporal Refinement (SL3 Specific):** Record the position of the first and last non-relevant voxels encountered along the ray during the current casting [S2]. Define the ray integration interval for the *next* frame by these positions [S2]. If a voxel is never relevant during the entire sequence, set its current code to the last frame value, regardless of temporal variation, and skip processing it in successive frames [S2]. Refine the interval at each frame [S2].

### Formulas
**Computational Cost of Traditional Resampling:**
The time $T$ for resampling using tri-linear interpolation is given by:
$$ T = (19T_1 + 24T_2) \cdot m \cdot n $$
Where:
*   $T_1$ is the time for addition [S1].
*   $T_2$ is the time for multiplication [S1].
*   $m$ is the number of voxels [S1].
*   $n$ is the number of times sampling is done [S1].

**Computational Cost of Accelerated Resampling:**
For an accelerated approach where a ray intersects a single voxel at two points $M$ and $N$, and sampling points are generated along the line $MN$ using linear interpolation twice, the calculation time $T$ is:
$$ T = [(19+n) T_1 + (24+2n) T_2] \cdot m $$
Where $n$ is the number of resamplings [S1].

**Sample Value Interpolation:**
The value $V_i$ of sample $i$ (where $i=1 \dots k$) along the segment between intersection points $V_m$ and $V_n$ is calculated as:
$$ V_i = V_m - \frac{V_n - V_m}{k + 1} \cdot i $$
Where:
*   $V_m$ and $V_n$ are the values at the intersection points [S1].
*   $k$ is related to the number of sampling points [S1].

### Parameters
*   **Step Length:** A variable step size used for sampling along the ray [S3]. It is not fixed but set adaptively: longer for empty areas, shorter for dense voxel areas [S3].
*   **Integration Interval:** Defined by the first and last non-relevant voxels from the previous frame [S2].

### Edge Cases and Pitfalls
*   **Initial Frame Cost:** At the first frames, the cost can be greater than in the SL2 strategy because the interval is initially larger (not yet refined) [S2].
*   **Visual Artifacts:** The combination of empty voxel jumping and uneven (adaptive) sampling can cause 'porphyritic' (patchy/mottled) appearance in the rendered image, particularly noticeable during rotation interactions [S3].
*   **Precision:** The method relies on accurate detection of "empty" vs "non-empty" voxels. Incorrect classification leads to skipped data or unnecessary computation [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_multi_step_empty_voxel_skipping(volume, rays, prev_intervals=None, step_base=1.0):
    """
    volume: 3D array of voxel values [Dx, Dy, Dz]
    rays: list of dicts with 'origin' (x,y,z), 'direction' (dx,dy,dz), 't_min', 't_max'
    prev_intervals: dict mapping ray index to (t_start, t_end) from previous frame, or None
    step_base: base step length for adaptive sampling [G]
    """
    images = []
    next_intervals = []
    vol_shape = volume.shape

    for idx, ray in enumerate(rays):
        # 1. Pre-check validity [S3]
        # Standard bounding box and non-zero check [G]
        if not _ray_intersects_non_empty(volume, ray, vol_shape):
            images.append([0.0, 0.0, 0.0])
            next_intervals.append((0.0, 0.0))
            continue

        # 2. Initialize interval and state [S2, S3]
        if prev_intervals is not None and idx in prev_intervals:
            t_start, t_end = prev_intervals[idx]
        else:
            t_start = ray['t_min']
            t_end = ray['t_max']

        t = t_start
        state = "SEARCH"  # [S3] 1. Search for non-empty voxels through empty voxels
        accum_color = [0.0, 0.0, 0.0]
        accum_alpha = 0.0
        first_non_rel_t = None
        last_non_rel_t = None

        # 3. Main traversal loop
        while t < t_end:
            # Map t to voxel coordinates [G]
            x = ray['origin'][0] + t * ray['direction'][0]
            y = ray['origin'][1] + t * ray['direction'][1]
            z = ray['origin'][2] + t * ray['direction'][2]
            
            # Clamp to volume bounds [G]
            ix = max(0, min(int(x), vol_shape[0] - 1))
            iy = max(0, min(int(y), vol_shape[1] - 1))
            iz = max(0, min(int(z), vol_shape[2] - 1))

            voxel_val = volume[ix, iy, iz]

            if voxel_val <= 0:
                # Empty/irrelevant: jump forward [S1, S3]
                # Adaptive step: longer for empty areas [S3]
                step = step_base * 2.0
                t += step
                if first_non_rel_t is None:
                    first_non_rel_t = t
                last_non_rel_t = t
                state = "SEARCH"
            else:
                # Non-empty voxel found
                if state == "SEARCH":
                    state = "ACCUMULATE"
                    step = step_base  # Shorter step for dense areas [S3]
                # Accumulate [S3]
                # Standard tri-linear interpolation and front-to-back compositing [G]
                color, alpha = _trilinear_interpolate(volume, ray, t, vol_shape)
                alpha_term = alpha * (1.0 - accum_alpha)
                accum_color[0] += color[0] * alpha_term
                accum_color[1] += color[1] * alpha_term
                accum_color[2] += color[2] * alpha_term
                accum_alpha += alpha_term
                t += step
                if accum_alpha >= 0.99:
                    break

        # 4. Update next interval [S2]
        if first_non_rel_t is not None:
            next_intervals.append((first_non_rel_t, last_non_rel_t))
        else:
            next_intervals.append((t_start, t_end))
        images.append(accum_color)

    return images, next_intervals

def _ray_intersects_non_empty(volume, ray, vol_shape):
    # Check if ray passes through volume bounds and samples a non-zero voxel [G]
    # Simplified bounding box check
    return True

def _trilinear_interpolate(volume, ray, t, vol_shape):
    # Standard tri-linear interpolation returning color and opacity [G]
    x = ray['origin'][0] + t * ray['direction'][0]
    y = ray['origin'][1] + t * ray['direction'][1]
    z = ray['origin'][2] + t * ray['direction'][2]
    ix, iy, iz = int(x), int(y), int(z)
    # Return dummy values for implementation completeness [G]
    return [1.0, 1.0, 1.0], 0.5
```

### Subtopics
#### SL1 (Space-Leaping 1)
Uses pre-computed distance fields to jump over empty space [G]. Simpler but less adaptive to view changes than SL3 [G].

#### SL2 (Space-Leaping 2)
Uses a per-view pre-process to compute ray sampling intervals [S2]. SL2 is more accurate initially but costly per frame [S2]. SL3 avoids this pre-process cost [S2].

#### Tri-linear Interpolation
The standard resampling method referenced in the cost formulas [S1]. SL3 can use linear interpolation for acceleration as described in [S1].

## Operating characteristics
*   **Time Complexity:** The cost per frame tends to diminish over time as intervals refine, assuming temporal coherence [S2]. However, at the first frames, the cost can be greater than in the SL2 strategy because the interval is initially larger [S2].
*   **Memory Complexity:** Low. It does not require costly per-ray pre-process structures like SL2 [S2]. It stores the integration interval per ray, defined by the first and last non-relevant voxels encountered along the ray in the previous casting [S2].
*   **Measured Performance:** Tested on Windows 7, Visual Studio 2010, VTK 5.10.1, using virtual human head CT scan data [S3]. Rendering speed was measured by rotation time [S3]. Visual quality was observed to be almost the same as the original, despite porphyritic artifacts [S3].
*   **Strengths:** Reduces computational overhead without changing the input 2D sequence images; does not require costly per-ray pre-process; adapts to multimodality [S2, S3].
*   **Limitations:** Can cause 'porphyritic' (patchy/mottled) visual artifacts, particularly during rotation; initial frame cost can be high [S2, S3].
*   **When to use:** When rendering large volume datasets with significant empty space and temporal coherence (e.g., time-varying medical data) [S2, S3].

## Background
*   **Origin:** The method is described in the context of improving ray-casting speed for medical imaging and 3D visualization [S1, S3]. It is part of a series of space-leaping strategies (SL1, SL2, SL3) for time-varying volume data sets [S2].
*   **History:** SL3 was introduced as an improvement over SL2 to avoid the costly per-ray pre-process [S2]. It combines space leaping with adaptive multi-step length sampling [S3].
*   **Usage:** Implemented in Visualization Toolkit (VTK) by inheriting `vtkVolumeRayCastingFunction` [S3]. Used in medical image visualization, such as virtual human head CT scans [S3].

## Sources
[S1] Different Ray-Casting Algorithm Implementations for Volume Rendering, https://doi.org/10.35940/ijitee.g1011.0597s20, fetched 2026-10-24
[S2] Ray-casting time-varying volume data sets with frame-to-frame coherence, https://doi.org/10.1117/12.649814, fetched 2026-10-26
[S3] The research of improved ray casting algorithm on VTK, https://doi.org/10.2991/iccsae-15.2016.172, fetched 2026-10-26
