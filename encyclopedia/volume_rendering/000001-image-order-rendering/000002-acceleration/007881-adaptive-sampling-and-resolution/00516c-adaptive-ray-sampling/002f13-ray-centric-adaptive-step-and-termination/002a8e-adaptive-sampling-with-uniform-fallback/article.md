# Adaptive Sampling with Uniform Fallback
## Overview
This method combines adaptive ray sampling with a deterministic uniform sampling fallback for rays that receive insufficient samples from the adaptive pass [S1, unofficial]. It addresses the problem of high-frequency detail loss or artifacts in rays where the adaptive sampler fails to allocate enough samples [S1, unofficial]. It differs from pure adaptive methods by guaranteeing a minimum sample density via the uniform pass, and from pure uniform methods by retaining the performance benefits of adaptive skipping in empty or smooth regions [G].

## How it works
The method operates in two distinct phases: an adaptive sampling phase followed by a conditional uniform fallback phase [G].

**Inputs and Outputs:**
*   **Inputs:** Ray origins $O$, ray directions $D$, volume bounds (defined by $t_{near}$ and $t_{far}$), adaptive sampling parameters (base step size, estimator settings), and fallback parameters (minimum sample count threshold $K_{min}$, fallback sample count $K_{fb}$) [S1, unofficial].
*   **Outputs:** A combined set of sample intervals $[t_s, t_e]$ and their corresponding ray indices, ready for volume evaluation [S1, unofficial].

**Data Structures:**
*   **Ray State:** $t_{near}, t_{far}$ for each ray [S1, unofficial].
*   **Adaptive Samples:** List of tuples containing start $t_s$ and end $t_e$ times, and a list containing ray indices [S1, unofficial].
*   **Fallback Samples:** List of tuples containing start $t_s$ and end $t_e$ times, and corresponding ray indices [S1, unofficial].

**Algorithm Steps:**
1.  **Intersection:** Compute $t_{near}$ and $t_{far}$ for all rays using ray-AABB intersection. Filter out rays where $t_{far} \le t_{near}$ [S1, unofficial]. If no valid rays remain, return empty lists [S1, unofficial].
2.  **Adaptive Sampling:** Pass valid rays ($O, D, t_{near}, t_{far}$) and a base step size to the adaptive estimator [S1, unofficial]. The estimator returns a set of sample intervals $[t_s, t_e]$ and their associated ray indices $idx_{adv}$ [S1, unofficial].
3.  **Count Samples:** For each ray, count the number of adaptive samples assigned to it [S1, unofficial]. This is done using a histogram or bincount operation over $idx_{adv}$ [S1, unofficial].
4.  **Identify Fallback Rays:** Identify rays where the sample count $C_i$ is less than a threshold $K_{min}$ (denoted as `fallback_when_samples`) [S1, unofficial]. Let the set of these ray indices be $I_{low}$ [S1, unofficial].
5.  **Generate Uniform Samples:** For each ray $i \in I_{low}$:
    *   Calculate uniform step size: $\Delta t = (t_{far} - t_{near}) / K_{fb}$ [S1, unofficial].
    *   Generate $K_{fb}$ intervals. For $k \in \{0, \dots, K_{fb}-1\}$:
        $$ t_s^{(k)} = t_{near} + k \cdot \Delta t $$
        $$ t_e^{(k)} = t_s^{(k)} + \Delta t $$
    *   Clamp the final interval's end to $t_{far}$ to ensure coverage: $t_e^{(K_{fb}-1)} = \min(t_e^{(K_{fb}-1)}, t_{far})$ [S1, unofficial].
    *   Assign ray index $i$ to all $K_{fb}$ fallback samples [S1, unofficial].
6.  **Combine:** Concatenate the adaptive sample intervals and indices with the fallback sample intervals and indices [S1, unofficial]. The final output is the union of all sample intervals from both phases [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_aabb_intersect(origin, direction, bounds):
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < bounds[i][0] or origin[i] > bounds[i][1]:
                return None, None
        else:
            t1 = (bounds[i][0] - origin[i]) / direction[i]
            t2 = (bounds[i][1] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_max < t_min:
        return None, None
    return max(0.0, t_min), t_max

def adaptive_sampling_with_uniform_fallback(
    ray_origins, ray_directions, volume_bounds,
    adaptive_estimator, k_min, k_fb
):
    valid_origins = []
    valid_directions = []
    valid_t_near = []
    valid_t_far = []
    valid_indices = []

    for i in range(len(ray_origins)):
        t_n, t_f = ray_aabb_intersect(ray_origins[i], ray_directions[i], volume_bounds)
        if t_n is not None and t_f > t_n:
            valid_origins.append(ray_origins[i])
            valid_directions.append(ray_directions[i])
            valid_t_near.append(t_n)
            valid_t_far.append(t_f)
            valid_indices.append(i)

    if not valid_origins:
        return []

    adv_samples = adaptive_estimator(valid_origins, valid_directions, valid_t_near, valid_t_far)

    sample_counts = [0] * len(valid_origins)
    for _, _, local_idx in adv_samples:
        sample_counts[local_idx] += 1

    low_ids = [i for i, c in enumerate(sample_counts) if c < k_min]

    fb_samples = []
    for local_idx in low_ids:
        t0 = valid_t_near[local_idx]
        t1 = valid_t_far[local_idx]
        dt = (t1 - t0) / k_fb
        for k in range(k_fb):
            t_s = t0 + k * dt
            t_e = t_s + dt
            if k == k_fb - 1:
                t_e = min(t_e, t1)
            fb_samples.append((t_s, t_e, valid_indices[local_idx]))

    all_samples = []
    for t_s, t_e, local_idx in adv_samples:
        all_samples.append((t_s, t_e, valid_indices[local_idx]))
    all_samples.extend(fb_samples)

    return all_samples
```

**Parameters:**
*   **$K_{min}$ (fallback_when_samples):** The minimum number of adaptive samples a ray must receive to skip the fallback. If a ray has fewer samples, it is re-sampled uniformly [S1, unofficial].
*   **$K_{fb}$ (fallback_samples):** The number of uniform samples to generate for rays triggering the fallback [S1, unofficial].
*   **Base Step Size:** Used by the adaptive estimator to initialize or constrain step sizes [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Redundant Sampling:** If the adaptive sampler already provides many samples for a ray, the fallback is not triggered, avoiding unnecessary computation [S1, unofficial].
*   **Index Mapping:** Care must be taken to map indices from the filtered valid rays back to the original ray buffer to ensure correct accumulation [S1, unofficial].
*   **Clamping:** The final uniform sample interval must be clamped to $t_{far}$ to prevent sampling outside the volume bounds [S1, unofficial].

## Subtopics

### [Density Grid Sampler (JNeRF)](15611-density-grid-sampler-jnerf.md)
Accelerates ray marching in NeRF by using a 3D density grid to skip empty space, combined with cascaded grids and non-uniform sampling. It builds on Adaptive Sampling with Uniform Fallback by replacing uniform sampling with adaptive steps guided by the occupancy grid.

## Operating characteristics
Not given in the sources.

## Background
This method is implemented in the `CoroNeRF_public` repository, utilizing the `nerfacc` library for adaptive sampling [S1, unofficial]. It represents a practical engineering solution to the instability of purely adaptive sampling in neural radiance fields [G].

## Sources
[S1] AlanHsu314/CoroNeRF_public, https://github.com/AlanHsu314/CoroNeRF_public, fetched 2026-10-27 (unofficial)
