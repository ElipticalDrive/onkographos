# Registration Metric Evaluation Protocol
Also called: Optimization Independent Protocol, Skerl et al. Protocol

## Overview
The Registration Metric Evaluation Protocol is an optimization-independent method for evaluating rigid registration similarity measures using a known "golden standard" transformation [S1, unofficial]. It characterizes the optimization landscape of a similarity measure by sampling a normalized parameter space around the ground truth and computing statistical estimates of accuracy, distinctiveness, capture range, local maxima, and convergence risk [S1, unofficial].

## How it works
**Inputs:**
*   Golden standard transformation parameters (e.g., translations $t_x, t_y, t_z$ and rotations $r_x, r_y, r_z$) [S1, unofficial].
*   If the golden standard is unavailable, approximate parameters obtained from the registration method itself are used instead [S1, unofficial].
*   Similarity measure function that maps a parameter vector to a scalar score [S1, unofficial].
*   Hyperparameters: hyper-sphere radius $R$, number of rays $N$, and points per ray $M$ [S1, unofficial].

**Data Structures:**
*   Normalized parameter space where a unit change in any transformation parameter causes the same mean shift in voxels [S1, unofficial].
*   Ray samples: A collection of $N$ rays, where each ray contains $M+1$ equally spaced pose parameters [S1, unofficial].

**Steps:**
1.  **Normalize Parameter Space:** Define a scaling such that a unit change in any transformation parameter causes the same mean shift in voxels [S1, unofficial].
2.  **Sample Space:** Sample a hyper-sphere of radius $R$ centered on the golden standard parameters into $N$ rays. Each ray consists of $M+1$ equally spaced pose parameters [S1, unofficial].
3.  **Compute Similarity:** Calculate the similarity measure for all $N \times (M+1)$ samples [S1, unofficial].
4.  **Compute Statistics:** Calculate five estimates to characterize the similarity landscape near the expected maximum: Accuracy (ACC), Measure of Distinctiveness (DO(r)), Capture Range (CR), Number of Local Maxima (NOM(r)), and Risk of Non-convergence (RON(r)) [S1, unofficial].

**Formulas:**
*   Step parameter: $\delta = \frac{2R}{M}$ [S1, unofficial].
*   Evaluation distance: $r = k \cdot \delta$, where $k$ is the number of steps from the origin [S1, unofficial].
*   **Accuracy (ACC):** Root mean-square distance between the hypersphere origin and the global maxima over each line [S1, unofficial].
*   **Measure of Distinctiveness (DO(r)):** Average change of similarity measures near the global maximum at distance $r$ [S1, unofficial].
*   **Capture Range (CR):** Smallest distance between positions of global maxima and closest minima along each line [S1, unofficial].
*   **Number of Local Maxima (NOM(r)):** Total number of maxima at distance $r$ from each of the $N$ global maxima [S1, unofficial].
*   **Risk of Non-convergence (RON(r)):** Average of positive gradients within distance $r$ from each of the $N$ global maxima [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def evaluate_registration_metric(gold_standard_params, similarity_func, R, N, M):
    """
    Evaluates a registration similarity metric using the Skerl et al. protocol.
    
    Args:
        gold_standard_params: Array of transformation parameters (e.g., 6D rigid body).
        similarity_func: Function that takes params and returns a scalar similarity score.
        R: Radius of the hyper-sphere in normalized parameter space.
        N: Number of rays to sample.
        M: Number of intervals per ray (M+1 points).
        
    Returns:
        dict: Statistical estimates ACC, DO, CR, NOM, RON.
    """
    dim = len(gold_standard_params)
    step_size = 2 * R / M  # Distance between consecutive points along a ray
    delta = step_size      # Source defines delta as the step parameter [S1, unofficial]

    # Step 1 & 2: Sample parameter space over N rays
    rays = []
    for _ in range(N):
        # [G] Generate random direction on unit sphere using normal distribution
        vec = [random.gauss(0, 1) for _ in range(dim)]
        norm = math.sqrt(sum(v**2 for v in vec))
        direction = [v / norm for v in vec]

        ray_params = []
        for m in range(M + 1):
            offset = -R + m * step_size
            params = [gold_standard_params[i] + offset * direction[i] for i in range(dim)]
            ray_params.append(params)
        rays.append(ray_params)

    # Step 3: Compute similarity
    scores = [[similarity_func(p) for p in ray] for ray in rays]

    # Step 4: Compute statistics
    max_indices = [ray_scores.index(max(ray_scores)) for ray_scores in scores]
    max_values = [max(ray_scores) for ray_scores in scores]

    # ACC: RMS distance between origin (index M) and global maxima
    acc_dists = [abs(idx - M) * step_size for idx in max_indices]
    ACC = math.sqrt(sum(d**2 for d in acc_dists) / N)

    DO, NOM, RON = {}, {}, {}
    for k in range(1, M + 1):
        r = k * delta
        do_changes, nom_count, ron_grads = [], 0, []

        for i in range(N):
            idx = max_indices[i]

            # DO(r): average change of similarity measures near the global maximum at distance r
            targets = []
            if idx - k >= 0: targets.append(scores[i][idx - k])
            if idx + k <= M: targets.append(scores[i][idx + k])
            if targets:
                changes = [abs(s - max_values[i]) for s in targets]
                do_changes.append(sum(changes) / len(changes))

            # NOM(r): total number of maxima at distance r from each of the N global maxima
            for offset in [-k, k]:
                j = idx + offset
                if 0 <= j <= M and j != idx:
                    is_max = True
                    if j > 0 and scores[i][j-1] > scores[i][j]: is_max = False
                    if j < M and scores[i][j+1] > scores[i][j]: is_max = False
                    if is_max: nom_count += 1

            # RON(r): average of positive gradients within distance r from each of the N global maxima
            for j in range(max(0, idx - k), min(M, idx + k) + 1):
                if j == idx: continue
                if j > 0:
                    g = scores[i][j] - scores[i][j-1]
                    if g > 0: ron_grads.append(g)
                if j < M:
                    g = scores[i][j+1] - scores[i][j]
                    if g > 0: ron_grads.append(g)

        DO[r] = sum(do_changes) / len(do_changes) if do_changes else 0.0
        NOM[r] = nom_count
        RON[r] = sum(ron_grads) / len(ron_grads) if ron_grads else 0.0

    # CR: smallest distance between positions of global maxima and closest minima along each line
    cr_vals = []
    for i in range(N):
        idx = max_indices[i]
        min_dist = float('inf')
        for dist in range(1, M + 1):
            left = idx - dist
            right = idx + dist
            candidates = []
            if 0 <= left <= M: candidates.append((left, scores[i][left]))
            if 0 <= right <= M: candidates.append((right, scores[i][right]))

            for j, val in candidates:
                is_min = True
                if j > 0 and scores[i][j-1] < val: is_min = False
                if j < M and scores[i][j+1] < val: is_min = False
                if is_min:
                    min_dist = dist * step_size
                    break
            if min_dist != float('inf'): break
        cr_vals.append(min_dist)

    CR = min(cr_vals) if cr_vals else 0.0

    return {"ACC": ACC, "DO": DO, "CR": CR, "NOM": NOM, "RON": RON}
```

**Pitfalls:**
*   If no golden standard parameters are available, approximate parameters obtained from the registration method itself must be used instead [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M \cdot T)$, where $T$ is the time to compute the similarity measure for one parameter set [G].
*   **Memory Complexity:** $O(N \cdot M)$ to store the sampled scores and intermediate statistics [G].
*   **Strengths:** Provides a comprehensive statistical profile of the similarity landscape independent of the optimizer used [G]. It quantifies the basin of attraction (CR) and the presence of deceptive local maxima (NOM, RON) [G].
*   **Limitations:** Requires a golden standard transformation, which may not be available for real-world data, forcing reliance on potentially biased approximations [S1, unofficial]. It is computationally expensive for high-dimensional parameter spaces or slow similarity measures [G].
*   **When to use:** When selecting or tuning a similarity metric for a specific registration task before running full optimization [G].
*   **When not to use:** When the ground truth is unknown and approximations are unreliable, or when computational resources are too limited for exhaustive sampling [G].

## Background
The protocol was proposed by Skerl et al. [S1, unofficial]. It is used in medical volume visualization and registration, specifically evaluated on synthetic kidney volumes for preoperative planning [S1, unofficial]. It evaluates metrics such as Mutual Information and Tsallis Mutual Information [S1, unofficial].

## Sources
[S1] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)
