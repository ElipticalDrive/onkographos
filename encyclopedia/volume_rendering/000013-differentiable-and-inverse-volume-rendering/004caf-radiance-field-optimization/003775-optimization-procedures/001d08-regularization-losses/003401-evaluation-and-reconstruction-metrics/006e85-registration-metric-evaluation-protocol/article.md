# Registration Metric Evaluation Protocol
Also called: Optimization Independent Protocol, Skerl et al. Protocol

## Overview
The Registration Metric Evaluation Protocol is an optimization-independent method for evaluating rigid registration similarity measures using a known "golden standard" transformation [S1, unofficial]. It characterizes the landscape of a similarity measure by sampling a normalized parameter space around the ground truth and computing statistical estimates of accuracy, distinctiveness, capture range, local maxima, and convergence risk [S1, unofficial]. It sets itself apart from siblings like the [Reconstruction Error (RE) Metric](21653-reconstruction-error-re-metric.md) by evaluating the metric's suitability for optimization rather than the scene's geometric fidelity [S1, unofficial].

## How it works
**Inputs:**
*   Golden standard transformation parameters $P_{gold}$ (e.g., translation $t_x, t_y, t_z$ and rotation $r_x, r_y, r_z$) [S1, unofficial].
*   If $P_{gold}$ is unavailable, approximate parameters obtained from the registration method itself are used [S1, unofficial].
*   Similarity measure function $S(P)$ [S1, unofficial].
*   Hyperparameters: Radius $R$, Number of rays $N$, Points per ray $M$ [S1, unofficial].

**Data Structures:**
*   Parameter vector $P \in \mathbb{R}^6$ (for rigid body) [S1, unofficial].
*   Ray samples: A list of $N$ rays. Each ray $j$ contains $M+1$ parameter vectors $P_{j,m}$ for $m=0 \dots M$ [S1, unofficial].

**Steps:**
1.  **Normalize Parameter Space:** Define a scaling such that a unit change in any transformation parameter causes the same mean shift in voxels [S1, unofficial].
2.  **Sample Space:** Sample a hyper-sphere of radius $R$ centered on $P_{gold}$ into $N$ rays. Each ray consists of $M+1$ equally spaced pose parameters [S1, unofficial].
3.  **Compute Similarity:** Calculate $S(P_{j,m})$ for all $N \times (M+1)$ samples [S1, unofficial].
4.  **Compute Statistics:** Calculate five estimates: Accuracy (ACC), Measure of Distinctiveness (DO(r)), Capture Range (CR), Number of Local Maxima (NOM(r)), and Risk of Non-convergence (RON(r)) [S1, unofficial].

**Formulas:**
*   Step size: $\delta = \frac{2}{R \cdot M}$ [S1, unofficial].
*   Distance $r = k \cdot \delta$, where $k$ is the number of steps from the origin [S1, unofficial].
*   **Accuracy (ACC):** Root mean-square distance between the hypersphere origin ($P_{gold}$) and the global maxima over each line [S1, unofficial].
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
        gold_standard_params: Array of shape (6,) representing the ground truth transform.
        similarity_func: Function that takes params and returns a scalar similarity score.
        R: Radius of the hyper-sphere in normalized parameter space.
        N: Number of rays to sample.
        M: Number of intervals per ray (M+1 points).
        
    Returns:
        dict: Statistical estimates ACC, DO, CR, NOM, RON.
    """
    # Step 1: Normalization is conceptual; we assume delta vectors are scaled appropriately.
    delta = 2.0 / (R * M)

    rays = []
    for _ in range(N):
        # [G] Generate a random direction on the unit sphere in 6D using normal distribution
        vec = [random.gauss(0, 1) for _ in range(6)]
        norm = math.sqrt(sum(v**2 for v in vec))
        direction = [v / norm for v in vec]

        ray_params = []
        for m in range(M + 1):
            offset = -R + m * (2 * R / M)
            params = [gold_standard_params[i] + offset * direction[i] for i in range(6)]
            ray_params.append(params)
        rays.append(ray_params)

    # Step 3: Compute similarity
    scores = [[similarity_func(p) for p in ray] for ray in rays]

    # Step 4: Compute statistics
    # Find global maxima indices and values for each ray
    max_indices = [ray_scores.index(max(ray_scores)) for ray_scores in scores]
    max_values = [max(ray_scores) for ray_scores in scores]

    # ACC: RMS distance between origin (index M) and global maxima
    acc_dists = [abs(idx - M) * delta for idx in max_indices]
    ACC = math.sqrt(sum(d**2 for d in acc_dists) / N)

    # DO(r), NOM(r), RON(r) as functions of k (steps from max)
    DO, NOM, RON = {}, {}, {}
    for k in range(1, M + 1):
        r = k * delta
        do_changes, nom_count, ron_grads = [], 0, []

        for i in range(N):
            idx = max_indices[i]
            # Window around max
            start = max(0, idx - k)
            end = min(M, idx + k)

            # DO: average absolute change from max in window
            changes = [abs(scores[i][j] - max_values[i]) for j in range(start, end + 1)]
            if changes:
                do_changes.append(sum(changes) / len(changes))

            # NOM: count local maxima in window excluding the global max itself
            for j in range(start, end + 1):
                if j == idx: continue
                is_max = True
                if j > 0 and scores[i][j-1] > scores[i][j]: is_max = False
                if j < M and scores[i][j+1] > scores[i][j]: is_max = False
                if is_max: nom_count += 1

            # RON: average positive gradient in window
            for j in range(start, end + 1):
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

    # CR: smallest distance from global max to closest local minimum along each line
    cr_vals = []
    for i in range(N):
        idx = max_indices[i]
        min_dist = float('inf')
        # Search outwards from max
        for dist in range(1, M + 1):
            left = idx - dist
            right = idx + dist
            candidates = []
            if 0 <= left <= M: candidates.append(scores[i][left])
            if 0 <= right <= M: candidates.append(scores[i][right])
            if not candidates: continue

            # Check if any candidate is a local minimum
            for j, val in zip([left, right], candidates):
                if 0 <= j <= M:
                    is_min = True
                    if j > 0 and scores[i][j-1] < val: is_min = False
                    if j < M and scores[i][j+1] < val: is_min = False
                    if is_min:
                        min_dist = dist * delta
                        break
            if min_dist != float('inf'): break
        cr_vals.append(min_dist)

    CR = min(cr_vals) if cr_vals else 0.0

    return {"ACC": ACC, "DO": DO, "CR": CR, "NOM": NOM, "RON": RON}
```

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M \cdot T)$, where $T$ is the time to compute the similarity measure for one parameter set [G].
*   **Memory Complexity:** $O(N \cdot M)$ to store the sampled scores [G].
*   **Strengths:** Provides a comprehensive statistical profile of the similarity landscape independent of the optimizer used [G]. It quantifies the "basin of attraction" (CR) and the presence of deceptive local maxima (NOM, RON) [G].
*   **Limitations:** Requires a "golden standard" transformation, which may not be available for real-world data (requiring approximation) [S1, unofficial]. It is computationally expensive for high-dimensional parameter spaces or slow similarity measures [G].
*   **When to use:** When selecting or tuning a similarity metric for a specific registration task before running full optimization [G].
*   **When not to use:** When the ground truth is unknown and approximations are unreliable, or when computational resources are too limited for exhaustive sampling [G].

## Background
The protocol was proposed by Skerl et al. [S1, unofficial]. It is used in medical volume visualization and registration, specifically evaluated on synthetic kidney volumes for preoperative planning [S1, unofficial]. It evaluates metrics such as Mutual Information and Tsallis Mutual Information [S1, unofficial].

## Sources
[S1] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)
