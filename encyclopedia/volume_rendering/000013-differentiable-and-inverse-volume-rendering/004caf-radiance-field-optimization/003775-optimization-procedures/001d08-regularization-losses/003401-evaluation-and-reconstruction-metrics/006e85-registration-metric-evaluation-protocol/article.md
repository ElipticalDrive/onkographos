# Registration Metric Evaluation Protocol

Also called: Optimization Independent Protocol, Skerl et al. Protocol

## Overview
The Registration Metric Evaluation Protocol is an optimization-independent method for evaluating rigid registration similarity measures by sampling the parameter space around a known "golden standard" transformation [S1, unofficial]. It distinguishes itself from optimization-dependent benchmarks by decoupling metric evaluation from the specific convergence behavior of a registration algorithm, providing statistical characterizations of the metric's landscape (accuracy, distinctiveness, capture range, local maxima, and non-convergence risk) [S1, unofficial].

## How it works
**Inputs:**
- A "golden standard" rigid transformation $T_{GS}$ (or an approximation if unavailable) [S1, unofficial].
- A similarity measure function $S(T)$ that returns a scalar value for a given transformation $T$ [S1, unofficial].
- Protocol parameters: Hyper-sphere radius $R$, number of rays $N$, samples per ray $M$ [S1, unofficial].

**Outputs:**
- Five statistical estimates: Accuracy (ACC), Measure of Distinctiveness (DO(r)), Capture Range (CR), Number of Local Maxima (NOM(r)), and Risk of Non-convergence (RON(r)) [S1, unofficial].

**Data Structures:**
- Parameter Space: A 6-dimensional space representing rigid body transformations (3 translations, 3 rotations) [S1, unofficial].
- Normalization: The space is normalized such that a unit change in any parameter causes the same mean shift in voxels [S1, unofficial].
- Sampling Grid: $N$ rays, each containing $M+1$ equally spaced points [S1, unofficial].

**Steps:**
1. **Normalization and Sampling:** Define the normalized parameter space centered at $T_{GS}$ [S1, unofficial]. Sample a hyper-sphere of radius $R$ centered at $T_{GS}$ by generating $N$ random directions [S1, unofficial]. Along each direction, place $M+1$ equally spaced pose parameters [S1, unofficial].
2. **Similarity Computation:** Compute the similarity measure $S(T)$ for all $N \times (M+1)$ sampled transformations [S1, unofficial].
3. **Statistical Estimation:** Calculate the five metrics based on the computed similarity values along each ray [S1, unofficial].

**Formulas:**
- Step size along a ray: $\delta = \frac{2}{R \cdot M}$ [S1, unofficial].
- Distance from origin: $r = k \cdot \delta$, where $k$ is the number of steps from the origin [S1, unofficial].

1. **Accuracy (ACC):** The root mean-square distance between the hypersphere origin ($T_{GS}$) and the global maxima found along each line [S1, unofficial].
   $$ \text{ACC} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \| T_{GS} - T_{max,i} \|^2} $$
   where $T_{max,i}$ is the transformation yielding the global maximum on ray $i$ [S1, unofficial].

2. **Measure of Distinctiveness (DO(r)):** The average change of similarity measures near the global maximum at distance $r$ [S1, unofficial].
   $$ \text{DO}(r) = \frac{1}{N} \sum_{i=1}^{N} \left| S(T_{max,i}) - S(T_{max,i} + r \cdot \vec{u}_i) \right| $$
   where $\vec{u}_i$ is the unit direction vector of ray $i$ [S1, unofficial].

3. **Capture Range (CR):** The smallest distance between the position of the global maximum and the closest local minimum along each line [S1, unofficial].
   $$ \text{CR} = \min_{i=1..N} \left( \| T_{max,i} - T_{min,i} \| \right) $$
   where $T_{min,i}$ is the closest local minimum to $T_{max,i}$ on ray $i$ [S1, unofficial].

4. **Number of Local Maxima (NOM(r)):** The total number of local maxima found at distance $r$ from each of the $N$ global maxima [S1, unofficial].
   $$ \text{NOM}(r) = \sum_{i=1}^{N} \text{count}\left( \{ T \in \text{ray}_i \mid r \le \|T - T_{max,i}\| \le r + \delta \} \right) $$

5. **Risk of Non-convergence (RON(r)):** The average of positive gradients within distance $r$ from each of the $N$ global maxima [S1, unofficial].
   $$ \text{RON}(r) = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{K} \sum_{j=1}^{K} \max\left(0, \frac{S(T_{max,i} + j \cdot \delta \cdot \vec{u}_i) - S(T_{max,i})}{j \cdot \delta}\right) $$
   where $K$ is the number of steps within distance $r$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_registration_metric(T_gs, similarity_func, R, N, M):
    # 1. Normalize parameter space so unit change equals same mean voxel shift [S1, unofficial]
    # 2. Sample hyper-sphere of radius R centered at T_gs into N rays
    rays = [generate_random_direction() for _ in range(N)]
    samples = []
    for u in rays:
        # M+1 equally spaced points along ray from -R to R
        ray_samples = [add_scale(T_gs, scale_vector(u, t)) for t in linspace(-R, R, M + 1)]
        samples.append(ray_samples)

    # 3. Compute similarity for all N*(M+1) samples
    sim_values = [[similarity_func(T) for T in ray] for ray in samples]

    # 4. Statistical estimates
    delta = 2.0 / (R * M)
    acc_sum = 0.0
    do_sum = 0.0
    cr = float('inf')
    nom_sum = 0
    ron_sum = 0.0

    for i in range(N):
        ray_sim = sim_values[i]
        # Find global max on this ray
        max_idx = argmax(ray_sim)
        T_max = samples[i][max_idx]
        S_max = ray_sim[max_idx]

        # ACC
        acc_sum += norm(T_gs, T_max) ** 2

        # CR: distance to closest min
        min_idx = argmin(ray_sim)
        T_min = samples[i][min_idx]
        dist_to_min = norm(T_max, T_min)
        if dist_to_min < cr:
            cr = dist_to_min

        # DO(r), NOM(r), RON(r) for r = delta
        r = delta
        k = 1
        # DO(r): average change near max
        if max_idx + k < len(ray_sim):
            change = abs(S_max - ray_sim[max_idx + k])
            do_sum += change

        # NOM(r): count local maxima at distance r
        if max_idx + k < len(ray_sim):
            prev = ray_sim[max_idx + k - 1] if max_idx + k - 1 >= 0 else -float('inf')
            next_val = ray_sim[max_idx + k + 1] if max_idx + k + 1 < len(ray_sim) else -float('inf')
            if ray_sim[max_idx + k] > prev and ray_sim[max_idx + k] > next_val:
                nom_sum += 1

        # RON(r): average positive gradient within r
        if max_idx + k < len(ray_sim):
            grad = (ray_sim[max_idx + k] - S_max) / r
            if grad > 0:
                ron_sum += grad

    acc = sqrt(acc_sum / N)
    do_r = do_sum / N
    nom_r = nom_sum / N
    ron_r = ron_sum / N
    return {"ACC": acc, "DO(r)": do_r, "CR": cr, "NOM(r)": nom_r, "RON(r)": ron_r}
```

**Pitfalls:**
- If no gold standard parameters are available, approximate parameters obtained from the registration method itself are used instead [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The protocol was proposed by Skerl et al. [S1, unofficial]. It is used to evaluate the performance of various similarity measures (e.g., Mutual Information, Tsallis Mutual Information) on synthetic data, such as a kidney volume translated and rotated by known parameters for preoperative planning applications [S1, unofficial].

## Sources
[S1] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)
