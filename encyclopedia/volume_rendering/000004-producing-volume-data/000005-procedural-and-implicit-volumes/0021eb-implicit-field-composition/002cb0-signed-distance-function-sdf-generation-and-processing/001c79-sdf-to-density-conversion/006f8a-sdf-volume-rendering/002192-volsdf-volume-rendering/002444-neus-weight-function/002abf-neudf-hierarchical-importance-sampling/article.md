# NeUDF Hierarchical Importance Sampling

Also called: NeUDF sampling, ws(t)

## Overview
NeUDF Hierarchical Importance Sampling is a two-stage ray sampling strategy for Unsigned Distance Function (UDF) volume rendering that establishes a baseline distribution and then refines it using a view-invariant density derived from the UDF values [S1]. Unlike [Naive UDF Solution (NeuS-based)](6015-naive-udf-solution-neus-based.md) which relies on uniform or simple heuristic sampling, this method concentrates samples based on the UDF value to improve sampling efficiency [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$; a UDF network $f(\mathbf{x})$; a transformation function $\Psi$; a monotonic density function $\zeta_s$; a position mapping $p(t)$; $N_{init}=64$ initial samples; $N_{imp}=64$ importance samples; and a mask flag indicating background handling [S1].
*   **Output:** A set of 128 sample points $\{t_i\}_{i=0}^{127}$ along the ray and their corresponding normalized sampling weights $\{w_s''(t_i)\}$ [S1]. If no masks are provided, 32 additional points are returned [S1].

**Data Structures:**
Not given in the sources.

**Steps:**

1.  **Uniform Initialization:** Sample $N_{init}=64$ points uniformly along the ray within the bounding volume [S1].
2.  **Density Calculation:** For each sample point $t_i$, compute the position $p(t_i)$ and apply the transformation $\Psi$ to obtain $\Psi(p(t_i))$ [S1]. Compute the view-invariant sampling density $\tau_s(t_i)$ using the monotonically decreasing function $\zeta_s$:
    $$ \tau_s(t_i) = \zeta_s(\Psi(p(t_i))) $$
    The function $\zeta_s$ satisfies $\zeta_s(d) > 0$ and $\zeta'_s(d) < 0$ for all $d > 0$, ensuring higher density for smaller distances [S1].
3.  **Base Weight Computation:** Compute the unnormalized sampling weight $w_s(t_i)$ for each point using the volume rendering accumulation formula:
    $$ w_s(t_i) = \tau_s(t_i) e^{-\int_0^{t_i} \tau_s(s) ds} $$
    In discrete form, the integral is computed cumulatively from the ray origin [G].
4.  **Neighbor Maximization:** Modify the weights to prevent local minima from suppressing valid samples. For each $i$, compute the modified weight $w'_s(t_i)$:
    $$ w'_s(t_i) = \max\{w_s(t_{i+k}) \mid k \in \{-1, 0, 1\}\} $$
    This takes the maximum of the current weight and its immediate neighbors [S1].
5.  **Normalization:** Normalize the modified weights so they sum to one:
    $$ w_s''(t_i) = \frac{w'_s(t_i)}{\sum_{j=0}^{n-1} w'_s(t_j)} $$
    This yields the importance sampling distribution for the second stage [S1].
6.  **Importance Sampling:** Conduct importance sampling twice, each time selecting 32 points according to the distribution $w_s''(t)$, yielding 64 additional points [S1].
7.  **Boundary Handling:** If no masks are provided, randomly sample 32 points outside the unit sphere to represent the background scene [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def neudf_hierarchical_sampling(ray_origin, ray_direction, psi_func, zeta_s_func, num_init=64, num_imp=64, use_mask=True):
    # Step 1: Uniform initialization
    t_uniform = sorted([random.uniform(0.0, 1.0) for _ in range(num_init)])
    
    # Step 2 & 3: Density and base weight computation
    densities = []
    for t in t_uniform:
        pos = [ray_origin[j] + t * ray_direction[j] for j in range(3)]
        transformed = psi_func(pos)
        tau = zeta_s_func(transformed)
        densities.append(tau)
        
    weights_s = []
    cum_integral = 0.0
    for i, tau in enumerate(densities):
        w_s = tau * math.exp(-cum_integral)
        weights_s.append(w_s)
        if i < len(densities) - 1:
            dt = t_uniform[i+1] - t_uniform[i]
            cum_integral += tau * dt
            
    # Step 4: Neighbor maximization
    weights_prime = []
    for i in range(num_init):
        max_w = weights_s[i]
        if i > 0:
            max_w = max(max_w, weights_s[i-1])
        if i < num_init - 1:
            max_w = max(max_w, weights_s[i+1])
        weights_prime.append(max_w)
        
    # Step 5: Normalization
    sum_weights = sum(weights_prime)
    weights_norm = [w / sum_weights for w in weights_prime]
    
    # Step 6: Importance sampling (two rounds of 32 points each)
    t_imp = []
    for _ in range(2):
        cdf = []
        acc = 0.0
        for w in weights_norm:
            acc += w
            cdf.append(acc)
        for _ in range(32):
            r = random.random()
            idx = 0
            while idx < len(cdf) - 1 and cdf[idx] < r:
                idx += 1
            # Generate new point near selected index [G]
            t_new = t_uniform[idx] + random.uniform(-0.01, 0.01)
            t_new = max(0.0, min(1.0, t_new))
            t_imp.append(t_new)
            
    all_t = t_uniform + t_imp
    
    # Step 7: Boundary handling
    if not use_mask:
        for _ in range(32):
            theta = random.uniform(0, 2 * math.pi)
            phi = random.uniform(0, math.pi)
            r = 1.0 + random.uniform(0.1, 0.5)
            bg_pos = [r * math.sin(phi) * math.cos(theta),
                      r * math.sin(phi) * math.sin(theta),
                      r * math.cos(phi)]
            dist = math.sqrt(sum((bg_pos[j] - ray_origin[j])**2 for j in range(3)))
            all_t.append(dist)
            
    return all_t
```

**Parameters:**
*   `num_init`: 64 (initial uniform samples) [S1].
*   `num_imp`: 64 (total importance samples, split into two rounds of 32) [S1].
*   `zeta_s`: Monotonically decreasing function with $\zeta_s(d) > 0$ and $\zeta'_s(d) < 0$ [S1].
*   `Psi`: Transformation function applied to position or UDF values [S1].

**Edge Cases:**
*   **No Mask:** Requires 32 extra random samples outside the unit sphere for background representation [S1].
*   **Degenerate UDF:** The condition $\zeta'_s(d) < 0$ ensures density remains positive and decreases with distance, preventing singularities at large distances [S1].

## Subtopics

### [Importance Points Sampling](5914-importance-points-sampling.md)
Provides the specific mathematical formulation for the sampling density $\tau_s(t)$ used in the second stage of the hierarchy. It sets itself apart by distributing weights *before* intersection points to balance Eikonal loss gradients, unlike the parent method which focuses on the hierarchical refinement structure itself.

## Operating characteristics
*   **Complexity:** $O(N)$ per ray where $N=128$ (or 160 with background) [S1].
*   **Performance:** The two-stage approach (64 + 64) provides a balance between computational cost and sampling quality [S1].
*   **Limitations:** Requires careful tuning of $\zeta_s$ and $\Psi$ [S1].

## Background
NeUDF Hierarchical Importance Sampling was introduced in the NeUDF paper (2023) to address the challenges of training Unsigned Distance Fields with volume rendering [S1].

## Sources
[S1] NeUDF: Leaning Neural Unsigned Distance Fields with Volume Rendering, https://doi.org/10.1109/cvpr52729.2023.00031, fetched 2026-10-26
