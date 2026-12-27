# Density-guided Sample Filtering

Also called: Density-based Sample Culling

## Overview
Density-guided Sample Filtering is a rendering optimization that reduces the computational cost of volumetric appearance evaluation by culling sample points based on their contribution to the final image [S1, unofficial]. It improves GPU runtime without sacrificing visual quality by evaluating the expensive appearance network only at "valuable" points identified via a lightweight density model [S1, unofficial]. Unlike other sample culling methods that suffer from excessive branching or fail near object boundaries, this method fits the GPU execution model by using a priority queue to determine evaluation order [S1, unofficial].

## How it works
The method splits the computation into a cheap density estimation phase and an expensive appearance evaluation phase. It evaluates the density model $\pi_d$ densely along the ray to compute blending weights, then uses these weights to prioritize which samples require the full appearance MLP $\pi_c$ [S1, unofficial].

**Inputs and Outputs**
*   **Input:** Ray origin $o$, direction $d$, pre-computed feature grid $\psi$, density decoder $\pi_d$, appearance decoder $\pi_c$, number of samples $N$ per ray [S1, unofficial].
*   **Output:** Final pixel color $C(o, d)$ [S1, unofficial].

**Data Structures**
1.  **Feature Grid $\psi$:** A 3D texture storing view-independent features, accessed via hardware-supported trilinear interpolation [S1, unofficial].
2.  **Density Decoder $\pi_d$:** A single $4 \times 4$ fully-connected layer followed by a SoftPlus activation [S1, unofficial].
3.  **Appearance Decoder $\pi_c$:** A larger MLP taking features and view direction [S1, unofficial].
4.  **Priority Queue:** A max-heap storing tuples $(w_i, i)$, where $w_i$ is the blending weight and $i$ is the sample index [S1, unofficial].

**Formulas**
The density $\sigma_i$ for a sample $i$ is computed from its feature vector $f_i$:
$$ \sigma_i = \text{SoftPlus}(\pi_d(f_i)) $$
The blending weight $w_i$ is computed from $\sigma_i$ using standard volume rendering accumulation [G]. The final color is accumulated from evaluated samples:
$$ C(o, d) = \sum_{i=1}^{N} w_i c_i $$
where $c_i$ is the color output by $\pi_c$ [S1, unofficial].

**Parameters**
*   $\pi_d$ architecture: $4 \times 4$ fully-connected layer [S1, unofficial].
*   Activation: SoftPlus [S1, unofficial].
*   Aggregation density target: Used to terminate density evaluation early if the accumulated density is sufficient [S1, unofficial].

**Steps**
1.  Generate $N$ sample points along the ray $o, d$ [G].
2.  Fetch the feature vector $f_i$ from the grid $\psi$ for each sample [S1, unofficial].
3.  Evaluate $\pi_d(f_i)$ densely for all samples (or until an aggregation density target is met), requiring one texture fetch and five SIMD dot products per sample [S1, unofficial].
4.  Compute blending weights $w_i$ for all evaluated samples based on $\sigma_i$ [G].
5.  Build a priority queue of weight values $w_i$ along the ray [S1, unofficial].
6.  Extract samples from the priority queue in descending order of weight. For each extracted sample, fetch features (if not cached) and view direction, then evaluate the appearance MLP $\pi_c$ to get color $c_i$ [S1, unofficial].
7.  Accumulate the colors $c_i$ using their pre-computed weights $w_i$ to produce the final pixel color [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import heapq

def softplus(x):
    return math.log(1.0 + math.exp(x))

def dot_product(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def generate_samples(ray_o, ray_d, num_samples):
    return [ray_o + ray_d * (i + 0.5) / num_samples for i in range(num_samples)]

def trilinear_sample(grid, point):
    # Standard 3D trilinear interpolation of grid at point [G]
    return grid.sample(point)

def density_guided_filtering(ray_o, ray_d, feature_grid, pi_d_weights, pi_d_bias, pi_c, num_samples):
    # Step 1 & 2: Sample and fetch features
    samples = generate_samples(ray_o, ray_d, num_samples)
    features = [trilinear_sample(feature_grid, s) for s in samples]

    # Step 3: Dense density evaluation (4x4 FC + SoftPlus)
    densities = []
    for f in features:
        z = dot_product(f, pi_d_weights) + pi_d_bias
        densities.append(softplus(z))

    # Step 4: Compute weights (standard volume rendering accumulation) [G]
    weights = []
    transmittance = 1.0
    for d in densities:
        alpha = 1.0 - math.exp(-d)
        w = alpha * transmittance
        weights.append(w)
        transmittance *= (1.0 - alpha)

    # Step 5: Build priority queue (max-heap using negative weights)
    pq = []
    for i, w in enumerate(weights):
        heapq.heappush(pq, (-w, i))

    # Step 6: Filtered appearance evaluation
    colors = [None] * num_samples
    while pq:
        neg_w, i = heapq.heappop(pq)
        if colors[i] is None:
            colors[i] = pi_c(features[i], ray_d)

    # Step 7: Compositing
    final_color = [0.0, 0.0, 0.0]
    for i in range(num_samples):
        if colors[i] is not None:
            for c in range(3):
                final_color[c] += weights[i] * colors[i][c]
    return final_color
```

**Edge Cases and Pitfalls**
*   **Boundary Rays:** Other culling methods fail for rays close to object boundaries; this method is robust [S1, unofficial].
*   **Multiple Intersections:** Other methods fail for rays with multiple major intersections; this method handles them via the priority queue [S1, unofficial].
*   **GPU Branching:** Excessive branching in culling logic degrades GPU performance; this method avoids branching by using a priority queue and sequential evaluation [S1, unofficial].
*   **Free Space Artifacts:** Using only photometric loss can cause artifacts in free space; weight regularization is recommended to encourage zero weights or consolidated weights [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Density evaluation is $O(N)$ for all samples [S1, unofficial]. Appearance evaluation is $O(K)$ where $K \le N$ is the number of "valuable" points [S1, unofficial]. Priority queue construction complexity is Not given in the sources.
*   **Memory Complexity:** Requires storage for features, densities, weights, and the priority queue. $O(N)$ space [S1, unofficial].
*   **Performance:** Significantly improves render performance on GPU hardware by reducing the number of expensive MLP evaluations [S1, unofficial].
*   **Strengths:** Fits GPU execution model (low branching), robust near boundaries and multiple intersections, maintains high quality [S1, unofficial].
*   **Limitations:** Requires extra pass for density evaluation and weight computation [S1, unofficial].

## Background
Density-guided Sample Filtering was introduced in the context of "Neural Assets," a system for volumetric object capture and rendering for interactive environments [S1, unofficial]. It addresses the bottleneck of evaluating large neural networks for every sample point in volume rendering [S1, unofficial]. The method was designed to be transpiled into efficient shader code (HLSL/GLSL) for integration into render and game engines [S1, unofficial].

## Sources
[S1] Neural Assets: Volumetric Object Capture and Rendering for Interactive Environments, https://core.ac.uk/download/552466290.pdf, fetched 2026-10-30 (unofficial)
