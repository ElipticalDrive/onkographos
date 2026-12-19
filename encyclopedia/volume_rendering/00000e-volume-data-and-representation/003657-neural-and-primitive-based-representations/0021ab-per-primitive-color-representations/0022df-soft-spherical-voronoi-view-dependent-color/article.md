# Soft Spherical Voronoi View-Dependent Color

Also called: SV View-Dependent Color, Soft Spherical Voronoi, Spherical Voronoi, Spherical Voronoi Representation

## Overview
Soft Spherical Voronoi (SV) is a view-dependent color model that partitions the directional domain into learnable regions with smooth boundaries, allowing a single primitive (e.g., surfel or Gaussian) to represent both broad diffuse shifts and sharp specular highlights [S1, S2, unofficial]. It differs from Spherical Gaussians (SG) and Spherical Betas (SB) by using a softmax-based soft partition that ensures well-defined gradients for all sites and avoids the ill-conditioned gradients and "competition" between overlapping kernels inherent in those methods [S2, unofficial]. Builds on [Per-Primitive Color Representations](2582-per-primitive-color-representations.md).

## How it works
**Inputs and Outputs**
*   **Input:** Viewing direction $\mathbf{d} \in \mathbb{R}^3$ (unit vector).
*   **Parameters:**
    *   Sites: $K$ unit vectors $\mathbf{s}_k \in S^2$ for $k=1 \dots K$.
    *   Colors: $K$ RGB vectors $\mathbf{c}_k \in \mathbb{R}^3$.
    *   Temperatures: $K$ scalar values $\tau_k > 0$.
*   **Output:** View-dependent color $\mathbf{f}_{SV}(\mathbf{d}) \in \mathbb{R}^3$.

**Data Structures**
The primitive stores three arrays of size $K$:
1.  `sites`: $(K, 3)$ float32 array of unit vectors $\mathbf{s}_k$.
2.  `colors`: $(K, 3)$ float32 array of RGB vectors $\mathbf{c}_k$.
3.  `temps`: $(K,)$ float32 array of temperatures $\tau_k$.

**Formula**
The color is computed as a weighted sum:
$$ \mathbf{f}_{SV}(\mathbf{d}) = \sum_{k=1}^K w_k(\mathbf{d}) \mathbf{c}_k $$
where the weight $w_k$ is defined by a softmax over dot products [S2, unofficial]:
$$ w_k(\mathbf{d}; \tau) = \frac{\exp(\tau_k \mathbf{s}_k \cdot \mathbf{d})}{\sum_{k'=1}^K \exp(\tau_k \mathbf{s}_{k'} \cdot \mathbf{d})} $$
Source [S1, unofficial] presents an alternative formulation using Euclidean distance on the sphere:
$$ w_k(\mathbf{d}) = \frac{\exp(-\tau_k \|\mathbf{s}_k - \mathbf{d}\|)}{\sum_{k'=1}^K \exp(-\tau_{k'} \|\mathbf{s}_{k'} - \mathbf{d}\|)} $$

**Parameters**
*   $\tau_k$: Temperature controlling sharpness. Low values ($\tau \approx 1$) produce smooth transitions and are easier to optimize; high values ($\tau \approx 25$) approach a hard Voronoi tessellation for sharp discontinuities [S2, unofficial]. Typical values cited are 1, 5, and 25 [S2, unofficial].
*   $K$: Number of sites. Not specified in the sources.

**Algorithm**
1.  Initialize `total_weight` = 0.0.
2.  Initialize array `exp_vals` of size $K$.
3.  For $k$ from 0 to $K-1$:
    a. Compute dot product: $dot = \mathbf{s}_k \cdot \mathbf{d}$ [S2, unofficial].
    b. Compute exponential: $exp\_val = \exp(\tau_k \times dot)$ [S2, unofficial].
    c. Store $exp\_val$ in `exp_vals[k]`.
    d. Add $exp\_val$ to `total_weight`.
4.  Initialize `color` vector $(0, 0, 0)$.
5.  For $k$ from 0 to $K-1$:
    a. Compute weight: $w_k = exp\_vals[k] / total\_weight$ [S2, unofficial].
    b. Add $w_k \times \mathbf{c}_k$ to `color` [S2, unofficial].
6.  Return `color`.

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_sv(d, sites, colors, temps):
    # d: (3,) viewing direction, assumed unit length [G]
    # sites: (K, 3) array of unit vectors s_k 
    # colors: (K, 3) array of RGB vectors c_k 
    # temps: (K,) array of temperatures tau_k > 0 
    K = len(sites)
    # Compute exponents and find max for numerical stability [G]
    exponents = [temps[k] * sum(sites[k][i] * d[i] for i in range(3)) for k in range(K)]
    max_exp = max(exponents)
    # Compute normalized weights directly to avoid overflow [G]
    total_weight = 0.0
    weights = [0.0] * K
    for k in range(K):
        weights[k] = math.exp(exponents[k] - max_exp)
        total_weight += weights[k]
    # Compute weighted color sum [S2, unofficial]
    color = [0.0, 0.0, 0.0]
    for k in range(K):
        w_k = weights[k] / total_weight
        for i in range(3):
            color[i] += w_k * colors[k][i]
    return color
```

**Edge Cases and Pitfalls**
*   **Numerical Stability:** When $\tau_k$ is large, $\exp(\tau_k \mathbf{s}_k \cdot \mathbf{d})$ may overflow [G].
*   **Zero Temperature:** $\tau_k$ must be strictly positive ($\tau_k > 0$) [S2, unofficial].
*   **Large K:** Evaluating all $K$ sites for every query is $O(K)$ and becomes a bottleneck if $K$ is large (e.g., thousands of sites for reflection probes) [S2, unofficial].

## Subtopics

### Cubemap-Based Acceleration
An optimization for large $K$ (e.g., reflection probes) that partitions the unit sphere using a low-resolution cubemap [S2, unofficial]. Each texel pre-assigns a fixed subset of candidate sites, restricting the softmax evaluation to this subset at runtime [S2, unofficial].

### Reflection Probes
SV is used as a learnable reflection probe taking reflected directions as input, leveraging its ability to model sharp specularities where Spherical Harmonics fail [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(K)$ per primitive per view direction, where $K$ is the number of sites [S2, unofficial].
*   **Memory Complexity:** $O(K)$ per primitive for storing sites, colors, and temperatures [S1, unofficial].
*   **Strengths:**
    *   Avoids ill-conditioned gradients and initialization sensitivity associated with SG and SB [S2, unofficial].
    *   Provides a stable parameterization for both diffuse and sharp specular effects [S2, unofficial].
    *   Soft boundaries prevent "competition" between overlapping kernels [S2, unofficial].
*   **Limitations:**
    *   Linear scaling with $K$ makes it expensive for high-fidelity reflection modeling without acceleration [S2, unofficial].
    *   Requires careful tuning of $\tau$ to balance optimization stability and sharpness [S2, unofficial].
*   **When to Use:** Suitable for view-dependent color in radiance fields (e.g., 3D Gaussian Splatting) where stable optimization is critical and sharp highlights are needed [S2, unofficial].

## Background
*   **Origin:** Introduced in "Spherical Voronoi: Directional Appearance as a Differentiable Partition of the Sphere" (2025) [S2, unofficial].
*   **Development:** Proposed to address limitations of Spherical Harmonics (SH), Spherical Gaussians (SG), and Spherical Betas (SB) in differentiable rendering, specifically regarding Gibbs ringing, optimization complexity, and inability to capture specular reflections [S2, unofficial].
*   **Usage:** Applied in 3D Gaussian Splatting for view-direction parameterization and as learnable reflection probes [S2, unofficial]. Also referenced in "Bake It Till You Make It" for surfel color modeling [S1, unofficial].

## Sources
[S1] Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting, https://doi.org/10.48550/arXiv.2607.13808, fetched 2026-10-29 (unofficial)
[S2] Spherical Voronoi: Directional Appearance as a Differentiable Partition of the Sphere, https://doi.org/10.48550/arXiv.2512.14180, fetched 2026-10-30 (unofficial)
