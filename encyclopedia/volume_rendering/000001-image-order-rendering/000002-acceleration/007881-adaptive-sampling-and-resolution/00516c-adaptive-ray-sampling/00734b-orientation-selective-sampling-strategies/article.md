# Orientation-Selective Sampling Strategies

Also called: Steerable Pyramid Sampling Strategies

## Overview
Orientation-Selective Sampling Strategies are a set of techniques for sampling orientation bins in steerable pyramid volume rendering, balancing rendering quality and performance by culling or sampling based on the alignment between the ray direction and the bin's orientation [S1]. Unlike sibling methods that adapt to spatial complexity or depth, this approach exploits the angular selectivity of Gabor kernels, where contribution decays rapidly as the ray deviates from the kernel's preferred orientation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray direction vector $\vec{v}$, number of orientation bins $K$, orientation vectors for each bin $\mathbf{o}_i$ (where $i \in \{1, \dots, K\}$), central frequency $f_0$, alignment threshold $\delta$, decay rate parameter $\gamma$ (if applicable to specific variants), and power-law bounds $a, b$ with exponent parameter $\beta$ [S1].
*   **Output:** A subset of orientation bins to render, or a single sampled bin with an associated weight [S1].

**Data Structures:**
*   **Orientation Bins:** An array of $K$ unit vectors $\mathbf{o}_i$ [S1].
*   **Alignment Values:** An array of scalar values $a_i$ for each bin [S1].
*   **Weights:** An array of scalar values $w_i$ for each bin [S1].

**Formulas:**
The alignment between the ray direction $\vec{v}$ and an orientation bin $\mathbf{o}_i$ is defined as:
$$ a_i = |\vec{v} \cdot \mathbf{o}_i| $$
The contribution weight for each bin is calculated as:
$$ w_i = \exp\left(-\frac{f_0^2 a_i^2}{2}\right) $$
The total weight is:
$$ W = \sum_{i=1}^{K} w_i $$
All formulas are defined in [S1].

**Sampling Strategies:**
The following strategies determine which bins are rendered and their associated weights [S1]. Let $K$ be the total number of bins.

1.  **Deterministic:** Renders all $K$ orientation bins with no culling [S1]. Sampling probability is undefined, weight is $1$ [S1].
2.  **Threshold Culling:** Renders only bins where $a_i \leq \delta$ (perpendicular enough) [S1]. Sampling probability is undefined, weight is $1$ [S1]. Lower $\delta$ results in more aggressive culling [S1].
3.  **Uniform Sampling:** Uniformly samples one orientation bin [S1]. Sampling probability is $K^{-1}$, weight is $K$ [S1].
4.  **Importance Sampling:** Samples bins proportionally to their contribution weight $w_i$ [S1]. Sampling probability is $w_i/W$, weight is $W/w_i$ [S1].
5.  **Threshold + Uniform:** Renders all bins with $a_i \leq \delta$; uniformly samples one bin with $a_i > \delta$ [S1]. Let $N_{\text{above}}$ be the per-ray count of bins with $a_i > \delta$ [S1]. Sampling probability is $N_{\text{above}}^{-1}$, weight is $N_{\text{above}}$ [S1]. In Threshold + Control Variate mode, below-threshold bins have weight $1$ [S1].
6.  **Power-law Weighted:** Samples proportionally to a tuned power-law function [S1]. Sampling probability is $x^{(1-\beta)^{-1}}$, weight is $(b^{(1-\beta)} - a^{(1-\beta)})^{-1}$ [S1].
7.  **Uniform + Control Variate:** Uses Gaussians as a control variate; samples remaining levels uniformly [S1]. Let $P$ be the number of frequency levels considered in the uniform part [S1]. Sampling probability is $(P-1)^{-1}$, weight is $P-1$ [S1].
8.  **Power-law + Control Variate:** Uses Gaussians as a control variate; others sampled via power-law [S1]. Sampling probability is $x^{(1-\beta)^{-1}}$, weight is $(b^{(1-\beta)} - a^{(1-\beta)})^{-1}$ [S1].
9.  **Power-law + CV (Accum.):** Samples level $k$ via power-law; renders all levels $0$ to $k$ [S1]. Sampling probability is $x^{(1-\beta)^{-1}}$, weight is $(1 - (j/\beta)^{1-\beta})^{-1}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def dot(a, b):
    """Computes the dot product of two vectors."""
    return sum(x * y for x, y in zip(a, b))

def uniform_int(low, high):
    """Returns a uniformly distributed integer in [low, high] inclusive."""
    return low + int(random.random() * (high - low + 1))

def categorical_sample(probs):
    """Samples an index proportional to probs using cumulative sum."""
    r = random.random()
    cumulative = 0.0
    for i, p in enumerate(probs):
        cumulative += p
        if r < cumulative:
            return i
    return len(probs) - 1

def power_law_sample(a, b, beta):
    """Samples x from p(x) proportional to x^((1-beta)^-1) on [a, b].
    Sources do not specify how x, a, b are derived or mapped.
    Implements standard inverse CDF sampling for p(x) ~ x^alpha [G]."""
    alpha = (1.0 - beta) ** -1
    u = random.random()
    # CDF for p(x) ~ x^alpha on [a,b] is F(x) = (x^(alpha+1) - a^(alpha+1)) / (b^(alpha+1) - a^(alpha+1))
    # Inverse: x = (a^(alpha+1) + u * (b^(alpha+1) - a^(alpha+1))) ^ (1/(alpha+1))
    exponent = 1.0 / (alpha + 1.0)
    return (a ** (alpha + 1.0) + u * (b ** (alpha + 1.0) - a ** (alpha + 1.0))) ** exponent

def sample_orientation_selective(alignments, weights, strategy, delta, K, beta, a_bound, b_bound, P):
    """Selects bins to render based on the strategy. Returns list of (bin_index, weight)."""
    rendered = []
    
    if strategy == "Deterministic":
        for i in range(K):
            rendered.append((i, 1.0))
            
    elif strategy == "Threshold Culling":
        for i, a in enumerate(alignments):
            if a <= delta:
                rendered.append((i, 1.0))
                
    elif strategy == "Uniform Sampling":
        idx = uniform_int(0, K - 1)
        rendered.append((idx, K))
        
    elif strategy == "Importance Sampling":
        total_w = sum(weights)
        if total_w == 0:
            idx = uniform_int(0, K - 1)
            rendered.append((idx, K))
        else:
            probs = [w / total_w for w in weights]
            idx = categorical_sample(probs)
            rendered.append((idx, total_w / weights[idx]))
            
    elif strategy == "Threshold + Uniform":
        for i, a in enumerate(alignments):
            if a <= delta:
                rendered.append((i, 1.0))
        above_indices = [i for i, a in enumerate(alignments) if a > delta]
        N_above = len(above_indices)
        if N_above > 0:
            idx = uniform_int(0, N_above - 1)
            rendered.append((above_indices[idx], N_above))
            
    elif strategy == "Power-law Weighted":
        x = power_law_sample(a_bound, b_bound, beta)
        prob = x ** ((1.0 - beta) ** -1)
        weight = (b_bound ** (1.0 - beta) - a_bound ** (1.0 - beta)) ** -1
        # Map sampled x to a bin index (implementation depends on specific binning scheme)
        idx = uniform_int(0, K - 1)
        rendered.append((idx, weight))
        
    elif strategy == "Uniform + Control Variate":
        if P >= 2:
            idx = uniform_int(0, P - 2)
            rendered.append((idx, P - 1))
        else:
            rendered.append((0, 1.0))
            
    elif strategy == "Power-law + Control Variate":
        x = power_law_sample(a_bound, b_bound, beta)
        prob = x ** ((1.0 - beta) ** -1)
        weight = (b_bound ** (1.0 - beta) - a_bound ** (1.0 - beta)) ** -1
        idx = uniform_int(0, K - 1)
        rendered.append((idx, weight))
        
    elif strategy == "Power-law + CV (Accum.)":
        x = power_law_sample(a_bound, b_bound, beta)
        prob = x ** ((1.0 - beta) ** -1)
        # j is typically the current level index; implementation depends on level traversal order
        j = 0 
        weight = (1.0 - (j / beta) ** (1.0 - beta)) ** -1
        rendered.append((j, weight))
        
    return rendered
```

**Parameters:**
*   $K$: Number of orientation bins [S1].
*   $\delta$: Alignment threshold for culling [S1].
*   $\gamma$: Decay rate parameter [S1]. (Note: $\gamma$ is listed in the source parameters but does not appear in the provided weight or strategy formulas, which rely on $f_0$.)
*   $f_0$: Central frequency of the Gabor kernel [S1].
*   $P$: Number of frequency levels considered in the uniform control variate part [S1].
*   $a, b$: Bounds for the power-law sampling domain [S1].
*   $\beta$: Power-law exponent parameter [S1].

**Edge Cases and Pitfalls:**
*   **Degenerate Culling:** Lower thresholds for $\delta$ result in more aggressive dropping of orientation bins, eventually degenerating into simply integrating the highest contributing one [S1].
*   **High $f_0$:** Volumes with high $f_0$ benefit from threshold culling due to high orientation selectivity, as the weight $w_i$ decays rapidly with $a_i$ [S1].
*   **Zero Weights:** If all $w_i$ are zero (e.g., $f_0=0$ or numerical underflow), importance sampling must fall back to uniform sampling to avoid division by zero [G].

## Subtopics

### [Stochastic Orientation-selective Path Tracing](22760-stochastic-orientation-selective-path-tracing.md)
Applies importance sampling to angular bins, stochastically selecting orientations proportional to their contribution to reduce traversal time, trading increased variance for reduced intersections.

## Operating characteristics
*   **Memory Complexity:** $O(K)$ to store orientation bins and alignments [S1].
*   **Performance:** Volumes with high $f_0$ (high orientation selectivity) benefit most from threshold culling, as many bins can be safely culled [S1].
*   **Strengths:** Direct trade-off between quality and performance via $\delta$ [S1]. Effective for anisotropic volumes [S1].
*   **Limitations:** Deterministic culling introduces bias [S1]. Requires careful tuning of $\delta$ and $f_0$ [S1].

## Background
Originating from the "Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering" paper, these strategies leverage the properties of steerable pyramids and Gabor kernels for volume rendering [S1]. The method was developed to address the computational cost of rendering all orientation bins by exploiting the fact that Gabor kernels are highly selective to orientation relative to the ray direction [S1].

## Sources
[S1] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27
