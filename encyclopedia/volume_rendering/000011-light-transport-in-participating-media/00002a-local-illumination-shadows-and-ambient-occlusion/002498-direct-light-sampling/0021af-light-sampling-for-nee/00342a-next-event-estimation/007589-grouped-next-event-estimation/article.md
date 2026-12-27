# Grouped Next Event Estimation

Also called: Double Summation Sampling, Next Event Selection, Weighted Reservoir Sampling for Next Event

## Overview
Grouped Next Event Estimation is a Monte Carlo light transport optimization that selects the next interaction kernel $j$ for a current kernel $i$ by grouping kernels and sampling hierarchically [S1]. It solves the $O(N^2)$ complexity of constructing the full probability matrix for next event estimation by rewriting the single summation of light transport interactions into a double summation over groups and kernels, enabling importance sampling at the group level [S1]. It builds on [Next Event Estimation](7209-next-event-estimation.md) and differs from [Importance-Sampled Next Event Estimation](7684-importance-sampled-next-event-estimation.md) by explicitly clustering kernels to reduce the search space complexity, and from [Random-Walk Subsurface Scattering](9028-random-walk-subsurface-scattering.md) by focusing on direct light sampling selection rather than path traversal.

## How it works
**Inputs:** A set of $N$ kernels, where each kernel $i$ has a position $\mathbf{p}_i$, normal $\mathbf{n}_i$, and current estimated incoming radiance $\mathbf{B}_i^c$ [S1]. A preset number of groups $G$ [S1].
**Outputs:** An index $j$ representing the selected next event kernel for kernel $i$ [S1].

**Data Structures:**
1.  **Kernel List:** Array of size $N$. Each element stores:
    *   $\mathbf{p}_i \in \mathbb{R}^3$: Position.
    *   $\mathbf{n}_i \in \mathbb{R}^3$: Normal direction.
    *   $\mathbf{B}_i^c \in \mathbb{R}^3$: Incoming radiance (RGB) [S1].
2.  **Group Cluster:** Array of size $G$. Each element stores:
    *   $\mathbf{c}_g \in \mathbb{R}^3$: Averaged central point of kernels in group $g$.
    *   $\mathbf{n}_g \in \mathbb{R}^3$: Averaged normal direction of kernels in group $g$.
    *   $R_g \in \mathbb{R}$: Summed current estimation of outgoing radiance (scalar proxy) for importance weighting [S1].
    *   Indices: List of kernel indices belonging to group $g$ [S1].

**Steps:**

1.  **Grouping (Clustering):**
    Group the $N$ kernels into $G$ groups using K-Means clustering [S1]. The features used for clustering are the averaged central points ($\mathbf{p}_i$), normal directions ($\mathbf{n}_i$), and the summed current estimation of outgoing radiance for each kernel [S1]. This creates a spatial and radiance-based hierarchy [S1].

2.  **Probability Approximation:**
    For a given kernel $i$, the unnormalized probability $p_j$ of selecting kernel $j$ is approximated by:
    $$
    p_j \propto \text{clamp}(\mathbf{B}_j^{c(t)T} Y) \frac{|\mathbf{n}_i \cdot \omega_I| |\mathbf{n}_j \cdot \omega_I|}{\|\mathbf{p}_j - \mathbf{p}_i\|_2^2}
    $$
    Where:
    *   $\text{clamp}(\cdot)$ converts the RGB channel values of the incoming radiance approximation into a single scalar [S1]. In the forward pass, this is the converted illumination from the RGB color space [S1]. In gradient calculation, the norm of gradients for all three channels is used [S1].
    *   $\mathbf{B}_j^{c(t)}$ is the incoming radiance estimate for kernel $j$ at time/iteration $t$ [S1].
    *   $Y$ is the basis function [S1].
    *   $\omega_I$ is the incident direction [S1].
    *   $\mathbf{n}_i, \mathbf{n}_j$ are the normals of kernels $i$ and $j$ [S1].
    *   $\mathbf{p}_i, \mathbf{p}_j$ are the positions [S1].
    *   The term $\frac{|\mathbf{n}_i \cdot \omega_I| |\mathbf{n}_j \cdot \omega_I|}{\|\mathbf{p}_j - \mathbf{p}_i\|_2^2}$ serves as a rough estimate of the geometric decay and visibility [S1].

3.  **Hierarchical Sampling:**
    To avoid $O(N^2)$ complexity of calculating $p_j$ for all $j$, the method samples in two stages [S1]:
    *   **Stage 1: Group Selection.** Sample a group $g$ from the $G$ groups [S1]. The probability of selecting group $g$ is proportional to its aggregated importance (derived from the summed outgoing radiance and spatial proximity factors) [S1].
    *   **Stage 2: Kernel Selection.** Within the selected group $g$, sample a specific kernel $j$ based on the unnormalized probability $p_j$ defined in Step 2 [S1].

4.  **Online Streaming Weighted Sampling:**
    When sampling $j \sim p_j$ within a group, the algorithm uses online streaming weighted sampling (specifically weighted reservoir sampling [Chao 1982]) [S1]. This allows sampling $j$ based on $p_j$ without seeing all probabilities simultaneously or knowing the normalization factor in advance [S1]. The algorithm streams each kernel $i$ with its calculated unnormalized $p_j$ for every other kernel only once [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def clamp_rgb_to_scalar(rgb_vector):
    """Converts RGB vector to a scalar. Forward pass uses sum of components [G]."""
    return sum(rgb_vector)

def calculate_unnormalized_prob(kernel_i, kernel_j, omega_I):
    """Calculates p_j proportional to Eqn 26 [S1]."""
    dist_sq = sum((kernel_i.pos[k] - kernel_j.pos[k])**2 for k in range(3))
    if dist_sq == 0:
        return 0.0
    
    dot_ni = abs(sum(kernel_i.normal[k] * omega_I[k] for k in range(3)))
    dot_nj = abs(sum(kernel_j.normal[k] * omega_I[k] for k in range(3)))
    
    geometric_factor = (dot_ni * dot_nj) / dist_sq
    radiance_scalar = clamp_rgb_to_scalar(kernel_j.incoming_radiance)
    
    return radiance_scalar * geometric_factor

def weighted_reservoir_sampling_single_pass(items_with_weights):
    """Implements weighted reservoir sampling for a single selection [S1]."""
    if not items_with_weights:
        return None
    
    total_weight = sum(w for _, w in items_with_weights)
    if total_weight == 0:
        return items_with_weights[0][0]
        
    r = random.uniform(0, total_weight)
    current_sum = 0
    for item, weight in items_with_weights:
        current_sum += weight
        if current_sum >= r:
            return item
    return items_with_weights[-1][0]

def grouped_next_event_estimation(kernels, groups, kernel_i, omega_I):
    """Selects next event kernel j for kernel i using grouped NEE [S1]."""
    group_weights = []
    for g in groups:
        w = sum(sum(k.incoming_radiance) for k in g.members)
        group_weights.append(w)
        
    selected_group = weighted_reservoir_sampling_single_pass(
        [(g, w) for g, w in zip(groups, group_weights)]
    )
    
    candidates = []
    for k in selected_group.members:
        if k == kernel_i:
            continue
        prob = calculate_unnormalized_prob(kernel_i, k, omega_I)
        candidates.append((k, prob))
        
    if not candidates:
        return None
        
    return weighted_reservoir_sampling_single_pass(candidates)
```

**Edge Cases and Pitfalls:**
*   **Zero Distance:** If $\|\mathbf{p}_j - \mathbf{p}_i\|_2^2 = 0$, the probability calculation divides by zero. The pseudocode handles this by returning 0.0.
*   **Visibility:** The method uses a rough geometric decay estimate. Actual visibility $V_{ji}$ is not explicitly calculated in the probability selection step to maintain efficiency, which may lead to selecting occluded kernels. The shadow ray test (from parent NEE) handles this later [S1].
*   **Gradient Calculation:** When computing gradients, the `clamp` function must use the norm of gradients for all three channels, not just the forward pass illumination conversion [S1].

## Operating characteristics
**Time Complexity:** The complexity is reduced from $O(N^2)$ to $O(N\sqrt{N})$, where $N$ is the number of kernels [S1]. This is achieved by rewriting the single summation into a double summation (a tree of depth 2) [S1].
**Memory Complexity:** Requires storing group structures ($O(N)$ for kernel data + $O(G)$ for group metadata) [S1].
**Strengths:** Significantly reduces computational cost for large numbers of kernels ($N$) [S1]. Enables importance sampling at a coarser group level [S1].
**Limitations:** Approximation of probability ignores explicit visibility and BRDF response in the selection phase [S1]. Non-binary visibility means radiance cannot be fully aggregated per group, requiring per-kernel calculation within the group [S1].
**When to use:** When $N$ (number of kernels/surfels) is large, and $O(N^2)$ next event estimation is a bottleneck [S1]. Suitable for differentiable rendering where gradients are needed [S1].
**When not to use:** When high accuracy in direct light sampling probability is critical and visibility is complex, as the geometric approximation may be insufficient [S1].

## Background
Originated in the context of differentiable light transport with Gaussian surfels [S1]. It draws inspiration from many-lights rendering [Walter et al. 2005; Yuksel 2019] but differs from hierarchical radiosity methods [Aupperle and Hanrahan 1993; Hanrahan et al. 1991] where transmitted radiance is assumed identical for group elements [S1]. In this method, transmitted radiance is calculated per kernel due to non-binary visibility [S1]. It is used in the solving procedure for efficient relighting and geometry reconstruction, providing an unbiased estimation unlike classical iterative radiosity methods [S1].

## Sources
[S1] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27
