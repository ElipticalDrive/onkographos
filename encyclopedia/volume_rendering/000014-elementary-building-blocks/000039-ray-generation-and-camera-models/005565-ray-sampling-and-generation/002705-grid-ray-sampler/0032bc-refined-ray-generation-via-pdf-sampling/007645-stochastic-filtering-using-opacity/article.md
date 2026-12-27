# Stochastic Filtering Using Opacity

Also called: Importance Sampling Filtering

## Overview
Stochastic Filtering Using Opacity is a ray sampling refinement technique used in Explicit Radiance Field (ERF) reconstruction to reduce computational cost during optimization [S1, unofficial]. It filters a pre-sampled set of ray points by querying the Sparse Voxel Octree (SVO) for opacity estimates, then applies importance sampling to retain only the samples most likely to be near true scene surfaces [S1, unofficial]. It differs from [CDF-based Ray Resampling](20642-cdf-based-ray-resampling.md) by using a simple additive weight model ($c + o$) rather than cumulative distribution functions, and from its parent [Refined Ray Generation via PDF Sampling](6837-refined-ray-generation-via-pdf-sampling.md) by operating on a fixed budget of previously stratified samples rather than generating new samples from a PDF [G].

## How it works
**Inputs:**
- A set of limited ray sampling points $s'_{r,i}$ for ray $r$, resulting from a previous stratified sampling step [S1, unofficial].
- The current SVO geometry estimate [S1, unofficial].
- A user-defined constant $c$ [S1, unofficial].

**Outputs:**
- A further reduced set of ray sampling points $s''_{r,i}$ with count $N_{max,r} < N_{max}$ [S1, unofficial].

**Data Structures:**
- **SVO Opacity Query:** The SVO stores opacity values, accessed via 4D interpolation (spatial $x,y,z$ and temporal $t$) as defined in Eq. 5 of the source [S1, unofficial].
- **Sampling Weights:** A scalar weight $w_{s,r}(t_{i,k})$ is computed for each sample point at depth $t_{i,k}$ [S1, unofficial].

**Steps:**
1. **Opacity Query:** For each sample point $t_{i,k}$ in the limited set $s'_{r,i}$, query the SVO to obtain the opacity sample $o(t_{i,k})$ using 4D interpolation [S1, unofficial].
2. **Weight Calculation:** Compute the sampling weight for each point using the formula:
   $$w_{s,r}(t_{i,k}) = c + o(t_{i,k})$$
   where $w_{s,r}$ is the sampling weight for sample $k$ on ray $r$ at depth $t_{i,k}$, $c$ is a user-defined constant, and $o(t_{i,k})$ is the queried opacity sample [S1, unofficial].
3. **Importance Sampling:** Use the weights $w_{s,r}(t_{i,k})$ to perform importance sampling [S1, unofficial]. Select a subset of points $s''_{r,i} \subset s'_{r,i}$ such that the final count $N_{max,r}$ does not exceed the secondary budget limit [S1, unofficial]. Points with higher opacity (closer to surfaces) are preferentially retained [S1, unofficial].
4. **Radiance Retrieval:** Use the final reduced set $s''_{r,i}$ to retrieve outgoing SLF radiance samples from the SVO [S1, unofficial].

**Parameters:**
- **Constant $c$:** Set to $0.05$. This ensures that the entire ray is sampled at least infrequently, handling intermediate false free space regions where opacity is low but gradients are still needed [S1, unofficial].
- **Sample Budgets:**
  - $N_{max}$: Maximum samples per ray after initial stratified sampling. Typical value: $256$ [S1, unofficial].
  - $N_{max,r}$: Maximum samples per ray after stochastic filtering. Typical value: $32$ [S1, unofficial].
  - Samples per node edge length $\alpha$: Set to $8$ [S1, unofficial].

**Pitfalls:**
- **Gradient Noise:** Randomly skipping sampling points induces noise on loss gradients [S1, unofficial].
- **False Occluders:** This method helps avoid false occluders consistently blocking true surface points, which would otherwise result in missing gradients for correct reconstruction [S1, unofficial].
- **Optimization Only:** This stochastic limiting is primarily required to limit gradient computation costs during optimization [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
from bisect import bisect_left

def stochastic_filter_opacity(samples, svo, c, max_samples):
    """
    samples: list of sample points t_{i,k}
    svo: object with method query_opacity_4d(t) returning opacity o(t)
    c: float constant (typically 0.05)
    max_samples: int N_{max,r} (typically 32)
    Returns: reduced list of sample points s''_{r,i}
    """
    weights = []
    for t in samples:
        opacity = svo.query_opacity_4d(t)  # 4D interpolation per Eq. 5 [S1, unofficial]
        weights.append(c + opacity)
        
    n = len(samples)
    if n <= max_samples:
        return samples
        
    # Importance sampling: select subset proportional to weights without replacement
    selected_indices = weighted_sample_without_replacement(n, weights, max_samples)
    return [samples[i] for i in selected_indices]

def weighted_sample_without_replacement(n, weights, k):
    """Standard weighted random selection without replacement [G]"""
    indices = list(range(n))
    current_weights = list(weights)
    selected = []
    for _ in range(k):
        total = sum(current_weights)
        if total == 0:
            break
        r = random.uniform(0, total)
        cum = 0.0
        for i, w in enumerate(current_weights):
            cum += w
            if r <= cum:
                selected.append(indices[i])
                current_weights.pop(i)
                indices.pop(i)
                break
    return selected
```

## Subtopics

### Stochastic Filtering of Ray Sampling Points
This variant refers to the initial random subsampling step that occurs before opacity filtering [S1, unofficial]. It randomly selects a subset of stratified samples to fit within a budget $N_{max}$ [S1, unofficial]. It exploits the fact that Adam tracks gradient histories, allowing dense ray sampling to be deferred over multiple iterations [S1, unofficial]. Skipping points randomly induces gradient noise, but SGD is robust against it [S1, unofficial]. Crucially, it prevents false occluders from consistently occluding true surface points, which would cause missing gradients [S1, unofficial]. This step precedes the opacity-based filtering described in the main method [S1, unofficial].

## Operating characteristics
- **Parallel Processing & Memory:** Varying sample counts per ray are difficult to process in parallel, and storing shading and gradient data in limited GPU memory is challenging compared to a capped budget [S1, unofficial].
- **Performance:** Reduces the number of samples used for gradient computation from $N_{max}=256$ to $N_{max,r}=32$ per ray in typical configurations, lowering optimization cost [S1, unofficial].
- **Strengths:** Efficiently focuses computational resources on surface-proximate regions [S1, unofficial]. Handles false free space via the constant $c$ [S1, unofficial].
- **Limitations:** Introduces gradient noise [S1, unofficial]. Not suitable for final rendering where full sampling may be preferred for quality, though the source notes it is optional in that phase [S1, unofficial].

## Background
The method originates from the Explicit Radiance Field (ERF) reconstruction framework [S1, unofficial]. It was introduced to manage the high computational cost of gradient-based optimization by using explicit voxel structures (SVO) and stochastic sampling strategies [S1, unofficial]. The approach leverages the properties of the Adam optimizer to tolerate noisy gradients from subsampled rays [S1, unofficial].

## Sources
[S1] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
