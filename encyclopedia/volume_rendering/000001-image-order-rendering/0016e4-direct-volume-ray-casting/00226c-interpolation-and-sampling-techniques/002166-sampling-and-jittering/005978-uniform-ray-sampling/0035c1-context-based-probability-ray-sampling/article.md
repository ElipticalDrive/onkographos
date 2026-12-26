# Context-based Probability Ray Sampling

Also called: Context-based probability distribution sampling, Probability-based sampling function, context-based ray allocation, probability sampling

## Overview
Context-based Probability Ray Sampling is a non-uniform ray sampling strategy that allocates more rays to image regions with high visual complexity (edges, texture) and fewer rays to trivial regions (uniform backgrounds) [S1]. It differs from [Uniform Ray Sampling](1261-uniform-ray-sampling.md) by sampling more rays in areas with large probability (complex shapes/colors) and fewer rays in trivial areas (white background, walls, floors) rather than uniformly [S1].

## How it works
**Inputs:**
- Input image $I_i$ with height $H_i$ and width $W_i$ [S1].
- Color channel data $c(x, y)$ for each pixel [S1].
- Threshold parameter $s$ [S1].

**Outputs:**
- A set of rays $r_i(u, v)$ sampled from pixel coordinates $(u, v)$ according to a probability distribution [S1].

**Data Structures:**
- A 2D probability map $g'(u, v)$ of size $H_i \times W_i$, normalized to $[0, 1]$ [S1].
- A cumulative distribution function (CDF) derived from $g'(u, v)$ for sampling [G].

**Steps:**
1. **Compute Local Mean Color:** For each pixel $(u, v)$, calculate the mean color $\bar{c}$ of the $3 \times 3$ patch centered at $(u, v)$ [S1]. The patch includes pixels $(x, y)$ where $x \in \{u-1, u, u+1\}$ and $y \in \{v-1, v, v+1\}$ [S1].
2. **Compute Standard Deviation (Context Metric):** Calculate the standard deviation $g(u, v)$ of the color values within the same $3 \times 3$ patch [S1]. This metric represents the local color variance, where high values indicate edges or texture and low values indicate uniform areas [S1].
3. **Normalize and Clamp:** Normalize $g(u, v)$ to the interval $[0, 1]$ and apply a lower-bound clamp to prevent trivial areas from receiving zero rays [S1].
4. **Sample Rays:** Generate rays $r_i(u, v)$ for pixel $(u, v)$ by sampling from the distribution $g'(u, v)$ [S1]. In practice, this involves constructing a CDF from $g'$ and using inverse transform sampling or stratified sampling to select ray origins or densities [G].

**Formulas:**
- Mean color: $\bar{c} = \frac{1}{9} \sum_{x,y} c(x, y)$, where $x \in \{u-1, u, u+1\}$ and $y \in \{v-1, v, v+1\}$ [S1].
- Context probability: $g(u, v) = \sqrt{\frac{1}{9} \sum_{x,y} [c(x, y) - \bar{c}]^2}$ [S1].
- Normalized probability: $g'(u, v) = \frac{\text{clamp}(g(u, v), s, \max(g))}{\max(g)}$, where $\text{clamp}(g(u, v), s, \max(g))$ replaces any value in $g(u, v)$ less than $s$ with $s$ and caps values above $\max(g)$ at $\max(g)$ [S1]. The result is distributed in $[0, 1]$ [S1].
- Ray sampling: $r_i(u, v) \sim g'(u, v)$ for $0 \le u < H_i$ and $0 \le v < W_i$ [S1].

**Parameters:**
- **Threshold $s$:** Ensures minimum ray allocation to avoid sampling too few rays in trivial areas [S1]. Typically $s = 0.01 \times \text{mean}(g(u, v))$ [S1].
- **Patch Size:** The spatial neighborhood scale used to calculate context information [S1]. The source primarily uses $3 \times 3$ but tests $5 \times 5, 7 \times 7, 9 \times 9, 11 \times 11$ [S1].
- **Context Metric:** The method uses Standard Deviation as the context metric [S1]. Alternatives tested include Entropy and Variance [S1].

**Edge Cases and Pitfalls:**
- **Boundary Pixels:** The formula requires neighbors outside the image for edge pixels [G]. The source does not specify padding; implementers must choose a strategy (e.g., zero, replicate, or reflect) [G].
- **Uniform Regions:** Without clamping $s$, uniform regions (e.g., white walls) would have $g(u, v) \approx 0$, leading to no rays being sampled and potential training instability [S1].
- **Metric Choice:** Standard Deviation was selected over tested alternatives (Entropy, Variance) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_probability_map(image, patch_size=3, threshold_factor=0.01):
    H, W, C = image.shape
    prob_map = np.zeros((H, W))
    half = patch_size // 2
    padded = np.pad(image, half, mode='reflect')  # [G]
    for u in range(H):
        for v in range(W):
            patch = padded[u:u+patch_size, v:v+patch_size, :]
            mean_c = np.mean(patch)
            std_c = np.std(patch)  # Matches sqrt(1/9 * sum((c-mean)^2))
            prob_map[u, v] = std_c
    max_g = np.max(prob_map)
    mean_g = np.mean(prob_map)
    s = threshold_factor * mean_g
    prob_map = np.clip(prob_map, s, max_g) / max_g  # [S1]
    return prob_map

def sample_rays(prob_map, num_rays):
    flat_probs = prob_map.flatten()
    flat_probs /= flat_probs.sum()  # [G]
    pixel_indices = np.random.choice(flat_probs.size, size=num_rays, p=flat_probs)  # [G]
    rays = np.unravel_index(pixel_indices, prob_map.shape)  # [G]
    return rays
```

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Measured Performance:** Evaluated on the Plenoxels radiance field method, it significantly improves performance over methods without probability sampling [S1]. Reduces training time by sampling fewer rays in trivial areas while maintaining accuracy in complex regions [S1]. Specific hardware, resolution, and scene configurations are not provided in the sources [S1].
- **Strengths:** Simple to implement; leverages existing image data; reduces computational load in low-information areas [S1].
- **Limitations:** Requires access to the input image context; may not adapt to 3D geometry changes that do not affect 2D image variance; boundary handling is ambiguous [G].

## Background
Originated in the paper "Fast Learning Radiance Fields by Shooting Much Fewer Rays" (2023) [S1]. The method was evaluated as an ablation study on the Plenoxels radiance field method to demonstrate the benefit of context-aware ray allocation [S1]. It addresses the inefficiency of uniform sampling in neural radiance fields by recognizing that not all pixels contribute equally to the reconstruction of complex 3D structures [S1].

## Sources
[S1] Fast Learning Radiance Fields by Shooting Much Fewer Rays, https://doi.org/10.1109/tip.2023.3267049, fetched 2026-10-26
