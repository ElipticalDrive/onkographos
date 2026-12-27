# Spatiotemporal Importance Sampling

Also called: Spatiotemporal importance sampling strategy

## Overview
Spatiotemporal importance sampling is a strategy that assigns higher sampling probabilities to tissue pixels occluded by tools or exhibiting extensive motion ranges, and lower probabilities to stationary tissues, to improve convergence and efficiency [S1]. It addresses the challenge of tool occlusion and stationary tissue redundancy, which exacerbate learning complexity and reduce efficiency compared to uniform sampling [S1].

## How it works
**Inputs:**
- A sequence of $T$ frames, indexed $i=1 \dots T$ [S1].
- For each frame $i$, an image $I_i$ and a binary tool mask $M_i$ identifying occluded regions [S1].
- Hyper-parameters: $\alpha$ (lower-bound for weights), $\beta$ (balance factor), $n$ (temporal window radius) [S1].

**Outputs:**
- A set of sampling weight maps $\{W_i\}_{i=1}^T$, where each $W_i$ represents the sampling probability for each pixel/ray at time step $i$ [S1].

**Data Structures:**
- $I_i$: Image tensor for frame $i$.
- $M_i$: Binary mask tensor for frame $i$, same spatial dimensions as $I_i$.
- $W_i$: Weight map tensor for frame $i$, same spatial dimensions as $I_i$.
- $\Omega_i$: Occlusion frequency scaling tensor for frame $i$.

**Steps:**
1. Calculate the temporal difference metric for each pixel to identify regions with extensive motion by comparing the current frame's masked image against neighboring frames within a temporal window $[i-n, i+n]$ [S1].
2. Compute the occlusion frequency scaling factor $\Omega_i$ for each frame based on the total occlusion count across the sequence [S1].
3. Combine the temporal difference metric and the occlusion scaling factor to generate the final sampling weight map $W_i$ [S1].

**Formulas:**
The sampling weight map $W_i$ is calculated as [S1]:
$$W_i = \min\left( \max_{i-n < j < i+n} \frac{\| I_i \odot M_i - I_j \odot M_j \|_1}{3}, \alpha \right) \odot \Omega_i$$
where:
- $\odot$ denotes element-wise multiplication [S1].
- $\| \cdot \|_1$ denotes the L1 norm (sum of absolute differences) between the masked images of frame $i$ and frame $j$ [S1].
- The term $\max_{i-n < j < i+n}$ computes the maximum temporal difference within the window of radius $n$ [S1].
- $\alpha$ is a lower-bound parameter to avoid zero weight among unchanged pixels [S1].
- $\Omega_i$ is the occlusion frequency scaling factor, defined as [S1]:
$$\Omega_i = \beta \left( \frac{TM_i}{\sum_{k=1}^T M_k} \right)$$
where:
- $T$ is the total number of frames [S1].
- $\sum_{k=1}^T M_k$ is the sum of the binary masks across all frames, representing the total occlusion count per pixel over the entire sequence [S1].
- $TM_i$ is a term used in the source formula; its explicit definition is not provided in the sources.
- $\beta$ is a hyper-parameter for balancing augmentation among frequently occluded areas and time-variant areas [S1].

**Parameters:**
- $\alpha$: Lower-bound for the weight map to prevent zero weights for static pixels. Value not given in the sources.
- $\beta$: Hyper-parameter balancing augmentation between frequently occluded areas and time-variant areas. Value not given in the sources.
- $n$: Radius of the temporal window for comparing frames. Value not given in the sources.

**Edge Cases and Pitfalls:**
- The parameter $\alpha$ explicitly prevents zero weights for static or unchanged pixels [S1].
- If all masks are zero, the denominator in $\Omega_i$ is zero; the source does not specify a guard for this degenerate case.
- The division by 3 is part of the source formula; its normalization context is not explained in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_spatiotemporal_weights(images, masks, alpha, beta, n):
    T = len(images)
    H, W = images[0].shape
    weights = []
    total_occlusion = sum(masks)  # Sum over time dimension
    
    for i in range(T):
        max_diff = 0.0
        # Max over temporal window (exclusive bounds as per source)
        for j in range(max(0, i - n + 1), min(T, i + n)):
            masked_i = images[i] * masks[i]
            masked_j = images[j] * masks[j]
            diff = np.abs(masked_i - masked_j).sum() / 3.0
            if diff > max_diff:
                max_diff = diff
        
        # Apply lower bound alpha
        temporal_term = min(max_diff, alpha)
        
        # Compute occlusion scaling factor
        # Note: TM_i definition is not provided in the sources [G]
        occlusion_scaling = beta * (temporal_term / total_occlusion.sum())
        
        weights.append(temporal_term * occlusion_scaling)
        
    return weights
```

## Operating characteristics
Not given in the sources.

## Background
The method was introduced in the context of efficient deformable tissue reconstruction for surgical scenes [S1]. It draws inspiration from EndoNeRF [S1]. It is designed to handle the specific challenges of robotic surgery scenes, where tool occlusion hides tissues and stationary tissues provide redundant training data [S1].

## Sources
[S1] Efficient Deformable Tissue Reconstruction via Orthogonal Neural Plane, https://doi.org/10.1109/tmi.2024.3388559, fetched 2026-10-26
