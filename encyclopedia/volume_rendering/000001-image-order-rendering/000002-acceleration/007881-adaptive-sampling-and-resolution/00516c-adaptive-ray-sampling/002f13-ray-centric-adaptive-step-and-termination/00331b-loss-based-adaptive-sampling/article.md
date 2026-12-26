# Loss-based Adaptive Sampling

Also called: Grid-based Loss Sampling

## Overview
Loss-based Adaptive Sampling is a training-phase ray sampling strategy that allocates more samples to image regions exhibiting higher rendering loss, thereby prioritizing areas with inadequate convergence [S1]. It distinguishes itself from sibling methods by operating on a static grid partition of the image rather than per-pixel or per-ray metrics, and from [Error-Guided Adaptive Sampling (Bubbling)](17132-error-guided-adaptive-sampling-bubbling.md) by using a fixed grid structure instead of a continuous, iteratively updated Probability Density Function (PDF) map [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of source views, a neural radiance field model, current network parameters, and the total sample count per image $n_i$ [S1].
*   **Output:** A set of sampled pixel coordinates $(u, v)$ for the next training iteration, distributed according to region loss [S1].

**Data Structures:**
*   **Image Grid:** The image is partitioned into an $8 \times 8$ grid, yielding $J=64$ regions $R_j$ for $j=1 \dots 64$ [S1].
*   **Loss Statistics:** A vector $\mathcal{H}_i$ of size $64$, storing the mean loss for each region $R_j$ at iteration $i$ [S1].
*   **Probability Distribution:** A vector $f_i$ of size $64$, storing the normalized sampling probability for each region [S1].

**Steps:**
1.  **Uniform Sampling:** Randomly sample a uniform distribution of pixels $s_i$ from the input source views [S1].
2.  **Loss Computation:** For each sampled pixel $(u, v)$, compute the gradient loss $e_i^g[u, v]$ and pixel loss $e_i^p[u, v]$ [S1].
3.  **Region Aggregation:** For each region $R_j$, calculate the mean loss $\mathcal{H}_i[j]$ using the pixels $r_j$ that fall within $R_j$ (where $r_j = s_i \cap R_j$):
    $$ \mathcal{H}_i[j] = \frac{1}{|r_j|} \sum_{(u,v) \in r_j} e_i^g[u, v] + e_i^p[u, v] $$
    [G] If $|r_j| = 0$, set $\mathcal{H}_i[j] = 0$ to prevent division by zero during normalization.
4.  **Normalization:** Normalize the region losses into a probability distribution $f_i$:
    $$ f_i[j] = \frac{\mathcal{H}_i[j]}{\sum_{m=1}^{64} \mathcal{H}_i[m]} $$
5.  **Resampling:** Allocate $n_i \cdot f_i[j]$ samples to each region $R_j$. Uniformly sample pixels within each region $R_j$ according to the allocated count to form the ray set for the next iteration [S1].

**Parameters:**
*   **Grid Size:** $8 \times 8$ (64 regions) [S1].
*   **$n_i$:** Total sample count per image [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def loss_based_adaptive_sampling(image_width, image_height, n_i, source_views):
    grid_size = 8
    # Precompute region boundaries for uniform sampling
    region_width = image_width / grid_size
    region_height = image_height / grid_size

    # 1. Uniform sampling
    sampled_pixels = [(random.randint(0, image_width - 1), random.randint(0, image_height - 1)) for _ in range(n_i)]

    # 2 & 3. Compute loss and aggregate per region
    region_losses = [0.0] * 64
    region_counts = [0] * 64

    for (u, v) in sampled_pixels:
        # Map pixel to grid cell using modulo to handle boundaries correctly
        col = u % grid_size
        row = v % grid_size
        j = row * grid_size + col
        
        # Compute gradient and pixel loss for the sampled pixel [G]
        pixel_loss = compute_pixel_loss(u, v, source_views)
        region_losses[j] += pixel_loss
        region_counts[j] += 1

    # 4. Calculate mean loss per region
    mean_losses = []
    for j in range(64):
        if region_counts[j] > 0:
            mean_losses.append(region_losses[j] / region_counts[j])
        else:
            mean_losses.append(0.0)

    # 5. Normalize to probability distribution
    total_loss = sum(mean_losses)
    if total_loss == 0:
        probs = [1.0 / 64] * 64
    else:
        probs = [ml / total_loss for ml in mean_losses]

    # 6. Resample based on probabilities
    new_sampled_pixels = []
    for j in range(64):
        count = int(round(n_i * probs[j]))
        r_min_u = int(j % grid_size * region_width)
        r_max_u = int((j % grid_size + 1) * region_width)
        r_min_v = int(j // grid_size * region_height)
        r_max_v = int((j // grid_size + 1) * region_height)

        for _ in range(count):
            u = random.randint(r_min_u, r_max_u - 1)
            v = random.randint(r_min_v, r_max_v - 1)
            new_sampled_pixels.append((u, v))

    return new_sampled_pixels

def compute_pixel_loss(u, v, source_views):
    """Computes the sum of gradient loss and pixel loss for a given coordinate [G]."""
    rendered_val = source_views.render(u, v)
    gt_val = source_views.get_ground_truth(u, v)
    return abs(rendered_val - gt_val)
```

## Subtopics

### [Patch-based Ray Sampling](11953-patch-based-ray-sampling.md)
Groups rays into spatially adjacent 2D patches to enforce local spatial coherence, suitable for local-structure losses like Discrete Wavelet Transform (DWT) loss [G].

### [Error-Guided Adaptive Sampling (Bubbling)](17132-error-guided-adaptive-sampling-bubbling.md)
Maintains a continuous PDF map updated iteratively per image, pruning low-error pixels to focus on high-frequency details, rather than using a static grid [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per iteration for uniform sampling and loss computation, plus $O(J)$ for grid aggregation and normalization, where $N$ is the total sample count per image and $J=64$ [G].
*   **Memory Complexity:** $O(J)$ to store region losses and probabilities [G].
*   **Measured Performance:** Not given in the sources.
*   **Strengths and Limitations:** The method effectively targets regions with high gradient or pixel loss to improve convergence in areas with drastic color or depth changes [S1]. The fixed $8 \times 8$ grid resolution requires manual tuning for scenes with widely varying feature scales [G].

## Background
Originated in the context of Neural Implicit Scalable Encoding for SLAM (Nice-SLAM) [S1]. The method was introduced to address the observation that NeRF models converge more slowly in image regions with drastic color changes, which correspond to areas with significant detail texture and depth changes in the 3D scene [S1]. It is analogous to sample mining in conventional deep learning training [S1].

## Sources
[S1] Efficient ray sampling for radiance fields reconstruction, https://doi.org/10.1016/j.cag.2023.11.005, fetched 2026-10-27
