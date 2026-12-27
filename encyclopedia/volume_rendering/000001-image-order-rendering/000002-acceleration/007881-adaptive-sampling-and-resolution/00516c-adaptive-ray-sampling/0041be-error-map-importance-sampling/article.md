# Error Map Importance Sampling

Also called: Error-Guided Ray Selection

## Overview
Error Map Importance Sampling is an adaptive ray sampling strategy that dynamically adjusts ray selection during training by computing sampling weights from a 2D error map grid [S1, unofficial]. It differs from sibling methods like [Mip-NeRF 360 Sampling and Training](3393-mip-nerf-360-sampling-and-training.md) by operating directly on pixel-space error metrics rather than spatial frequency or hierarchical grid structures [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `error_map` (2D tensor of reconstruction errors per image), `error_map_size` (int defining grid resolution), `n_rays` (total rays to sample per batch), `batch_size` (number of images in the current training batch) [S1, unofficial].
*   **Output:** Sampled ray indices and their corresponding 2D grid coordinates for the current training step [S1, unofficial].

**Data Structures:**
*   `error_map`: A 2D tensor of shape `(H, W)` storing the reconstruction error $E$ for each pixel [S1, unofficial].
*   `sample_weight`: A 1D tensor representing the computed sampling weights for each candidate pixel/ray [S1, unofficial].

**Parameters:**
*   `error_map_size`: Integer defining the resolution of the 2D error map grid [S1, unofficial].
*   `n_rays`: Total number of rays to sample per batch [S1, unofficial].
*   `batch_size`: Number of images in the current training batch [S1, unofficial].

**Steps:**
1.  **Weight Computation:** Compute sampling weights using the formula $\text{sample\_weight} = E + 2 \cdot \text{mean}(E, \text{dim}=-1, \text{keepdim}=\text{True})$, where $E$ is the error map and the mean is taken over the width dimension (last dimension) [S1, unofficial].
2.  **Ray Sampling:** Sample ray indices using a multinomial distribution based on the computed weights: $\text{ray\_idx\_coarse} = \text{Multinomial}(\text{sample\_weight}, \frac{n\_rays}{\text{batch\_size}}, \text{replacement}=\text{False})$ [S1, unofficial].
3.  **Coordinate Conversion:** Decode the 1D sampled indices into 2D grid coordinates: $\text{inds\_x} = \text{ray\_idx} // \text{error\_map\_size}$ and $\text{inds\_y} = \text{ray\_idx} \% \text{error\_map\_size}$ [S1, unofficial].
4.  **Uniform Mixing:** Combine the importance-sampled rays with uniform random sampling to prevent overfitting to local error spikes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def error_map_importance_sampling(error_map, error_map_size, n_rays, batch_size):
    """
    error_map: Tensor of shape (batch_size, H, W) containing reconstruction error E.
    error_map_size: int, resolution of the error map grid.
    n_rays: int, total rays to sample per batch.
    batch_size: int, number of images in the batch.
    """
    sampled_coords = []
    rays_per_image = n_rays // batch_size  # [G] Integer division for batch distribution

    for b in range(batch_size):
        e = error_map[b]  # Shape (H, W)
        e_flat = e.view(-1)  # Flatten to 1D

        # Step 1: Compute weights
        # Evidence: sample_weight = error_map + 2 * error_map.mean(dim=-1, keepdim=True)
        # dim=-1 corresponds to the width dimension, computing the mean per row.
        e_row_mean = e.mean(dim=-1, keepdim=True)  # Shape (H, 1)
        weights = e + 2.0 * e_row_mean
        weights_flat = weights.view(-1)

        # Step 2: Sample ray indices (1/3 importance sampling)
        # Evidence: torch.multinomial(sample_weight, opt.nerf.n_rays//batch_size, replacement=False)
        n_imp = rays_per_image // 3
        importance_indices = torch.multinomial(weights_flat, n_imp, replacement=False)

        # Step 3: Decode 1D indices to 2D coordinates
        # Evidence: inds_x = ray_idx // error_map_size, inds_y = ray_idx % error_map_size
        # Fix PyTorch 1.10+ deprecation warning for // [S1, unofficial]
        x_imp = torch.div(importance_indices, error_map_size, rounding_mode='floor')
        y_imp = torch.remainder(importance_indices, error_map_size)

        # Step 4: Combine with uniform random sampling (2/3) to prevent overfitting [S1, unofficial]
        n_uni = rays_per_image - n_imp
        uniform_indices = torch.randint(0, e_flat.shape[0], (n_uni,))
        x_uni = torch.div(uniform_indices, error_map_size, rounding_mode='floor')
        y_uni = torch.remainder(uniform_indices, error_map_size)

        # Concatenate importance and uniform samples
        x = torch.cat([x_imp, x_uni])
        y = torch.cat([y_imp, y_uni])
        sampled_coords.append((x, y))

    return sampled_coords
```

**Edge Cases and Pitfalls:**
*   **Integer Division:** The integer division operator `//` triggers a PyTorch 1.10+ deprecation warning; use `torch.div` or `torch.floor_divide` instead [S1, unofficial].
*   **Overfitting:** Importance sampling alone can overfit to local error spikes; the method combines 1/3 importance sampling with 2/3 uniform random sampling to mitigate this [S1, unofficial].

## Subtopics

### [Multi-Stage Error-Guided Sampling](25293-multi-stage-error-guided-sampling.md)
A three-stage ray sampling strategy consisting of a Grid-based uniform sampling stage to initiate the training, an Error-based importance sampling stage to refine the challenging regions, and a Patch-based sampling stage to improve perceptual quality.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Accelerates training by focusing on high-error regions and prevents overfitting to local error spikes through uniform mixing [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
Error Map Importance Sampling is implemented in the unofficial Joint-TensoRF repository [S1, unofficial]. The specific origin paper, history, development timeline, and deployment details are not given in the sources [S1, unofficial].

## Sources
[S1] Nemo1999/Joint-TensoRF, https://github.com/Nemo1999/Joint-TensoRF, fetched 2026-10-27 (unofficial)
