# NeRF-Guided Gaussian Seeding
## Overview
NeRF-Guided Gaussian Seeding is an initialization method for 2D Gaussian Splatting that places Gaussian primitives based on an importance map derived from a NeRF-rendered image [S1, unofficial]. It differs from uniform seeding by concentrating primitives along object boundaries using edge-guided sampling, while maintaining background coverage through uniform sampling [S1, unofficial].

## How it works
**Inputs:**
- `num_gaussians`: Total number of Gaussians to seed [S1, unofficial].
- `nerf_render_rgb`: A flattened 3-channel RGB array of width $W$ and height $H$ representing the NeRF output [S1, unofficial].
- `use_cdf`: Boolean flag determining whether to use the Cumulative Distribution Function (CDF) for edge sampling [S1, unofficial].
- `importance_data`: Array of importance values derived from the NeRF image [S1, unofficial].

**Outputs:**
- `GaussianModel`: A data structure containing:
  - `means`: Tensor of shape $[N, 3]$, where $N = \text{num\_gaussians}$ [S1, unofficial].
  - `colors`: Tensor of shape $[N, 3]$, storing logit-encoded RGB values [S1, unofficial].
  - `scales`: Tensor of shape $[N, 2]$, storing log-scale values directly [S1, unofficial].

**Data Structures and Layout:**
The `GaussianModel` stores parameters as tensors [S1, unofficial]. The `means` tensor holds 3D coordinates $(x, y, z)$ [S1, unofficial]. The `colors` tensor holds the inverse sigmoid (logit) of the RGB values [S1, unofficial]. The `scales` tensor holds the log-scale values directly, initialized to $(-3.0, -3.0)$ for edge samples and $(-2.0, -2.0)$ for background samples [S1, unofficial].

**Algorithm Steps:**

1.  **Compute Importance Map and CDF:**
    Compute the Cumulative Distribution Function (CDF) from `importance_data`: iterate through `importance_data`, accumulating $\text{val} / \sum \text{importance\_data}$ into a cumulative sum, and store the cumulative sums in `cdf_vec` [S1, unofficial].

2.  **Determine Sampling Counts:**
    -   If `use_cdf` is true, set $\text{num\_edge} = \lfloor \text{num\_gaussians} \times 0.70 \rfloor$ [S1, unofficial].
    -   Otherwise, set $\text{num\_edge} = 0$ [S1, unofficial].
    -   The remaining $\text{num\_gaussians} - \text{num\_edge}$ Gaussians are sampled uniformly from the background [S1, unofficial].

3.  **Generate Gaussian Parameters:**
    Initialize empty lists `sampled_means`, `sampled_colors`, and `sampled_scales` [S1, unofficial]. Loop $i$ from $0$ to $\text{num\_gaussians} - 1$:

    -   **Edge Sampling ($i < \text{num\_edge}$):**
        1.  Generate a random number $r \in [0, 1]$ [S1, unofficial].
        2.  Find the index in `cdf_vec` such that `cdf_vec[index]` is the first value $\ge r$ using binary search [S1, unofficial].
            -   If the search returns `Ok(index)`, use `index` [S1, unofficial].
            -   If the search returns `Err(index)` (indicating $r$ is greater than all CDF values), clamp the index to $\min(\text{index}, \text{cdf\_len} - 1)$ to avoid out-of-bounds access [S1, unofficial].
        3.  Compute pixel coordinates:
            -   $\text{row} = \text{index} / W$ (integer division)
            -   $\text{col} = \text{index} \% W$ (modulo) [S1, unofficial].
        4.  Compute continuous coordinates:
            -   $x = (\text{col} + 0.5) / W$
            -   $y = (\text{row} + 0.5) / H$ [S1, unofficial].
        5.  Set initial depth $z$ as a random value in $[0, 1]$ [S1, unofficial].
        6.  Extract RGB color from `nerf_render_rgb` at pixel $(\text{row}, \text{col})$. The index in the flattened array is $(\text{row} \times W + \text{col}) \times 3$ [S1, unofficial].
        7.  Clamp the RGB values $p \in [0.01, 0.99]$ to prevent numerical instability [S1, unofficial].
        8.  Apply inverse sigmoid (logit): $\text{logit}(p) = \ln\left(\frac{p}{1 - p}\right)$ [S1, unofficial].
        9.  Push $(x, y, z)$ to `sampled_means` [S1, unofficial].
        10. Push the logit RGB values to `sampled_colors` [S1, unofficial].
        11. Push $(-3.0, -3.0)$ to `sampled_scales` [S1, unofficial].

    -   **Uniform Background Sampling ($i \ge \text{num\_edge}$):**
        1.  Generate random $x, y \in [0, 1]$ [S1, unofficial].
        2.  Compute pixel coordinates:
            -   $\text{row} = \lfloor y \times H \rfloor$, clamped to $[0, H-1]$.
            -   $\text{col} = \lfloor x \times W \rfloor$, clamped to $[0, W-1]$ [S1, unofficial].
        3.  Extract RGB color from `nerf_render_rgb` at pixel $(\text{row}, \text{col})$ and apply the same clamping and logit transformation [S1, unofficial].
        4.  Push $(x, y, z)$ to `sampled_means` [S1, unofficial].
        5.  Push the logit RGB values to `sampled_colors` [S1, unofficial].
        6.  Push $(-2.0, -2.0)$ to `sampled_scales` [S1, unofficial].

4.  **Finalize Model:**
    -   Create `GaussianModel` with `num_gaussians` [S1, unofficial].
    -   Set `model.means` from `sampled_means` [S1, unofficial].
    -   Set `model.colors` from `sampled_colors` [S1, unofficial].
    -   Set `model.scales` from `sampled_scales` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

class GaussianModel:
    def __init__(self, n):
        self.means = []
        self.colors = []
        self.scales = []

def nerf_guided_gaussian_seeding(num_gaussians, nerf_render_rgb, width, height, use_cdf, importance_data):
    # Step 1: Compute CDF
    cdf_vec = []
    total_importance = sum(importance_data)
    cumulative = 0.0
    for val in importance_data:
        cumulative += val / total_importance
        cdf_vec.append(cumulative)
    
    # Step 2: Determine counts
    if use_cdf:
        num_edge = math.floor(num_gaussians * 0.70)
    else:
        num_edge = 0
        
    sampled_means = []
    sampled_colors = []
    sampled_scales = []
    
    # Step 3: Generate Gaussians
    for i in range(num_gaussians):
        if i < num_edge:
            # Edge Sampling
            r = random.random()
            
            # Binary search for index in CDF
            lo, hi = 0, len(cdf_vec)
            while lo < hi:
                mid = (lo + hi) // 2
                if cdf_vec[mid] < r:
                    lo = mid + 1
                else:
                    hi = mid
            idx = lo
            
            # Clamp index to avoid out-of-bounds
            if idx >= len(cdf_vec):
                idx = len(cdf_vec) - 1
                
            row = idx // width
            col = idx % width
            
            x = (col + 0.5) / width
            y = (row + 0.5) / height
            z = random.random()
            
            # Extract and transform color
            pixel_idx = (row * width + col) * 3
            r_val = nerf_render_rgb[pixel_idx]
            g_val = nerf_render_rgb[pixel_idx + 1]
            b_val = nerf_render_rgb[pixel_idx + 2]
            
            # Clamp and logit
            r_val = max(0.01, min(0.99, r_val))
            g_val = max(0.01, min(0.99, g_val))
            b_val = max(0.01, min(0.99, b_val))
            
            logit_r = math.log(r_val / (1 - r_val))
            logit_g = math.log(g_val / (1 - g_val))
            logit_b = math.log(b_val / (1 - b_val))
            
            sampled_means.append([x, y, z])
            sampled_colors.append([logit_r, logit_g, logit_b])
            sampled_scales.append([-3.0, -3.0])
            
        else:
            # Uniform Background Sampling
            x = random.random()
            y = random.random()
            
            row = int(math.floor(y * height))
            col = int(math.floor(x * width))
            
            # Clamp to valid pixel range
            row = max(0, min(height - 1, row))
            col = max(0, min(width - 1, col))
            
            z = random.random()
            
            # Extract and transform color
            pixel_idx = (row * width + col) * 3
            r_val = nerf_render_rgb[pixel_idx]
            g_val = nerf_render_rgb[pixel_idx + 1]
            b_val = nerf_render_rgb[pixel_idx + 2]
            
            # Clamp and logit
            r_val = max(0.01, min(0.99, r_val))
            g_val = max(0.01, min(0.99, g_val))
            b_val = max(0.01, min(0.99, b_val))
            
            logit_r = math.log(r_val / (1 - r_val))
            logit_g = math.log(g_val / (1 - g_val))
            logit_b = math.log(b_val / (1 - b_val))
            
            sampled_means.append([x, y, z])
            sampled_colors.append([logit_r, logit_g, logit_b])
            sampled_scales.append([-2.0, -2.0])
            
    # Step 4: Create Model
    model = GaussianModel(num_gaussians)
    model.means = sampled_means
    model.colors = sampled_colors
    model.scales = sampled_scales
    return model
```

**Parameters:**
- `num_gaussians`: Total number of Gaussians to seed [S1, unofficial].
- `use_cdf`: Boolean flag [S1, unofficial].

**Edge Cases and Pitfalls:**
- **CDF Binary Search:** If the binary search for the CDF returns an index equal to or greater than the length of the CDF vector, it must be clamped to `len(cdf_vec) - 1` to prevent out-of-bounds access [S1, unofficial].
- **Logit Stability:** The inverse sigmoid (logit) function requires input probabilities to be strictly between 0 and 1 [S1, unofficial]. Input RGB values must be clamped to $[0.01, 0.99]$ to prevent $\ln(0)$ or division by zero [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This method is part of a pipeline that pre-trains a NeRF and then initializes 3D Gaussian Splatting primitives based on the NeRF's rendered image [S1, unofficial]. It is implemented in the `burn-nerf-guided-splats` repository [S1, unofficial].

## Sources
[S1] magikerwin/burn-nerf-guided-splats, https://github.com/magikerwin/burn-nerf-guided-splats, fetched 2026-11-03 (unofficial)
