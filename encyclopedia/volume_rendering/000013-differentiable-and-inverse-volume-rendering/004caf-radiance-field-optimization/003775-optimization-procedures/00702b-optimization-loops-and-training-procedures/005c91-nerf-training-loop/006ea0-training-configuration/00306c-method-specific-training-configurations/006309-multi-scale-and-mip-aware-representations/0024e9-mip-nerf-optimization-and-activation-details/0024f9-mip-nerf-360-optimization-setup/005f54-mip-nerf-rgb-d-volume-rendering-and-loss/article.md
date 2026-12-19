# Mip-NeRF RGB-D Volume Rendering and Loss

Also called: Mip-NeRF RGB-D Loss, RGB-D Optimization in Mip-NeRF

## Overview
This method optimizes a neural radiance field using RGB-D data by minimizing a combined geometric and photometric loss [S1]. It differs from standard NeRF by incorporating depth variance into the geometric loss to handle uncertainty and using integrated positional encoding for conical frustums to address aliasing [S1]. It builds on [Mip-NeRF 360 Optimization Setup](3426-mip-nerf-360-optimization-setup.md) by combining photometric and variance-normalized geometric losses, and constrains ray sampling bounds using depth uncertainty [S1].

## How it works

**Inputs and Outputs**
*   **Inputs:** A set of RGB-D frames, each containing color image $C$, depth map $D$, and camera pose. Network parameters $\theta$ [S1].
*   **Outputs:** Optimized network weights $\theta$, rendered color $\hat{C}(r)$, and rendered depth $\hat{D}(r)$ for each ray $r$ [S1].

**Data Structures**
*   **Network Architecture:** A single MLP with 4 hidden layers of feature size 256 [S1].
    *   Layers 1-2: Hidden layers.
    *   Layer 3: Hidden layer with a skip connection from the input position [S1].
    *   Layer 4: Hidden layer. Viewing direction is concatenated to the output of Layer 3 before entering Layer 4 [S1].
    *   Output: Color $c$ and volume density $\tau$ [S1].
*   **Positional Encoding:**
    *   Position: Integrated positional encoding applied to the conical frustum using 16 frequency bands [S1].
    *   Direction: Standard positional encoding with frequency 4 applied to viewing directions [S1].

**Volume Rendering Formulas**
For a ray $r(t) = o + td$ with near bound $t_n$ and far bound $t_f$:
1.  **Accumulated Transmittance:**
    $$T(t) = \exp\left(-\int_{t_n}^{t} \tau(r(s)) ds\right)$$
    Discretized with $N$ samples:
    $$T_i = \exp\left(-\sum_{j=1}^{i-1} \tau_j \delta_j\right)$$
    where $\tau_j$ is volume density and $\delta_j$ is segment length [S1].

2.  **Discrete Color Estimate:**
    $$\hat{C}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\tau_i \delta_i)) c_i$$
    where $c_i$ is the predicted color at sample $i$ [S1].

3.  **Discrete Depth Estimate:**
    $$\hat{D}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\tau_i \delta_i)) t_i$$
    where $t_i$ is the sample position [S1].

4.  **Depth Variance:**
    $$\hat{D}_{var}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\tau_i \delta_i)) (\hat{D}(r) - t_i)^2$$
    This represents the variance of the depth distribution along the ray [S1].

**Loss Function**
The total loss combines geometric loss $l_g$ and photometric loss $l_p$ with a scale factor $\lambda_p$:
$$\min_\theta (l_g + \lambda_p l_p)$$

1.  **Photometric Loss ($l_p$):** L1-norm between predicted and ground truth color [S1]:
    $$l_p = \sum_{r \in R} |\hat{C}(r) - C(r)|$$

2.  **Geometric Loss ($l_g$):** Absolute difference between predicted and true depth, normalized by depth variance [S1]:
    $$l_g = \sum_{r \in R} \frac{|\hat{D}(r) - D(r)|}{\sqrt{\hat{D}_{var}(r)}}$$
    Normalization discourages weights with high uncertainty [S1].

**Parameters**
*   $\lambda_p = 100$ (default photometric scale factor) [S1].
*   Near/Far bounds: $t_n = D - \alpha_n$ and $t_f = D + \alpha_f$, where $D$ is the depth value and $\alpha_n, \alpha_f$ are empirically chosen based on depth uncertainty [S1].
*   Standard deviation for Gaussian sampling: 0.3 [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_transmittance_and_weights(densities, deltas):
    """
    Compute accumulated transmittance Ti and weights Wi for volume rendering.
    densities: array of shape (N,) volume densities
    deltas: array of shape (N,) segment lengths
    Returns: T (transmittance), W (weights)
    """
    tau_delta = densities * deltas
    cum_tau_delta = np.cumsum(tau_delta)
    # T_i = exp(-sum_{j=1}^{i-1} tau_j * delta_j)
    T = np.exp(-np.concatenate(([0.0], cum_tau_delta[:-1])))
    # W_i = T_i * (1 - exp(-tau_i * delta_i))
    W = T * (1.0 - np.exp(-tau_delta))
    return T, W

def render_ray(positions, direction, network_forward, depth_value):
    """
    Render a single ray using Mip-NeRF RGB-D volume rendering.
    positions: array of shape (N,) sample positions along the ray, sorted
    direction: array of shape (3,) viewing direction
    network_forward: function that takes (positions, directions) -> (colors, densities)
    depth_value: scalar ground truth depth D for the ray origin
    Returns: rendered_color (3,), rendered_depth (scalar), depth_variance (scalar)
    """
    D = depth_value
    # Bounds empirically chosen based on depth uncertainty [S1]
    alpha_n = 0.0  # Empirical value based on depth uncertainty [S1]
    alpha_f = 0.0  # Empirical value based on depth uncertainty [S1]
    t_n = D - alpha_n
    t_f = D + alpha_f

    N = len(positions)
    # Stratified sampling partitions [tn, tf] into N evenly-spaced bins [S1]
    delta = (t_f - t_n) / N
    deltas = np.full(N, delta)

    # Query network with integrated PE for positions and standard PE for direction
    colors, densities = network_forward(positions, direction) # colors: (N, 3), densities: (N,)

    # Compute Transmittance and Weights
    T, W = compute_transmittance_and_weights(densities, deltas)

    # Compute Rendered Color
    rendered_color = np.sum(W[:, np.newaxis] * colors, axis=0)

    # Compute Rendered Depth
    rendered_depth = np.sum(W * positions)

    # Compute Depth Variance
    depth_variance = np.sum(W * (rendered_depth - positions)**2)

    return rendered_color, rendered_depth, depth_variance

def compute_loss(rendered_colors, rendered_depths, depth_variances, gt_colors, gt_depths):
    """
    Compute Mip-NeRF RGB-D loss over a batch of rays.
    rendered_colors: array of shape (R, 3)
    rendered_depths: array of shape (R,)
    depth_variances: array of shape (R,)
    gt_colors: array of shape (R, 3)
    gt_depths: array of shape (R,)
    Returns: total_loss, l_g, l_p
    """
    # Photometric Loss (L1) summed over rays [S1]
    l_p = np.sum(np.abs(rendered_colors - gt_colors))

    # Geometric Loss (Normalized L1) summed over rays [S1]
    # Numerical stability guard to prevent division by zero [G]
    epsilon = 1e-6
    l_g = np.sum(np.abs(rendered_depths - gt_depths) / (np.sqrt(depth_variances) + epsilon))

    # Total Loss with scale factor [S1]
    lambda_p = 100.0
    total_loss = l_g + lambda_p * l_p

    return total_loss, l_g, l_p
```

**Edge Cases and Pitfalls**
*   **Division by Zero:** Depth variance $\hat{D}_{var}(r)$ can be zero if all samples are at the same depth or if transmittance is zero. A numerical stability guard (e.g., adding a small epsilon to the denominator) is required during implementation [G].
*   **Precision:** The exponential terms in transmittance and weights can suffer from underflow or overflow. Stable log-space computations are recommended for extreme cases [G].

## Operating characteristics

*   **Time Complexity:** Depends on the number of samples $N$ per ray and the number of rays. The reduced network size (4 layers, 256 features) yields faster training and prediction compared to original NeRF [S1].
*   **Memory Complexity:** Lower than original NeRF due to the reduced network size [S1].
*   **Performance:** Adaptive sampling performs best among proposed sampling strategies, improving underlying geometry compared to NeRF [S1].
*   **Strengths:** Faster training and prediction, better geometry estimation with RGB-D data, handles aliasing via integrated positional encoding [S1].
*   **Limitations:** Requires depth data.
*   **When to Use:** When RGB-D data is available and faster training is desired without significantly compromising novel view quality [S1].

## Background

*   **Origin:** Proposed in "Mip-NeRF RGB-D: Depth Assisted Fast Neural Radiance Fields" [S1].
*   **History:** Builds on Mip-NeRF's integrated positional encoding and NeRF's volume rendering framework. It combines photometric and variance-normalized geometric losses, and constrains ray sampling bounds using depth uncertainty to improve geometry and speed [S1].
*   **Usage:** Used in scenarios requiring fast neural radiance field optimization with depth assistance [S1].

## Sources

[S1] Mip-NeRF RGB-D: Depth Assisted Fast Neural Radiance Fields, https://zenodo.org/records/7945227, fetched 2026-10-26
