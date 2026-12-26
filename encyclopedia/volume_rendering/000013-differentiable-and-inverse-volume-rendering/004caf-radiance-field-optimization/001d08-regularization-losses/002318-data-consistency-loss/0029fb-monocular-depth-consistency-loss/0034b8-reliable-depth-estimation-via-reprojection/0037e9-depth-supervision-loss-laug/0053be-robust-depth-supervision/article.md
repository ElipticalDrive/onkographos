# Robust Depth Supervision

Also called: Defocus-blur-considered depth map generation

## Overview
Robust Depth Supervision is a method for generating depth maps that account for occluded surfaces by sampling only the front-most depth value, thereby avoiding the blending of front and rear depth values at defocus blur edges [S2]. It solves the problem where standard all-in-focus depth maps cause high pixel weights for rear objects near front object boundaries, leading the loss function to favor sharply focused images and ignore defocus blur [S2]. It sets itself apart from standard depth consistency losses by explicitly handling the ambiguity of defocus blur through multi-sample front-most selection [S2] and by using an exact Gaussian CDF implementation for the line-of-sight prior rather than mid-point approximation [S1].

## How it works
**Inputs:**
- Ground truth depth map $D = \{D_1, D_2, ..., D_N\}$ [S1].
- Rendered depth $\hat{D}_i$ for each pixel $i$ [S1].
- Rendering weights $w_i$ at discrete sampling intervals [S1].
- Training iteration $m$ [S1].
- Scheduled parameters: valid depth threshold $\epsilon_t^m$ and valid depth offset $\epsilon_o^m$ [S1].
- Gaussian width parameter $\epsilon_n$ for the line-of-sight prior [S1].
- Sampling interval boundaries $t_{i-1}$ and $t_i$ for each discretization step [G].

**Outputs:**
- Robust Depth Loss $L_{ds}$ [S1].
- Reliable subset of depth points $D_{reliable}^m$ [S1].

**Data Structures:**
- $D_{reliable}^m$: A set or boolean mask identifying pixels $i$ where the ground truth depth $D_i$ satisfies the reliability criteria [S1].
- $w_i$: Array of weights along the ray for pixel $i$ [S1].
- $N_i$: Array of probability masses for the Gaussian distribution within each sampling interval $i$ [S1].

**Steps:**

1.  **Generate Robust Depth Map (Defocus-Blur-Considered):**
    To ignore depth values of rear objects near boundaries, acquire depth maps multiple times (e.g., 10 times) for each focal distance [S2]. Among the collected depth values for each pixel, select only the most front-most (minimum) depth value [S2]. This ensures that blurred pixels are confined to the depth of the front object, preventing the rear object's blur circle from invading the focused image of the front object [S2].

2.  **Identify Reliable Depth Subset:**
    Compute the reliable subset $D_{reliable}^m$ for the current training iteration $m$ using the formula [S1]:
    $$ D_{reliable}^m = \{ D_i \mid D_i \le \epsilon_t^m, \ D_i \le \hat{D}_i + \epsilon_o^m, \ D_i \in D \} $$
    The parameters $\epsilon_t^m$ and $\epsilon_o^m$ are scheduled as follows [S1]:
    $$ \epsilon_t^m = \min \{ \alpha_t \epsilon_t^{m-1}, \epsilon_t^{max} \} \quad \text{with } \alpha_t > 1 $$
    $$ \epsilon_o^m = \max \{ \alpha_o \epsilon_o^{m-1}, \epsilon_o^{min} \} \quad \text{with } \alpha_o < 1 $$
    $\epsilon_t^m$ filters out depth samples exceeding the threshold, prioritizing nearer samples less likely to be occluded, and increases exponentially [S1]. $\epsilon_o^m$ omits samples with depth values far larger than the predicted depth $\hat{D}_i$ (likely occluded), and decays exponentially [S1].

3.  **Compute Lidar Depth Loss:**
    For samples in $D_{reliable}^m$, compute the loss $L_{ds}$ as [S1]:
    $$ L_{ds} = L_{depth} + L_{sight} $$

4.  **Compute L2 Depth Loss ($L_{depth}$):**
    Calculate the L2 loss between the rendered depth and the ground truth depth for pixels in $D_{reliable}^m$ [S1].

5.  **Compute Line-of-Sight Prior Loss ($L_{sight}$):**
    Enforce the weight distribution $w(t)$ along the rendering ray to resemble a Gaussian distribution $\mathcal{N}(\hat{D}_i, \epsilon_n)$ centered at the ground truth depth $\hat{D}_i$ [S1].
    
    The continuous form is [S1]:
    $$ L_{sight} = \mathbb{E}_{D_i \in D_{reliable}^m} \left[ \int_{t_{near}}^{t_{far}} (w(t) - \mathcal{N}(\hat{D}_i, \epsilon_n))^2 dt \right] $$
    
    Discretize based on point sampling intervals [S1]:
    $$ L_{sight} = \mathbb{E}_{D_i \in D_{reliable}^m} \left[ \sum_i (w_i - N_i)^2 \right] $$
    where $w_i$ is the weight at interval $i$ and $N_i$ is the probability mass of the Gaussian within interval $i$ [S1].
    
    **Crucial Implementation Detail:** Compute $N_i$ using the cumulative distribution function (CDF) of the Gaussian distribution, rather than mid-point approximation [S1]. This exact implementation improves PSNR [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.stats import norm

def compute_robust_depth_loss(
    ground_truth_depth: np.ndarray,
    rendered_depth: np.ndarray,
    rendered_weights: np.ndarray,
    interval_boundaries: np.ndarray,
    iteration: int,
    epsilon_t_prev: float,
    epsilon_o_prev: float,
    alpha_t: float,
    alpha_o: float,
    epsilon_t_max: float,
    epsilon_o_min: float,
    epsilon_n: float
) -> float:
    """
    Computes the Robust Depth Supervision loss.
    
    Args:
        ground_truth_depth: Array of ground truth depths D.
        rendered_depth: Array of rendered depths D_hat.
        rendered_weights: Array of weights w_i for each sampling interval per pixel.
        interval_boundaries: Array of t values defining interval edges [t_0, t_1, ..., t_K].
        iteration: Current training iteration m.
        epsilon_t_prev: epsilon_t from iteration m-1.
        epsilon_o_prev: epsilon_o from iteration m-1.
        alpha_t: Growth rate for epsilon_t (alpha_t > 1).
        alpha_o: Decay rate for epsilon_o (alpha_o < 1).
        epsilon_t_max: Maximum cap for epsilon_t.
        epsilon_o_min: Minimum cap for epsilon_o.
        epsilon_n: Width parameter for the Gaussian line-of-sight prior.
        
    Returns:
        Total loss L_ds.
    """
    # Step 1: Generate Robust Depth Map (Front-most selection)
    # Note: In practice, this requires multiple depth samples per pixel.
    # Here we assume 'ground_truth_depth' is already processed to be the 
    # front-most value from multiple acquisitions [S2].
    D = ground_truth_depth
    
    # Step 2: Identify Reliable Subset
    # Schedule parameters [S1]
    epsilon_t_curr = min(alpha_t * epsilon_t_prev, epsilon_t_max)
    epsilon_o_curr = max(alpha_o * epsilon_o_prev, epsilon_o_min)
    
    # Reliability criteria [S1]
    # D_i <= epsilon_t^m AND D_i <= D_hat_i + epsilon_o^m
    mask_t = D <= epsilon_t_curr
    mask_o = D <= rendered_depth + epsilon_o_curr
    reliable_mask = mask_t & mask_o
    
    # Step 3: Compute L_depth (L2 loss)
    # Only for reliable samples
    if not np.any(reliable_mask):
        return 0.0
        
    diff = rendered_depth[reliable_mask] - D[reliable_mask]
    l_depth = np.mean(diff ** 2)
    
    # Step 4: Compute L_sight
    # Discretized L_sight [S1]
    # L_sight = E [ sum_i (w_i - N_i)^2 ]
    
    # Calculate N_i using CDF for each interval
    # N_i is the probability mass of N(D_hat, epsilon_n) within interval i
    # interval_boundaries shape: (K+1,)
    # rendered_depth shape: (H, W)
    # rendered_weights shape: (H, W, K)
    
    # Compute interval centers and widths for broadcasting if needed, 
    # but CDF only needs boundaries.
    t_lower = interval_boundaries[:-1]  # (K,)
    t_upper = interval_boundaries[1:]   # (K,)
    
    # Expand dims for broadcasting: D_hat -> (H, W, 1)
    D_hat_expanded = rendered_depth[:, :, np.newaxis]
    
    # Compute N_i using CDF [S1]
    # N_i = CDF(t_upper) - CDF(t_lower) for Gaussian N(D_hat, epsilon_n)
    N_i = norm.cdf(t_upper, loc=D_hat_expanded, scale=epsilon_n) - \
          norm.cdf(t_lower, loc=D_hat_expanded, scale=epsilon_n)
          
    # Compute L_sight for reliable pixels
    # reliable_mask is (H, W)
    # We need to sum over intervals i for each reliable pixel
    
    # Filter weights and N_i by reliable mask
    reliable_mask_expanded = reliable_mask[:, :, np.newaxis]
    
    w_reliable = rendered_weights * reliable_mask_expanded
    N_reliable = N_i * reliable_mask_expanded
    
    # Sum of squared differences over intervals
    l_sight_per_pixel = np.sum((w_reliable - N_reliable) ** 2, axis=2)
    
    # Average over reliable pixels
    num_reliable = np.sum(reliable_mask)
    if num_reliable == 0:
        return 0.0
        
    l_sight = np.sum(l_sight_per_pixel) / num_reliable
    
    # Total Loss
    l_ds = l_depth + l_sight
    
    return l_ds
```

**Edge Cases and Pitfalls:**
- **Defocus Blur at Boundaries:** Using an all-in-focus depth map causes high pixel weights for rear objects near front object boundaries, even if blur degrades image quality [S2]. This leads the loss function to favor sharply focused images near boundaries, ignoring the defocus blur of the front object [S2]. Robust Depth Supervision avoids this by using defocus-blur-considered depth maps where the rear object occupies a smaller area [S2].
- **Occlusion:** Samples with depth values far larger than the predicted depth $\hat{D}_i$ are likely occluded and are omitted using $\epsilon_o^m$ [S1].
- **Approximation Error:** Using mid-point approximation for $N_i$ in $L_{sight}$ is less accurate than using the CDF [S1]. The exact CDF implementation leads to improved PSNR [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Handles occluded surfaces and defocus blur effectively by selecting front-most depth values [S2]. Improves PSNR through exact Gaussian CDF implementation for the line-of-sight prior [S1].
- **Limitations:** Requires multiple depth map acquisitions (e.g., 10 times) to generate the robust depth map [S2]. The scheduling parameters $\epsilon_t^m$ and $\epsilon_o^m$ require careful tuning of $\alpha_t$ and $\alpha_o$ [S1].
- **When to use:** When training neural radiance fields with depth supervision in scenes with significant defocus blur and occlusions, particularly in autonomous driving or street scenes where Lidar data is available [S1].

## Background
Robust Depth Supervision was introduced in the context of differentiable holography and neural radiance fields [S1, S2]. The concept of defocus-blur-considered depth maps was proposed in "Diffraction-engineered holography: Beyond the depth representation limit of holographic displays" (Nature Communications, 2022) [S2]. The specific implementation of the Lidar Depth Loss with the line-of-sight prior and the reliable subset scheduling was detailed in "LidaRF: Delving into Lidar for Neural Radiance Field on Street Scenes" (CVPR 2024) [S1]. The method builds on previous depth supervision techniques like those in URF [S1] and addresses limitations in NeRFstudio's approximate implementation of $L_{sight}$ [S1].

## Sources
[S1] LidaRF: Delving into Lidar for Neural Radiance Field on Street Scenes, https://doi.org/10.1109/cvpr52733.2024.01850, fetched 2026-10-26
[S2] Diffraction-engineered holography: Beyond the depth representation limit of holographic displays, https://www.nature.com/articles/s41467-022-33728-5, fetched 2026-10-29
