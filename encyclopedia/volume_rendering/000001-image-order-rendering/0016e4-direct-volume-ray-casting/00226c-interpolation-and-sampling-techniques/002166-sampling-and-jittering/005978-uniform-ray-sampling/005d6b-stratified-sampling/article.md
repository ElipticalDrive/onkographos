# Stratified Sampling

Also called: Discrete Volume Rendering, Fragmental Approximate Volume Rendering Method, Stratified Sampling for Volume Rendering

## Overview
Stratified Sampling approximates the continuous volume rendering integral by dividing the ray segment $[t_n, t_f]$ into $N$ equal parts and drawing one uniform random sample within each part, rather than sampling uniformly across the entire interval [S1]. This approach reduces variance and mitigates the aliasing artifacts inherent in pure uniform sampling [S2, unofficial]. It differs from its sibling [Uniform Ray Sampling](1261-uniform-ray-sampling.md) by guaranteeing exactly one sample per sub-interval, yielding a more robust volume integral estimate [G].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
- Near clipping plane distance $t_{min}$ (or $t_n$) and far clipping plane distance $t_{max}$ (or $t_f$) [S1].
- Number of samples $N$ [S1].

**Outputs:**
- A set of $N$ 3D positions $\{\mathbf{p}_1, \dots, \mathbf{p}_N\}$ along the ray [G].
- Corresponding distances $\{t_1, \dots, t_N\}$ from the ray origin [G].

**Data Structures:**
- Arrays of size $N+1$ for interval boundaries [G].
- Array of size $N$ for random noise [G].
- Array of size $N$ for sampled distances [G].

**Steps:**
1. **Define Interval Boundaries:** Compute $N+1$ evenly spaced values $t_{vals}$ in the normalized range $[0, 1]$:
   $$ t_{vals} = \left[ 0, \frac{1}{N}, \frac{2}{N}, \dots, 1 \right] $$
   Map these to physical distances $z_{vals}$ using linear interpolation between $t_{min}$ and $t_{max}$:
   $$ z_{vals}[i] = t_{min} (1 - t_{vals}[i]) + t_{max} t_{vals}[i] $$
   This results in $N+1$ boundary points $z_0, z_1, \dots, z_N$ [S2, unofficial].

2. **Compute Stratum Midpoints:** Calculate the midpoint for each of the $N$ intervals defined by adjacent boundaries:
   $$ m_i = \frac{z_{i} + z_{i+1}}{2}, \quad \text{for } i = 0, \dots, N-1 $$
   [S2, unofficial].

3. **Define Stratum Boundaries:** Construct the lower and upper bounds for each stratum $i$:
   $$ \text{lower}_i = \begin{cases} z_0 & \text{if } i=0 \\ m_{i-1} & \text{if } i>0 \end{cases} $$
   $$ \text{upper}_i = \begin{cases} m_i & \text{if } i<N-1 \\ z_N & \text{if } i=N-1 \end{cases} $$
   In vectorized implementations, this is achieved by concatenating midpoints with the final boundary for upper bounds, and the initial boundary with midpoints for lower bounds [S2, unofficial].

4. **Generate Random Noise:** Draw $N$ independent random numbers $u_i$ from a uniform distribution $U[0, 1]$ [G].

5. **Sample Positions:** For each stratum $i$, compute the sampled distance $t_i$ by perturbing the midpoint with the random noise scaled to the stratum width:
   $$ t_i = \text{lower}_i + (\text{upper}_i - \text{lower}_i) u_i $$
   This ensures $t_i \in [\text{lower}_i, \text{upper}_i]$ [G].

6. **Compute 3D Coordinates:** Convert the sampled distances to 3D points:
   $$ \mathbf{p}_i = \mathbf{o} + t_i \mathbf{d} $$
   [G].

**Formulas for Rendering:**
Once positions $\mathbf{p}_i$ and distances $t_i$ are obtained, the volume rendering integral is approximated by a summation [S1]:
$$ \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i \alpha_i c_i $$
Where:
- $c_i$ is the color at $\mathbf{p}_i$ [S1].
- $\sigma_i$ is the volume density at $\mathbf{p}_i$ [S1].
- $\delta_i = t_{i+1} - t_i$ is the distance between neighboring sampling points [S1].
- $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ is the opacity of the $i$-th segment [S1].
- $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the accumulated transmittance up to sample $i$ [S1].

**Parameters:**
- $N$: Number of sampling points. In the ARAH ablation, uniform sampling uses 64 samples and the proposed stratified approach uses 33 samples [S3].
- $t_{min}, t_{max}$: Clipping planes [S1].

**Edge Cases and Pitfalls:**
- **Precision:** When computing denominators for interpolation or PDF inversion (in variants), clamp near-zero values to prevent division by zero or NaNs [S2, unofficial].
- **Boundary Conditions:** Ensure the last sample's interval correctly uses $t_{max}$ as the upper bound [S2, unofficial].
- **Degenerate Input:** If $t_{min} = t_{max}$, the interval width is zero; handle by returning the origin or skipping sampling [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def stratified_sampling(origins, directions, t_min, t_max, num_samples):
    """
    Generates stratified samples along rays.
    
    Args:
        origins: Tensor of shape (B, 3)
        directions: Tensor of shape (B, 3)
        t_min: Tensor of shape (B,) or scalar, near clipping distance
        t_max: Tensor of shape (B,) or scalar, far clipping distance
        num_samples: int, number of samples per ray
        
    Returns:
        sampled_z: Tensor of shape (B, num_samples), sampled distances
        pts: Tensor of shape (B, num_samples, 3), 3D positions
    """
    # 1. Define interval boundaries in normalized space [0, 1]
    t_vals = torch.linspace(0.0, 1.0, steps=num_samples + 1, device=origins.device)
    
    # 2. Map to physical distances
    t_vals_expanded = t_vals.view(1, 1, -1)
    t_min_expanded = t_min.unsqueeze(1).unsqueeze(2)
    t_max_expanded = t_max.unsqueeze(1).unsqueeze(2)
    z_vals = t_min_expanded * (1.0 - t_vals_expanded) + t_max_expanded * t_vals_expanded
    
    # 3. Compute midpoints of intervals
    mids = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
    
    # 4. Define interval boundaries
    upper = torch.cat([mids, z_vals[..., -1:]], dim=-1)
    lower = torch.cat([z_vals[..., :1], mids], dim=-1)
    
    # 5. Generate random uniform noise
    t_rand = torch.rand_like(lower)
    
    # 6. Sample z_vals within intervals
    sampled_z = lower + (upper - lower) * t_rand
    
    # 7. Compute 3D positions
    sampled_z_expanded = sampled_z.squeeze(1).unsqueeze(2)
    origins_expanded = origins.unsqueeze(1)
    directions_expanded = directions.unsqueeze(1)
    pts = origins_expanded + directions_expanded * sampled_z_expanded
    
    return sampled_z.squeeze(1), pts
```

## Subtopics

### [Stratified Monte Carlo Radiance Estimate](1373-stratified-monte-carlo-radiance-estimate.md)
The Stratified Monte Carlo Radiance Estimate is an unbiased radiance estimation technique that reduces variance compared to uniform sampling, particularly effective for degenerate distributions. It operates by stratifying the distance parameter $t$ along a single ray's path segment between near and far clipping planes, distinguishing it from [Batch Stratified Sampling](2730-batch-stratified-sampling.md) and [Stratified Ray Sampling](3014-stratified-ray-sampling.md).

### [Batch Stratified Sampling](2730-batch-stratified-sampling.md)
Batch Stratified Sampling generates $N_c$ evenly-spaced depth bins in the interval $[near, far]$ and perturbs sample positions within each bin to reduce aliasing artifacts during volume rendering. It divides the parameter space into strata and places one sample per stratum to reduce variance compared to pure random sampling. It explicitly batches the computation of bin boundaries and random perturbations for multiple rays simultaneously, optimizing for GPU throughput [G].

### [Stratified Ray Sampling](3014-stratified-ray-sampling.md)
Stratified Ray Sampling generates sample points along camera rays in volume rendering by partitioning the ray's depth interval into evenly-spaced bins and drawing one uniform random sample from each bin. Adding uniform noise to these samples improves the feel and quality of the training data for volume rendering. Unlike pure uniform sampling, stratified sampling guarantees exactly one sample per sub-interval, yielding a more robust volume integral estimate. It differs from Hierarchical Stratified Sampling by omitting the importance-driven refinement layer that concentrates samples in high-density regions.

### Ray Sampling Strategies
In the context of animatable volume rendering (e.g., ARAH), stratified sampling is compared against surface rendering and uniform sampling [S3].
- **Parameter:** Number of samples for uniform sampling is 64; for the proposed stratified approach, it is 33 [S3].
- **Performance:** Surface rendering yields a PSNR of 28.5. Uniform sampling with 64 samples yields a PSNR of 29.6. The proposed stratified sampling with 33 samples yields a PSNR of 31.6 [S3].
- **Comparison:** Surface rendering produces severe geometric artifacts. Uniform sampling with 64 samples produces stratified artifacts due to discretized sampling. The proposed stratified sampling avoids both discretized and geometric artifacts, achieving better results [S3].

### Importance Sampling via PDF Inversion
This variant extends stratified sampling by using a probability density function (PDF) derived from scene properties (e.g., density) to guide sample placement within strata [S2, unofficial].
- Compute weights for PDF estimation, adding a small epsilon ($10^{-5}$) to prevent NaNs [S2, unofficial].
- Normalize weights to form PDF: $pdf = weights / \sum weights$ [S2, unofficial].
- Compute Cumulative Distribution Function (CDF): $cdf = \text{cumsum}(pdf)$ [S2, unofficial].
- Pad CDF with a zero at the beginning [S2, unofficial].
- Generate uniform samples $u$: if deterministic, use $\text{linspace}(0.5/n, 1-0.5/n)$; else use random [S2, unofficial].
- Find indices in CDF corresponding to $u$ using searchsorted [S2, unofficial].
- Determine bin boundaries below and above the index [S2, unofficial].
- Gather CDF and bin values for the boundaries [S2, unofficial].
- Compute normalized position $t$ within the bin: $t = (u - cdf_{lower}) / (cdf_{upper} - cdf_{lower})$, clamped to $10^{-5}$ if near zero [S2, unofficial].
- Interpolate sample position: $sample = bin_{lower} + t \times (bin_{upper} - bin_{lower})$ [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ per ray, where $N$ is the number of samples. The generation of random numbers and linear interpolation is constant time per sample [G].
- **Memory Complexity:** $O(N)$ per ray to store sample positions and intermediate boundary arrays [G].
- **Measured Performance:** In articulated human SDF rendering, stratified sampling achieved higher PSNR (31.6) with fewer samples (33) compared to uniform sampling (29.6 PSNR with 64 samples) [S3].
- **Scaling:** Scales linearly with the number of samples. Batched implementations optimize GPU throughput by processing multiple rays simultaneously [G].
- **Strengths:** Reduces aliasing and variance compared to uniform sampling [S2, unofficial]. Guarantees coverage of the entire ray segment [G].
- **Limitations:** Does not adapt to scene complexity (unlike hierarchical or importance sampling). May still suffer from artifacts if $N$ is too low [S3].
- **When to use:** General-purpose volume rendering where variance reduction is needed without the complexity of hierarchical sampling [G].
- **When not to use:** When high-frequency details require adaptive sampling or when computational budget allows for importance sampling [S1].

## Background
Stratified sampling was introduced in the context of Neural Radiance Fields (NeRF) as the "Fragmental Approximate Volume Rendering Method" to approximate the continuous volume rendering integral [S1]. It was proposed to avoid limiting the resolution of NeRF due to the frequency of sampling points by using random sampling within uniform partitions instead of strict uniform sampling [S1]. The method is foundational in differentiable rendering pipelines, allowing gradients to flow through the sampling process [S1].

## Sources
[S1] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S2] magis-slac/gradoptics, https://github.com/magis-slac/gradoptics, fetched 2026-10-27 (unofficial)
[S3] ARAH: Animatable Volume Rendering of Articulated Human SDFs, https://doi.org/10.1007/978-3-031-19824-3_1, fetched 2026-10-26
