# Stratified Ray Sampling

Also called: Jittered Uniform Sampling, Ray Sampling for Acoustic Volume Rendering, Stratified Sample

## Overview
Stratified Ray Sampling generates sample points along camera rays in volume rendering by partitioning the ray's depth interval into evenly-spaced bins and drawing one uniform random sample from each bin [S1][S4, unofficial][S5]. Adding uniform noise to these samples improves the feel and quality of the training data for volume rendering [S2, unofficial]. Unlike pure uniform sampling, stratified sampling guarantees exactly one sample per sub-interval, yielding a more robust volume integral estimate [S4, unofficial][S5]. It differs from Hierarchical Stratified Sampling by omitting the importance-driven refinement layer that concentrates samples in high-density regions [S1].

## How it works
**Inputs:**
*   Ray origin $p_l$ (3D vector) [G].
*   Ray direction $\omega$ (normalized 3D vector) [G].
*   Near depth $u_n$ (scalar) [S3, unofficial][S4, unofficial].
*   Far depth $u_f$ (scalar) [S3, unofficial][S4, unofficial].
*   Number of samples $N$ (integer) [S1][S4, unofficial][S5].
*   `lindisp` (boolean): If true, samples are linear in disparity ($1/u$) rather than depth $u$ [S4, unofficial].
*   `perturb` (boolean): If true, uniform noise is added within each bin [S4, unofficial].

**Outputs:**
*   Array of sample depths $U \in \mathbb{R}^{N}$ [G].
*   Array of sample positions $P \in \mathbb{R}^{N \times 3}$ [G].

**Data Structures:**
*   `z_vals`: Tensor of shape $(N)$ or $(N_{\text{rays}}, N)$ storing depth values [S4, unofficial].
*   `t_vals`: Tensor of shape $(N)$ storing normalized parameters $t \in [0, 1]$ [S4, unofficial].

**Steps:**

1.  **Generate Normalized Parameters:**
    Create $N$ evenly spaced values $t_m$ in the interval $[0, 1]$ [S4, unofficial].
    $$ t_m = \frac{m}{N-1} \quad \text{for } m = 0, \dots, N-1 $$

2.  **Map to Depth (Linear or Disparity):**
    Compute the base depth values $z_m$ based on the `lindisp` flag [S4, unofficial].
    
    If `lindisp` is False (linear depth):
    $$ z_m = u_n (1 - t_m) + u_f t_m $$
    
    If `lindisp` is True (linear disparity):
    $$ z_m = \left( \frac{1 - t_m}{u_n} + \frac{t_m}{u_f} \right)^{-1} $$

3.  **Apply Stratification (Jittering):**
    Divide the depth interval into $N$ equal bins [S5]. For each sample index $i$, draw $r_i \sim U[0, 1]$ [S5]. If `perturb` is True, compute bin boundaries from adjacent anchor points: the lower bound is the first anchor or the midpoint between adjacent anchors, and the upper bound is the last anchor or the midpoint between adjacent anchors [S4, unofficial]. Jitter the depth within these bounds:
    $$ z_i = z_{\text{lower}, i} + r_i (z_{\text{upper}, i} - z_{\text{lower}, i}) $$
    If `perturb` is False, $z_i$ remains the deterministic anchor value from Step 2.

4.  **Compute 3D Positions:**
    Convert the depth values to 3D Cartesian coordinates using the ray origin and direction [S1][S4, unofficial].
    $$ P_i = p_l + z_i \cdot \omega $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def stratified_ray_sampling(origins, directions, near, far, num_samples, lindisp=False, perturb=True):
    """
    Generates stratified samples along rays.
    
    Args:
        origins: Tensor of shape (N_rays, 3)
        directions: Tensor of shape (N_rays, 3)
        near: Float, near plane distance
        far: Float, far plane distance
        num_samples: Int, number of samples per ray
        lindisp: Bool, if True sample in disparity space
        perturb: Bool, if True add uniform jitter, else use deterministic anchors
        
    Returns:
        z_vals: Tensor of shape (N_rays, num_samples)
        sample_points: Tensor of shape (N_rays, num_samples, 3)
    """
    # Step 1: Generate normalized t values
    t_vals = torch.linspace(0.0, 1.0, num_samples)
    
    # Step 2: Map to depth or disparity
    if lindisp:
        inv_near = 1.0 / near
        inv_far = 1.0 / far
        inv_z_vals = inv_near * (1.0 - t_vals) + inv_far * t_vals
        z_vals = 1.0 / inv_z_vals
    else:
        z_vals = near * (1.0 - t_vals) + far * t_vals
        
    # Step 3: Stratification (Jittering)
    if perturb:
        # Compute midpoints between adjacent anchors
        mids = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
        
        # Define bin boundaries: lower bounds and upper bounds
        lower = torch.cat([z_vals[..., :1], mids], dim=-1)
        upper = torch.cat([mids, z_vals[..., -1:]], dim=-1)
        
        # Draw uniform random noise per sample
        t_rand = torch.rand_like(z_vals)
        
        # Jitter within bins
        z_vals = lower + (upper - lower) * t_rand
        
    # Step 4: Compute 3D positions
    # Broadcast origins and directions to match z_vals shape
    sample_points = origins[:, None, :] + directions[:, None, :] * z_vals[:, :, None]
    
    return z_vals, sample_points
```

**Parameters:**
*   `num_samples` ($N$): Typically 64 for coarse network training, 128 for fine network training [S4, unofficial][S5].
*   `near` ($u_n$): Minimum depth, defined in configuration parameters (e.g., `cfg.min_depth`) [S3, unofficial].
*   `far` ($u_f$): Maximum depth, defined in configuration parameters (e.g., `cfg.max_depth`) [S3, unofficial].
*   `lindisp`: Boolean flag; if true, samples are linear in disparity ($1/u$) rather than depth $u$ [S4, unofficial].
*   `perturb`: Boolean flag; if true, adds uniform noise within each bin [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If `near` is 0, `lindisp` mode will cause division by zero in the disparity calculation [G].
*   **Boundary Conditions:** The implementation defines bins based on midpoints of the initial `linspace` anchors; the first and last bins use half-widths relative to the interval endpoints [S4, unofficial].

## Subtopics

### [Hierarchical Stratified Sampling](10554-hierarchical-stratified-sampling.md)
Divides the ray into bins and adaptively refines regions that contributed to the final color using a probabilistic function. Choose this when high-frequency details or thin structures require higher sampling density in specific areas.

### [Stratified Monte Carlo Radiance Estimate](1373-stratified-monte-carlo-radiance-estimate.md)
Uses stratified sampling to reduce variance in the radiance integral estimation. Choose this when unbiased variance reduction is the primary goal over geometric reconstruction.

### [Batch Stratified Sampling](2730-batch-stratified-sampling.md)
Optimizes the stratified sampling process for batched ray processing on GPUs. Choose this when rendering many rays simultaneously to maximize hardware utilization.

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray, where $N$ is the number of samples [G].
*   **Memory Complexity:** $O(N)$ per ray to store the sample depths and positions [G].
*   **Performance:** In coarse network training, $N=64$ provides a balance between speed and scene structure capture [S5]. In fine networks, $N=128$ is standard [S4, unofficial].
*   **Strengths:** Captures scene structure roughly during coarse training [S5]; adding uniform noise improves the feel and quality of training data [S2, unofficial].
*   **Limitations:** Does not adapt to scene content or density variations [S1].
*   **When to Use:** Standard volume rendering, NeRF coarse/fine passes, and acoustic volume rendering where uniform coverage is sufficient [S1][S4, unofficial][S5].

## Background
Stratified sampling is a fundamental technique in Monte Carlo integration and computer graphics [G]. In volume rendering, it is used to improve coarse-pass reconstruction quality [S4, unofficial]. It is also applied in acoustic volume rendering for neural impulse response fields to approximate integrals along rays [S1]. The method operates as a variant of uniform sampling that adds controlled jitter to break up regularity [S2, unofficial].

## Sources
[S1] Acoustic Volume Rendering for Neural Impulse Response Fields, https://doi.org/10.52202/079017-1417, fetched 2026-10-26
[S2] Fourier Feature Networks and Neural Volume Rendering, https://github.com/matajoh/fourier_feature_nets, fetched 2026-10-26 (unofficial)
[S3] omkarchittar/Neural_Surfaces, https://github.com/omkarchittar/Neural_Surfaces, fetched 2026-10-26 (unofficial)
[S4] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S5] ColNeRF: Collaboration for Generalizable Sparse Input Neural Radiance Field, https://doi.org/10.48550/arXiv.2312.09095, fetched 2026-10-29
