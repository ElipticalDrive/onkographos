# SDF-guided Sampling

Also called: Shao et al. SDF-guided Sampling, Surface-guided Sampling Strategy

## Overview
SDF-guided sampling is a ray sampling strategy that uses a surface field to estimate ray-surface intersections, followed by fine-grained sampling around the intersection point to accelerate rendering and emphasize the relationship between surface and radiance fields [S1, S2]. Unlike standard uniform or stratified sampling, this method leverages the geometric prior of the field to localize the surface, reducing the number of sampling points required for integration [S2]. It builds on [Surface Point Sampling for SDFs](2708-surface-point-sampling-for-sdfs.md) by explicitly using the field threshold crossing to define the sampling interval for the radiance field [S1, S2].

## How it works
**Inputs:**
- Ray origin $o$ and direction $d$.
- Depth bounds $[t_n, t_f]$.
- Surface field function $s(x)$, which outputs a scalar value (e.g., occupancy) [S2].
- Parameters: $N_s$ (number of coarse sampling points), $N_r$ (number of fine sampling points), $\delta$ (interval size for fine sampling), and threshold $\tau = 0.5$ [S2].

**Outputs:**
- A set of sample points $\{x_j\}$ concentrated around the surface intersection, used to query the radiance field [S2].

**Data Structures:**
- No complex data structures are required beyond the ray parameters and the surface field function [G]. The algorithm relies on sequential queries [G].

**Steps:**
1. **Coarse Sampling:** Generate $N_s$ uniformly spaced points along the ray within the depth bounds $[t_n, t_f]$ [S2]. For $i = 0, \dots, N_s-1$, compute $t_i = t_n + \frac{i}{N_s - 1}(t_f - t_n)$ and $x_i = o + t_i d$ [S2].
2. **Intersection Detection:** Query the surface field $s(x_i)$ for each coarse point [S2]. Identify the first intersection position $t_{int}$ as the smallest $t_i$ such that the surface field value exceeds the threshold $\tau$: $t_{int} = \min \{ t_i \mid s(x_i) \ge \tau \}$ [S2]. If no such point exists, the ray does not intersect the surface within bounds [G].
3. **Fine Sampling:** Define a fine-grained sampling interval of size $\delta$ centered at $t_{int}$ [S2]. Let $t_{start} = t_{int} - \delta/2$ and $t_{end} = t_{int} + \delta/2$ [S2]. Generate $N_r$ points within this interval to consider the radiance field surrounding the real surface [S2]. For $j = 0, \dots, N_r-1$, compute $t_j = t_{start} + \frac{j}{N_r - 1}(t_{end} - t_{start})$ and $x_j = o + t_j d$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sdf_guided_sampling(o, d, t_n, t_f, s_field, N_s=64, N_r=32, delta=0.1, threshold=0.5):
    # Step 1: Coarse sampling
    step = (t_f - t_n) / (N_s - 1) if N_s > 1 else 0
    coarse_ts = [t_n + i * step for i in range(N_s)]
    coarse_points = [o + t * d for t in coarse_ts]
    
    # Step 2: Find first intersection
    t_int = None
    for t_i, x_i in zip(coarse_ts, coarse_points):
        if s_field(x_i) >= threshold:
            t_int = t_i
            break
            
    if t_int is None:
        return []
    
    # Step 3: Fine sampling around intersection
    t_start = max(t_int - delta / 2.0, t_n)
    t_end = min(t_int + delta / 2.0, t_f)
    
    if t_end <= t_start:
        return []
        
    fine_step = (t_end - t_start) / (N_r - 1) if N_r > 1 else 0
    fine_ts = [t_start + j * fine_step for j in range(N_r)]
    return [o + t * d for t in fine_ts]
```

**Edge Cases and Pitfalls:**
- **No Intersection:** If the ray misses the surface, `t_int` remains `None` [G].
- **Threshold Sensitivity:** The choice of threshold $\tau$ affects the accuracy of the intersection estimate [G]. The source specifies 0.5 for the surface field $s$ [S2].
- **Interval Bounds:** The fine sampling interval $[t_{int} - \delta/2, t_{int} + \delta/2]$ must be clamped to $[t_n, t_f]$ to avoid sampling outside the valid depth range [G].

## Subtopics

### [Adaptive Binoctree Sampling](19250-adaptive-binoctree-sampling.md)
Adaptive Binoctree Sampling is a ray sampling strategy for optimizing neural implicit Signed Distance Functions (SDFs) from omnidirectional video. It solves the problem of inefficient surface localization in large unbounded scenes by replacing standard importance sampling with a hierarchical guide derived from a pre-built spherical binoctree. Unlike [SDF-guided Sampling](7324-sdf-guided-sampling.md) which may rely on generic distance estimates, this method uses coarse and fine sphoxels to conservatively bound the search space, offering superior accuracy over direct depth supervision methods.

### SDF-Guided Object Grounding
SDF-guided Object Grounding is an object grounding model that uses SDF features to guide attention in a Fast Point Transformer, correcting for the loss of fine-grained structure information when using evenly distributed grid coordinates [S3, unofficial]. It computes the surface projection point $c_i^{\text{proj}}$ for a grid coordinate $c_i$ as $c_i^{\text{proj}} = c_i + t_i$, where $t_i$ is the vector projecting $c_i$ to the nearest surface [S3, unofficial]. The projection vector $t_i$ is approximated using an MLP on the SDF feature $d_i$ of grid $c_i$: $t_i \approx \text{MLP}_1(d_i)$ [S3, unofficial]. This allows the model to capture spatial information and feature correlation more effectively than standard grid-based attention [S3, unofficial].

## Operating characteristics
- **Time Complexity:** The coarse sampling step takes $O(N_s)$ queries to the surface field [G]. The fine sampling step takes $O(N_r)$ queries to the radiance field [S2]. Total complexity is $O(N_s + N_r)$ [G]. Since $N_r$ is typically much smaller than the total points in uniform sampling, this method can be faster if the surface intersection is found quickly [S2].
- **Memory Complexity:** $O(1)$ auxiliary memory, as it only stores the current ray parameters and sample points [G].
- **Measured Performance:** The method is described as "much faster" compared to NeRF sampling due to fewer sampling points needed for integration [S2]. Specific metrics (FPS, PSNR) are not provided in the sources [S2].
- **Strengths:** Accelerates rendering by concentrating samples near the surface; emphasizes the relationship between surface and radiance fields, facilitating training [S2].
- **Limitations:** Requires a well-trained surface field $s(x)$; performance degrades if the surface field is inaccurate or if the ray misses the surface [G]. The choice of $\delta$ and $N_r$ is critical and may need tuning [G].
- **When to Use:** When a surface field is available and the scene has a well-defined surface; when rendering speed is a priority and the surface is the primary focus [S2].

## Background
The method was proposed by Shao et al. [SZZ* 22] and is cited in [S1]. It is also known as the "Surface-guided Sampling Strategy" in the context of the DoubleField network [S2]. The approach leverages the geometric prior provided by SDFs to improve the efficiency of neural radiance field rendering [S1, S2].

## Sources
[S1] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S2] DoubleField: Bridging the Neural Surface and Radiance Fields for High-fidelity Human Reconstruction and Rendering, https://doi.org/10.1109/cvpr52688.2022.01541, fetched 2026-10-29
[S3] HIGS: Hierarchical Implicit Grids for Joint Geometric and Semantic Scene Understanding, https://doi.org/10.48550/arxiv.2609.38620, fetched 2026-10-26 (unofficial)
