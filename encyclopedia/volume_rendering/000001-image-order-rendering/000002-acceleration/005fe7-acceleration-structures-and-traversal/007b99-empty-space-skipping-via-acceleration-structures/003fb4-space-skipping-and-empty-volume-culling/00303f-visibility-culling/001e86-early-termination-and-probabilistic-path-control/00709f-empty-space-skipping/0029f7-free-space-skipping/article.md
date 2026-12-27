# Free Space Skipping

Also called: Coarse/Fine Density Threshold Skipping, Training-Time Bounding Box, Two-stage Free Space Skipping

## Overview
Free space skipping is an acceleration technique for volume rendering that avoids computing expensive view-dependent color models for points located in transparent or low-density regions of the scene [S1, S3]. It operates by querying a hierarchy of density representations—typically a coarse voxel grid followed by a fine voxel grid—and discarding samples where the activated alpha falls below specific thresholds [S1, S3].

## How it works
**Inputs:**
*   Ray origin $\mathbf{x}_0$ and direction $\mathbf{d}$ [G].
*   Coarse density voxel grid $V^{(\text{density})}_{(c)}$ [S1].
*   Fine density voxel grid $V^{(\text{density})}_{(f)}$ [S1].
*   Thresholds $\tau^{(c)}$ and $\tau^{(f)}$ [S1].
*   Bounding box (BBox) of the scene [S1, S3].

**Outputs:**
*   A set of valid sample points $\{\mathbf{x}_i\}$ for which the view-dependent color model must be evaluated [S1].

**Data Structures:**
*   $V^{(\text{density})}_{(c)}$: A 3D tensor storing density/alpha values. Access uses standard grid lookup [G].
*   $V^{(\text{density})}_{(f)}$: A 3D tensor storing higher-resolution density/alpha values. Access uses standard grid lookup [G].

**Parameters:**
*   $\tau^{(c)}$: Coarse threshold. Typical value: $10^{-3}$ [S1].
*   $\tau^{(f)}$: Fine threshold. Typical value: $10^{-4}$ [S1].

**Algorithm:**
1.  **Ray-BBox Intersection:** Compute the intersection interval $[t_{\text{near}}, t_{\text{far}}]$ of the ray with the scene BBox. Do not adjust $t_{\text{near}}$ if $\mathbf{x}_0$ is already inside the BBox [S1, S3].
2.  **Ray Filtering:** Discard rays that do not intersect the known free space (the BBox) [S3].
3.  **Point Sampling & Skipping:** For each sample point $\mathbf{x}$ along the ray within $[t_{\text{near}}, t_{\text{far}}]$:
    a.  **Coarse Check:** Query $V^{(\text{density})}_{(c)}$ at $\mathbf{x}$. If the activated alpha is less than $\tau^{(c)}$, skip the point (treat as known free space) [S1, S3].
    b.  **Fine Check:** If the coarse check passes, query $V^{(\text{density})}_{(f)}$ at $\mathbf{x}$. If the activated alpha is less than $\tau^{(f)}$, skip the point (filters unknown space with low activation) [S1, S3].
    c.  **Color Evaluation:** If both checks pass, query the view-dependent color model for color and opacity at $\mathbf{x}$ [S1, S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def free_space_skip_ray(x0, d, bbox_min, bbox_max, V_coarse, V_fine, V_color, tau_c, tau_f, step):
    # 1. Ray-BBox Intersection (Slab method)
    t_min, t_max = 0.0, float('inf')
    for i in range(3):
        if d[i] == 0:
            if x0[i] < bbox_min[i] or x0[i] > bbox_max[i]:
                return []
        else:
            t1 = (bbox_min[i] - x0[i]) / d[i]
            t2 = (bbox_max[i] - x0[i]) / d[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
            
    if t_min > t_max or t_max < 0:
        return []
        
    # Adjust t_near if origin is inside bbox [S1, S3]
    inside = all(bbox_min[i] <= x0[i] <= bbox_max[i] for i in range(3))
    t_near = 0.0 if inside else t_min
    t_far = t_max
    
    valid_points = []
    t = t_near
    while t <= t_far:
        x = x0 + t * d
        
        # 2a. Coarse Check: Query coarse density at x [G]
        alpha_c = 0.0 # Query coarse density grid at x
        if alpha_c < tau_c:
            t += step
            continue
            
        # 2b. Fine Check: Query fine density at x [G]
        alpha_f = 0.0 # Query fine density grid at x
        if alpha_f < tau_f:
            t += step
            continue
            
        # 2c. Color Evaluation: Query view-dependent color model [G]
        color = 0.0 # Query view-dependent color model at x
        valid_points.append((x, color))
        
        t += step
        
    return valid_points
```

**Edge Cases and Pitfalls:**
*   **Zero Thresholds:** Setting $\tau^{(c)} = 0$ and $\tau^{(f)} = 0$ disables skipping, leading to out-of-memory (OOM) errors during the fine stage due to excessive memory usage [S1].
*   **Quality Degradation:** Setting $\tau^{(c)} = 0$ while keeping $\tau^{(f)} > 0$ degrades rendering quality because the coarse stage's priors are ignored [S1].
*   **Initialization Conflict:** Low-density initialization and free space skipping cannot be applied simultaneously [S1].

## Operating characteristics
*   **Time Complexity:** Querying $V^{(\text{density})}_{(c)}$ is faster than querying $V^{(\text{density})}_{(f)}$, which is faster than querying view-dependent colors [S1, S3]. Free space skipping improves fine-stage efficiency in both training and testing [S1].
*   **Memory Complexity:** Reduces memory consumption by skipping points in free space, preventing out-of-memory errors when thresholds are properly set [S1].
*   **Strengths:** Removes irrelevant samples in transparent regions; improves training efficiency [S1].
*   **Limitations:** Requires careful threshold tuning; low-density initialization and free space skipping cannot be applied simultaneously [S1].
*   **When to use:** Scenes with significant transparent/empty space using voxel-based representations [S1].

## Background
Free space skipping was introduced in Direct Voxel Grid Optimization by Sun et al. in 2022 [S1]. It addresses the computational bottleneck of querying view-dependent color models for every sample point [S1]. By leveraging efficient voxel grid lookups, it enables super-fast convergence in radiance field reconstruction [S1]. It is primarily used in neural rendering pipelines utilizing multi-resolution voxel grids [S1].

## Sources
[S1] Direct Voxel Grid Optimization: Super-fast Convergence for Radiance Fields Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00538, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Direct Voxel Grid Optimization: Super-Fast Convergence ..., https://openaccess.thecvf.com/content/CVPR2022/papers/Sun_Direct_Voxel_Grid_Optimization_Super-Fast_Convergence_for_Radiance_Fields_Reconstruction_CVPR_2022_paper.pdf, fetched 2026-10-29
