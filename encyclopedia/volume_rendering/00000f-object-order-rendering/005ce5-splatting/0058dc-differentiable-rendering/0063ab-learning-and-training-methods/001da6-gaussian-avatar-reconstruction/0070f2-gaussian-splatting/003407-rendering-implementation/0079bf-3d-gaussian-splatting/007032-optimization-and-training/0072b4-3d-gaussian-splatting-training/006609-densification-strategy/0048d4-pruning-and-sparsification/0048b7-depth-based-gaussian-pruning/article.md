# Depth-Based Gaussian Pruning


## Overview
Depth-Based Gaussian Pruning is a strategy that varies the pruning threshold based on the relative depth (z-axis value) of 3D Gaussians to preserve points at the far plane in forward-facing scenes [S1]. It distinguishes itself from standard uniform pruning by applying the lowest threshold to the farthest Gaussians, thereby compensating for the sparsity of primitives at the scene's depth extremes [S1].

## How it works
**Inputs:**
*   Set of 3D Gaussians $\mathcal{G} = \{g_1, \dots, g_N\}$, where each $g_i$ has position $\mathbf{p}_i = (x_i, y_i, z_i)$ and opacity $\alpha_i$ [G].
*   Base pruning threshold $t_p$ [S1].
*   Depth-based multiplier $w_p$ [S1].

**Outputs:**
*   Pruned set of 3D Gaussians $\mathcal{G}' \subset \mathcal{G}$ [G].

**Data Structures:**
*   Gaussian attributes are stored in contiguous arrays (e.g., Structure of Arrays) for efficient access during the pruning pass [Parent]. The position array contains the z-coordinate $z_i$ for each Gaussian [S1].

**Steps:**
1.  **Calculate Relative Depth:** For each Gaussian $g_i$, determine its relative depth. In forward-facing scenes, this is defined as the z-axis value of the Gaussian's position [S1]. Let $z_i$ be this value.
2.  **Determine Effective Threshold:** Calculate the depth-dependent effective threshold $t_{\text{eff}}(z_i)$. The source states that the base threshold $t_p$ is scaled by a multiplier determined by relative depth, such that the lowest threshold is applied to the farthest point [S1]. The exact functional form for the depth-dependent scaling is not provided in the sources [S1]. A standard implementation linearly interpolates the scaling factor between 1.0 at the near plane and $1/w_p$ at the far plane [G].
3.  **Evaluate Pruning Condition:** For each Gaussian $g_i$, compare its opacity $\alpha_i$ against the depth-dependent effective threshold $t_{\text{eff}}(z_i)$ [S1].
4.  **Prune:** If $\alpha_i < t_{\text{eff}}(z_i)$, remove $g_i$ from the set [S1].
5.  **Compaction:** Remove the pruned Gaussians from the data structure to maintain contiguous memory access for the rasterizer [Parent].

**Parameters:**
*   $t_p$: Base 3D Gaussian pruning threshold. Value: $5 \times 10^{-3}$ for real defocus blur dataset [S1]. Value: $1 \times 10^{-2}$ for real camera motion blur dataset [S1].
*   $w_p$: Pruning threshold multiplier based on depth. Value: 3 [S1].

**Edge Cases and Pitfalls:**
*   **Forward-Facing Assumption:** This method relies on the z-axis value representing relative depth from any viewpoint. It is not suitable for non-forward-facing or omnidirectional scenes where z-depth does not correlate with distance from the camera center [S1].
*   **Depth Range Calculation:** If all Gaussians share the same z-coordinate, the relative depth normalization denominator becomes zero. A guard clause must clamp the denominator to a minimum positive value (e.g., $10^{-6}$) to prevent division by zero [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def depth_based_pruning(gaussians, t_p, w_p):
    """
    Prune Gaussians based on depth-dependent threshold.
    
    Args:
        gaussians: List of Gaussian objects with attributes .z (position z) and .alpha (opacity).
        t_p: Base pruning threshold.
        w_p: Depth multiplier (set to 3).
        
    Returns:
        List of pruned Gaussians.
    """
    if not gaussians:
        return []
        
    z_values = [g.z for g in gaussians]
    z_min = min(z_values)
    z_max = max(z_values)
    z_range = z_max - z_min
    if z_range < 1e-6:
        z_range = 1e-6  # Guard against division by zero [G]
        
    pruned_gaussians = []
    for g in gaussians:
        # Linear interpolation of scaling factor: 1.0 at near, 1/w_p at far [G]
        relative_depth = (g.z - z_min) / z_range
        scaling_factor = 1.0 - relative_depth * (1.0 - 1.0 / w_p)
        t_eff = t_p * scaling_factor
        
        if g.alpha >= t_eff:
            pruned_gaussians.append(g)
            
    return pruned_gaussians
```

## Subtopics

### [Advance Floater Pruning](17398-advance-floater-pruning.md)
Advance Floater Pruning is an explicit and adaptive operator designed to identify and eliminate undesired floating artifacts (misplaced Gaussians) in 3D Gaussian Splatting (3DGS) representations, particularly in sparse-view synthesis settings. It distinguishes itself from standard pruning by analyzing the per-pixel relative difference between mode-selected depth and alpha-blended depth to detect "floaters"—low-opacity Gaussians positioned close to the camera center that cause misalignment between depth metrics. Unlike Depth-Based Gaussian Pruning, which adjusts thresholds based on relative scene depth to preserve far-plane points, this method targets geometric inconsistencies caused by near-camera floaters depleting the transmittance budget early. Choose this method when dealing with sparse-view inputs prone to near-camera artifacts; choose Depth-Based Gaussian Pruning when working with forward-facing scenes requiring far-plane detail preservation.

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of Gaussians, as it requires a single pass to evaluate opacity against the depth-dependent threshold [G].
*   **Memory Complexity:** $O(N)$ for storing the Gaussian attributes [G].
*   **Strengths:** Effectively preserves geometric detail at the far plane of forward-facing scenes, which is often under-represented due to sparsity [S1].
*   **Limitations:** Only applicable to forward-facing scenes where z-depth correlates with camera distance [S1]. Not robust to scenes with significant depth variation in the x-y plane that does not align with the z-axis [S1].
*   **When to use:** Forward-facing datasets (e.g., DeblurNeRF) where far-plane sparsity degrades reconstruction quality [S1].
*   **When not to use:** Omnidirectional, indoor, or highly non-forward-facing scenes where z-axis position does not reliably indicate camera distance [S1].

## Background
Originated in the context of Deblurring 3D Gaussian Splatting to address the sparsity of Gaussians at the far end of forward-facing scenes in the DeblurNeRF dataset [S1]. It was introduced to improve reconstruction quality in scenarios involving camera motion blur and defocus blur by ensuring sufficient point coverage at depth [S1].

## Sources
[S1] Deblurring 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-73636-0_8, fetched 2026-10-26
