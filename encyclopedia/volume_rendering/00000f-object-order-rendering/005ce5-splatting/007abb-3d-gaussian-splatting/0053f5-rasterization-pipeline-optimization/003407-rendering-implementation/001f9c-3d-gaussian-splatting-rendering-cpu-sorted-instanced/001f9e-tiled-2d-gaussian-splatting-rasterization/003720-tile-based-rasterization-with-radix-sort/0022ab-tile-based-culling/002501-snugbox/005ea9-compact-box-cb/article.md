# Compact Box (CB)
## Overview
Compact Box (CB) is a preprocessing optimization for rasterization that reduces the number of Gaussian-tile pairs by tightening the effective support region of 2D Gaussians, eliminating unnecessary pairs where the Gaussian has negligible impact on pixels within a tile [S1]. It builds upon the precise tile-intersection strategy of Speedy-Splat to further reduce the effective 2D Gaussian region and eliminate redundant pairs [S1].

## How it works
**Inputs and Outputs:**
- **Input:** 2D Gaussian parameters (opacity $\sigma_i$, 2D mean $\mu_{i2D}$, 2D covariance $\Sigma_{i2D}$), tile grid configuration, and scaling factor $\beta$ [S1].
- **Output:** A pruned set of relevant Gaussian-tile pairs for rasterization [S1].

**Data Structures:**
The method relies on the standard 2D Gaussian representation used in 3D Gaussian Splatting [G]. The covariance matrix $\Sigma_{i2D}$ is decomposed into rotation and scaling components, but for the CB calculation, the inverse covariance $\Sigma_{i2D}^{-1}$ is used directly in the Mahalanobis distance calculation [S1].

**Steps:**
1. **Calculate Modified Alpha:** For a given pixel $p$ and the $i$-th Gaussian, compute the alpha value using the modified equation that incorporates the scaling factor $\beta$:
   $$ \alpha_i(p) = \sigma_i \cdot \exp\left(-\frac{\beta}{2} (p - \mu_{i2D})^\top \Sigma_{i2D}^{-1} (p - \mu_{i2D})\right) $$
   where $\sigma_i$ is the opacity, $\mu_{i2D}$ is the 2D mean position, $\Sigma_{i2D}$ is the 2D covariance matrix, and $\beta$ is the scaling factor [S1]. The term $(p - \mu_{i2D})^\top \Sigma_{i2D}^{-1} (p - \mu_{i2D})$ represents the squared Mahalanobis distance [S1].
2. **Determine Effective Support:** Use the modified alpha equation to define the effective support region of the 2D Gaussian [S1]. A smaller $\beta$ yields a tighter ellipse around the mean $\mu_{i2D}$, reducing the spatial extent and limiting the number of pixels influenced by the Gaussian [S1].
3. **Integrate with SnugBox:** Integrate the modified alpha equation into the SnugBox implementation [S1]. The parameter $\beta$ further reduces the 2D Gaussian footprint and shrinks its intersection region with tiles [S1].
4. **Prune Gaussian-Tile Pairs:** Use the reduced footprint to determine which Gaussian-tile pairs are relevant [S1]. Pairs where the Gaussian has negligible impact on pixels within a tile are eliminated [S1]. This is typically done using the `accutile` method from Speedy-Splat, which performs precise tile intersection based on the compacted region [S1].

**Parameters:**
- $\beta$: A scaling factor that flexibly controls the effective support region of each 2D Gaussian [S1]. A smaller $\beta$ yields a tighter ellipse around the mean, reducing spatial extent and limiting pixels influenced by the Gaussian [S1]. Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
- **Precision:** The calculation involves matrix inversion ($\Sigma_{i2D}^{-1}$) and exponential functions [S1]. Numerical stability should be ensured for degenerate covariances [G].
- **Boundary Conditions:** The method relies on the precise tile intersection logic of SnugBox [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compact_box_cull(gaussians, tiles, beta):
    """
    Computes relevant Gaussian-tile pairs using Compact Box optimization.
    
    Args:
        gaussians: list of dicts with keys 'sigma', 'mu_2d' (2,), 'Sigma_2d' (2,2)
        tiles: list of dicts with keys 'min' (2,), 'max' (2,)
        beta: float scaling factor
        
    Returns:
        list of (gaussian_index, tile_index) pairs
    """
    pairs = []
    for i, g in enumerate(gaussians):
        # Compute inverse covariance for Mahalanobis distance [S1]
        Sigma_inv = np.linalg.inv(g['Sigma_2d'])
        mu = g['mu_2d']
        sigma = g['sigma']

        # Compute compacted bounding box from Mahalanobis distance threshold
        # The exponent threshold c defines the support: beta/2 * d^2 <= c
        # Using c=1 as a standard threshold [G]
        eigenvalues = np.linalg.eigvalsh(g['Sigma_2d'])
        radii = np.sqrt(2 * eigenvalues / beta)
        min_pt = mu - radii
        max_pt = mu + radii

        # Axis-aligned bounding box intersection check
        for j, t in enumerate(tiles):
            if min_pt[0] <= t['max'][0] and max_pt[0] >= t['min'][0] and \
               min_pt[1] <= t['max'][1] and max_pt[1] >= t['min'][1]:
                pairs.append((i, j))
                
    # Precise tile intersection is refined using Speedy-Splat's accutile method [S1]
    return pairs
```

## Operating characteristics
- **Time Complexity:** Reduces the number of Gaussian-tile pairs, leading to faster rasterization [S1].
- **Memory Complexity:** Reduces memory usage associated with storing and processing Gaussian-tile pairs [S1].
- **Measured Performance:** The sources do not provide specific performance metrics for CB alone, but FastGS (which integrates CB) achieves an average training time of around 100 seconds per scene [S1].
- **Strengths:** Further reduces computational redundancy compared to vanilla 3DGS and Speedy-Splat by eliminating Gaussians with negligible impact on tiles [S1].
- **Limitations:** Requires careful tuning of $\beta$ to balance between pruning efficiency and rendering quality [S1]. Typical values are not given in the sources.
- **When to Use:** Use when rendering efficiency is critical and the scene contains many Gaussians with negligible impact on certain tiles [S1].
- **When Not to Use:** Not given in the sources.

## Background
Compact Box (CB) was introduced in the paper "FastGS: Training 3D Gaussian Splatting in 100 Seconds" [S1]. It builds upon the precise tile-intersection strategy of Speedy-Splat to further reduce the effective 2D Gaussian region and eliminate unnecessary Gaussian-tile pairs [S1]. The method addresses the computational redundancy introduced by the 3-sigma rule in vanilla 3DGS and the remaining negligible Gaussians in Speedy-Splat [S1].

## Sources
[S1] FastGS: Training 3D Gaussian Splatting in 100 Seconds, https://doi.org/10.48550/arxiv.2511.04283, fetched 2026-10-26
