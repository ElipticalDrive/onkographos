# Opacity-Thresholded Tile Intersection Filtering

Also called: Alpha-threshold Gaussian Filtering, Synergistic Filtering with Tile Intersections

## Overview
This method filters out 3D Gaussians with low opacity during the tile intersection phase, preventing their axis-aligned bounding boxes (AABBs) from being considered for further processing [S1]. It solves the problem of redundant computation caused by large, mostly transparent Gaussians that intersect many tiles but contribute negligible visual information [S1]. It differs from sibling methods like [Tile-Based Culling](2819-tile-based-culling.md) by applying the filter immediately during tile intersection to reduce the number of duplicated Gaussians before the global radix sort, rather than after [S1].

## How it works
**Inputs and Outputs:**
*   Input: 3D Gaussian parameters (position, covariance, opacity $\tau$) [S1].
*   Output: A filtered list of (Gaussian, Tile) pairs for rasterization [S1].

**Data Structures:**
*   No new data structures are introduced [S1]. The method modifies the generation of the work items fed into the [Tile-based Rasterization with Radix Sort](7921-tile-based-rasterization-with-radix-sort.md) pipeline [S1].

**Steps:**
1. During tile intersection, for each candidate (Gaussian, Tile) pair, evaluate the Gaussian's opacity $\tau$ against the alpha-threshold $\epsilon$ [S1].
2. If $\tau < \epsilon$, discard the pair immediately and treat the Gaussian's AABB as empty for this tile [S1].
3. If $\tau \ge \epsilon$, retain the pair for subsequent sorting and rasterization [S1].

**Parameters:**
*   $\epsilon$: Alpha-threshold. Gaussians with opacity $\tau < \epsilon$ are filtered [S1]. Typical values are not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def filter_gaussians_by_opacity(gaussians, tiles, epsilon):
    """
    Filter Gaussians based on opacity during tile intersection.
    
    Args:
        gaussians: List of dicts with 'aabb_min', 'aabb_max' (screen space), 'opacity'.
        tiles: List of dicts with 'id', 'x_min', 'x_max', 'y_min', 'y_max'.
        epsilon: Float threshold for opacity filtering.
        
    Returns:
        List of (gaussian_index, tile_id) pairs that pass the filter.
    """
    valid_pairs = []
    
    for g_idx, g in enumerate(gaussians):
        for tile in tiles:
            # Check AABB-tile intersection
            if (g['aabb_min'][0] <= tile['x_max'] and g['aabb_max'][0] >= tile['x_min'] and
                g['aabb_min'][1] <= tile['y_max'] and g['aabb_max'][1] >= tile['y_min']):
                # Apply opacity threshold immediately during intersection
                if g['opacity'] >= epsilon:
                    valid_pairs.append((g_idx, tile['id']))
                # Else: Filter out (do not add to list)
                
    return valid_pairs
```

## Subtopics

### Backend-Specific Threshold Application Semantics
Different rasterizer backends implement the opacity threshold check with varying semantics regarding non-empty support and caps [S2, unofficial]. The exported lookup table stores absolute thresholds $m_g \tau_0$ [S2, unofficial]. The default Speedy-Splat path uses these thresholds directly without an opacity-relative cap, and a threshold at or above Gaussian opacity $\alpha_g$ yields zero tile pairs [S2, unofficial]. The 2DGS and Scaffold-GS threshold-bound ports likewise reject primitives whose opacity cannot exceed the selected threshold, which changes their participation in a render but not the stored checkpoint parameters [S2, unofficial]. The FastGS port instead applies $\min(m_g \tau_0, 0.95\alpha_g)$ as the effective threshold cap, and subtracts $10^{-6}$ from the capped value when the cap binds before constructing its backend-specific extent [S2, unofficial]. Preserving non-empty support is not a method-wide invariant, and an all-one policy (thresholds set to maximum) does not guarantee reproduction of every backend's native pair list solely from multiplier values due to differing cap and subtraction rules [S2, unofficial].

## Operating characteristics
*   **Performance:** Combining this modification with other optimizations decreased rendering time on the Bicycle scene at native resolution by a factor of 3.77 and GPU memory usage by a factor of 2.11 compared to the reference [S1].
*   **Scaling:** The performance gains are greatest at higher rendering resolutions, as there are more duplicated Gaussians and hence more $\alpha$-computations [S1].
*   **Consistency:** Render times become more consistent, particularly on scenes with large, mostly transparent 3D Gaussians, which previously affected a significant number of tiles for certain views [S1].
*   **Image Quality:** The modifications have no effect on image quality [S1].
*   **Limitations:** On low-resolution scenes, increasing tile size to compensate can increase average render time, such as to 9.77 ms on the Bicycle scene, illustrating why tile sizes are only increased at higher resolutions [S1].

## Background
This method was introduced in the paper "Fast 3D Gaussian Splatting Rendering via Easily Integrable Improvements" [S1]. It addresses inefficiencies in the original Gaussian Splatting rasterization pipeline where transparent Gaussians were processed unnecessarily [S1].

## Sources
[S1] Fast 3D Gaussian Splatting Rendering via Easily Integrable Improvements, https://doi.org/10.1109/lsp.2024.3521379, fetched 2026-10-26
[S2] TileSkipper: Region-Adaptive Tile Pruning for 3D Gaussian Splatting, https://arxiv.org/abs/2610.09343, fetched 2026-10-29 (unofficial)
