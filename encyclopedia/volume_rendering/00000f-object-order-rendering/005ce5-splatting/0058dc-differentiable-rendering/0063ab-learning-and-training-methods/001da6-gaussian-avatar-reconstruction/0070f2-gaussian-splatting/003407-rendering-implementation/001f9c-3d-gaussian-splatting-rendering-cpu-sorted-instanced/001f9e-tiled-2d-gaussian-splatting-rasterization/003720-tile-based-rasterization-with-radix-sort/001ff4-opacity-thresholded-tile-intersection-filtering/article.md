# Opacity-Thresholded Tile Intersection Filtering

Also called: Alpha-threshold Gaussian Filtering, Synergistic Filtering with Tile Intersections

## Overview
This method filters out 3D Gaussians with low opacity during the tile intersection phase, preventing their axis-aligned bounding boxes (AABBs) from being considered for further processing [S1]. It solves the problem of redundant computation caused by large, mostly transparent Gaussians that intersect many tiles but contribute negligible visual information [S1]. It differs from sibling methods like [Tile-Based Culling](2819-tile-based-culling.md) by applying the filter specifically at the intersection stage to reduce the number of duplicated Gaussians before sorting, rather than after [S1].

## How it works
**Inputs and Outputs:**
*   Input: 3D Gaussian parameters (position, covariance, opacity $\tau$) [S1].
*   Output: A filtered list of (Gaussian, Tile) pairs for rasterization [S1].

**Data Structures:**
*   No new data structures are introduced. The method modifies the generation of the work items fed into the [Tile-based Rasterization with Radix Sort](7921-tile-based-rasterization-with-radix-sort.md) pipeline [S1].

**Steps:**
1.  For each 3D Gaussian $g$, calculate its projected 2D AABB on the screen [S1].
2.  Determine the set of tiles intersected by this AABB [S1].
3.  For each intersected tile, check the Gaussian's opacity $\tau$ against a threshold $\epsilon$ [S1].
4.  If $\tau < \epsilon$, discard this (Gaussian, Tile) pair. The Gaussian is treated as having an empty AABB for this tile [S1].
5.  If $\tau \ge \epsilon$, keep the pair for subsequent sorting and rasterization [S1].

**Parameters:**
*   $\epsilon$: Alpha-threshold. Not given in the sources [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def filter_gaussians_by_opacity(gaussians, tile_bounds, epsilon):
    """
    Filter Gaussians based on opacity during tile intersection.
    
    Args:
        gaussians: List of dicts with 'aabb_min', 'aabb_max' (screen space), 'opacity'.
        tile_bounds: List of dicts with 'id', 'x_min', 'x_max', 'y_min', 'y_max'.
        epsilon: Float threshold for opacity filtering.
        
    Returns:
        List of (gaussian_index, tile_id) pairs that pass the filter.
    """
    valid_pairs = []
    
    for g_idx, g in enumerate(gaussians):
        # [G] Standard 3D-to-2D projection and 3-sigma AABB computation assumed from parent pipeline
        for tile in tile_bounds:
            # Check AABB-tile intersection
            if (g['aabb_min'][0] <= tile['x_max'] and g['aabb_max'][0] >= tile['x_min'] and
                g['aabb_min'][1] <= tile['y_max'] and g['aabb_max'][1] >= tile['y_min']):
                # Apply opacity threshold
                if g['opacity'] >= epsilon:
                    valid_pairs.append((g_idx, tile['id']))
                # Else: Filter out (do not add to list)
                
    return valid_pairs
```

## Subtopics

### Backend-Specific Threshold Application Semantics
Different rasterizer backends implement the opacity threshold check with varying semantics regarding "non-empty support" and caps [S2, unofficial].
*   **Speedy-Splat Path:** Uses the exported absolute threshold $m_g \tau_0$ directly. If the threshold is greater than or equal to the Gaussian opacity $\alpha_g$, zero tile pairs are yielded [S2, unofficial].
*   **2DGS and Scaffold-GS Ports:** Reject primitives whose opacity cannot exceed the selected threshold. This affects participation in rendering but not stored checkpoint parameters [S2, unofficial].
*   **FastGS Port:** Applies a cap to the effective threshold: $\min(m_g \tau_0, 0.95\alpha_g)$. If the cap binds (i.e., $0.95\alpha_g < m_g \tau_0$), it subtracts $10^{-6}$ from the capped value before constructing the backend-specific extent [S2, unofficial].
*   **Pitfall:** Preserving non-empty support is not a method-wide invariant. An "all-one" policy (thresholds set to maximum) does not guarantee reproduction of every backend's native pair list solely from multiplier values due to differing cap and subtraction rules [S2, unofficial].

## Operating characteristics
*   **Performance:** Combining this modification with other optimizations decreased rendering time on the Bicycle scene at native resolution by a factor of 3.77 and GPU memory usage by a factor of 2.11 compared to the reference [S1].
*   **Scaling:** The performance gains are greatest at higher rendering resolutions, as there are more duplicated Gaussians and hence more $\alpha$-computations [S1].
*   **Consistency:** Render times become more consistent, particularly on scenes with large, mostly transparent 3D Gaussians, which previously affected a significant number of tiles for certain views [S1].
*   **Image Quality:** The modifications have no effect on image quality [S1].
*   **Limitations:** On low-resolution scenes, increasing tile size to compensate can increase average render time (e.g., to 9.77 ms on the Bicycle scene), illustrating why tile sizes are only increased at higher resolutions [S1].

## Background
This method was introduced in the paper "Fast 3D Gaussian Splatting Rendering via Easily Integrable Improvements" [S1]. It addresses inefficiencies in the original Gaussian Splatting rasterization pipeline where transparent Gaussians were processed unnecessarily [S1].

## Sources
[S1] Fast 3D Gaussian Splatting Rendering via Easily Integrable Improvements, https://doi.org/10.1109/lsp.2024.3521379, fetched 2026-10-26
[S2] TileSkipper: Region-Adaptive Tile Pruning for 3D Gaussian Splatting, https://arxiv.org/abs/2610.09343, fetched 2026-10-29 (unofficial)
