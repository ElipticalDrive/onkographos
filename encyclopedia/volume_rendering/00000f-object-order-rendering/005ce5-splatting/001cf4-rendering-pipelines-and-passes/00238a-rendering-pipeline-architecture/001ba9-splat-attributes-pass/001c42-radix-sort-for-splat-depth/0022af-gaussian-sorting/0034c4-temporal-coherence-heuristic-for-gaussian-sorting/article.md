# Temporal Coherence Heuristic for Gaussian Sorting
## Overview
A method that introduces a temporal coherence heuristic into the tile sorting phase of Gaussian Splatting rasterization, avoiding re-sorting of Gaussians whose depth order has not changed between frames [S1, unofficial]. It sets itself apart from standard per-frame sorting by relying on frame-to-frame motion continuity to skip redundant operations [G].

## How it works
### Inputs and outputs
- **Inputs**: Current frame's Gaussian parameters (position, covariance, opacity, etc.) projected to screen space [G]. Previous frame's sorted Gaussian depth order (or tile-level depth lists) [G]. A threshold or heuristic metric to determine if the depth order has changed significantly [G].
- **Outputs**: A valid draw list (sorted Gaussians) for the current frame [G]. A flag indicating whether the sort was skipped (reuse) or performed (refresh) [G].

### Data structures
- **Previous Frame State**: A copy of the sorted index array or tile-boundary depth lists from the previous frame [G].
- **Current Frame Projections**: Screen-space coordinates and depths of all Gaussians for the current frame [G].
- **Change Detection Buffer**: A boolean or counter per tile or per Gaussian indicating if a re-sort is required [G].

### Steps
1. **Project Gaussians**: Compute the screen-space position and depth ($z$) for all Gaussians in the current frame [G].
2. **Check Temporal Coherence**: Compare the current depth order with the stored previous frame's order [G].
   - If the depth order is deemed unchanged (within a tolerance or exact match), skip sorting [G].
   - If the depth order has changed, mark the tile or the entire scene for re-sorting [G].
3. **Conditional Sorting**:
   - If re-sorting is required: Perform the standard tile-based depth sort to generate the new draw list [G].
   - If re-sorting is skipped: Reuse the previous frame's sorted draw list directly [G].
4. **Update State**: Store the current frame's sorted order (or relevant metadata) as the previous frame's state for the next iteration [G].

### Formulas
Not given in the sources.

### Parameters
- **Tolerance Threshold**: A value defining the maximum allowable change in depth or position before a re-sort is triggered [G].
- **Sort Mode**: Determines the frequency of sorting [S2, unofficial]. See [Adaptive Sorting Refresh](20792-static-dynamic-depth-sorting-with-exact-reuse-certificate.md#adaptive-sorting-refresh) for related implementations [S2, unofficial].

### Edge cases and pitfalls
- **Precision Issues**: Floating-point precision in depth comparison may cause false positives or negatives [G]. Use a small epsilon when comparing depths [G].
- **Degenerate Input**: If all Gaussians are static, the heuristic should ideally skip sorting entirely after the first frame [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_frame(gaussians, previous_sorted_indices, tolerance):
    """
    Render a frame using temporal coherence heuristic for sorting.
    
    Args:
        gaussians: List of Gaussian objects with current position and depth.
        previous_sorted_indices: List of indices from the previous frame's sorted order.
        tolerance: Float, maximum allowed depth change to skip sorting.
        
    Returns:
        sorted_indices: List of indices for rendering.
        reuse_flag: Boolean, True if sorting was skipped, False if performed.
        current_depths: List of depths for the current frame.
    """
    # Step 1: Project Gaussians (Assume this is done by the rasterizer)
    current_depths = [g.depth for g in gaussians]
    
    # Step 2: Check Temporal Coherence
    # Compute current sorted order and compare with previous order
    current_sorted_indices = sorted(range(len(gaussians)), key=lambda i: current_depths[i])
    
    reuse_flag = False
    if current_sorted_indices == previous_sorted_indices:
        # Depth order unchanged, skip sorting
        sorted_indices = previous_sorted_indices
        reuse_flag = True
    else:
        # Depth order changed, perform full sort
        sorted_indices = current_sorted_indices
        reuse_flag = False
        
    # Step 4: Update State for next frame
    return sorted_indices, reuse_flag, current_depths
```

## Subtopics

### [Static-Dynamic Depth Sorting with Exact Reuse Certificate](20792-static-dynamic-depth-sorting-with-exact-reuse-certificate.md)
A rendering optimization for 4D Gaussian Splatting that reduces computational overhead during playback by selectively reusing previously committed depth orders. It separates Gaussians into static and dynamic sets, caches the static depth order, and verifies validity using a closed-form depth-motion bound. It sets itself apart from the parent method by providing a mathematically exact certificate for reuse rather than relying solely on heuristic temporal coherence, thereby guaranteeing visual consistency for reused frames. Choose it when exact visual consistency is required over heuristic speedups. [Static-Dynamic Depth Sorting with Exact Reuse Certificate](20792-static-dynamic-depth-sorting-with-exact-reuse-certificate.md)

### Adaptive Sorting Refresh
A variant that controls how frequently the depth sorting pass executes to balance performance and visual stability [S2, unofficial]. It introduces specific parameters to manage the trade-off between sorting cost and visual correctness [S2, unofficial].
- **SortMode**: An enum defining sorting frequency: `Always` (sort every frame), `SortEveryNFrames` (sort every N frames), or `CutoutsEveryNSorts` (sort only when cutouts change) [S2, unofficial].
- **SortRefreshRate**: A uint parameter (1-60) specifying the number of frames between sorts when `SortEveryNFrames` is active [S2, unofficial].
- **CutoutsRefreshRate**: A uint parameter (1-60) specifying the number of frames between cutout updates when `CutoutsEveryNSorts` is active [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: Not given in the sources.
- **Strengths**: Not given in the sources.
- **Limitations**: Not given in the sources.

## Background
The method was introduced in the Gaufre renderer [S1, unofficial]. It builds on the observation that in many applications, the depth order of Gaussians remains stable between frames, allowing for computational savings by reusing previous sorting results [G].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] wuyize25/gsplat-unity, https://github.com/wuyize25/gsplat-unity, fetched 2026-10-27 (unofficial)
