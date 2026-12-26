# History Rejection
## Overview
History Rejection is a history validation technique used in temporal anti-aliasing to mitigate ghosting artifacts by discarding a portion of historical pixel data deemed invalid or stale [S1, unofficial]. It addresses the problem of temporal accumulation errors in participating media, where direct comparison between aliased current frame samples and history leads to spatial and temporal instability [S1, unofficial]. In this context, dynamically adjusting the blend factor based on validation results is referred to as adaptive blending [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Current frame sample ($C$), historical frame sample ($H$), base blend factor ($\alpha_{base}$), neighborhood samples.
- Output: Updated blend factor ($\alpha'$).

**Data Structures:**
- Pixel history buffer: Stores accumulated color/radiance values from previous frames [S1, unofficial].
- Error estimate buffer: Stores the raw difference metrics between $C$ and $H$ before filtering [G].

**Steps:**
1. **Compute Error Estimate:** Calculate the difference between the current frame sample and the historical sample [S1, unofficial]. Direct comparison is unstable due to inevitable aliasing in current frame samples [S1, unofficial].
2. **Filter Error Estimate:** Apply a box filter to the error estimate to stabilize the detection of stale history [S1, unofficial].
3. **Detect Stale History:** Analyze the filtered error estimate to determine if the history is stale [S1, unofficial]. Staleness is indicated by drastic changes in light color or intensity [S1, unofficial].
4. **Adjust Blend Factor ($\alpha$):**
   - **Hard Reject:** If stale history is detected, set $\alpha$ to $1$ [S1, unofficial].
   - **Soft Reject:** Limit $\alpha$ to a high minimum value to ensure some history is always blended in with the new frame, providing a smoother transition [S1, unofficial].
   - **Adaptive Blending:** Adjust $\alpha$ based on the color extent of a neighborhood of current frame samples [S1, unofficial]. If the color bounding box is small (flat color), the previous frame contribution is reduced to help large flat areas appear more quickly and reduce ghosting [S1, unofficial]. If the color range is large (sharp edge, undersampled feature, or noisy region), the blend factor is reduced to introduce temporal blurring [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def history_rejection(current_sample, history_sample, base_alpha, neighborhood_samples):
    # 1. Compute error estimate between current and historical sample
    error_estimate = abs(current_sample - history_sample)
    
    # 2. Filter error estimate using a box filter to stabilize detection
    # Box filter size not given in the sources.
    filtered_error = box_filter(error_estimate)
    
    # Initialize blend factor
    alpha = base_alpha
    
    # 3. Detect stale history based on filtered error
    # Staleness threshold not given in the sources.
    if is_stale_history(filtered_error):
        # Hard reject: discard history
        alpha = 1.0
    else:
        # Soft reject: limit alpha to a high minimum value
        # alpha_min value not given in the sources.
        alpha = max(alpha, alpha_min)
        
        # 4. Adaptive blending: adjust alpha based on color extent of neighborhood
        color_extent = max(neighborhood_samples) - min(neighborhood_samples)
        # Flat threshold not given in the sources.
        if color_extent < flat_threshold:
            # Flat color: reduce previous frame contribution to reduce ghosting
            # Contribution factor not given in the sources.
            alpha = min(alpha, flat_contribution_factor)
        else:
            # Sharp edge or noisy region: reduce blend factor for temporal blurring
            # Edge blur factor not given in the sources.
            alpha = min(alpha, edge_blur_factor)
            
    return alpha
```

**Formulas:**
Not given in the sources.

**Parameters:**
- $\alpha_{min}$: Minimum blend factor for soft reject. Typical value: Not given in the sources.
- Threshold: Error threshold for hard reject. Typical value: Not given in the sources.
- Box Filter Size: Size of the box filter applied to the error estimate. Typical value: Not given in the sources.

**Edge Cases and Pitfalls:**
- **Jittering:** Sampling points may jump between high and low radiance/density regions quickly, even without camera or scene movement [S1, unofficial]. This makes it difficult to distinguish dynamic scene changes from jitter artifacts [S1, unofficial].
- **Aliasing:** Direct comparison of history to current frame samples results in spatial and temporal instability because current frame samples are inevitably aliased [S1, unofficial]. Filtering is required to mitigate this [S1, unofficial].
- **High Variance Regions:** Issues are exacerbated in regions with high variance, such as near light sources or volume boundaries [S1, unofficial].

## Operating characteristics
- Time Complexity: Not given in the sources.
- Memory Complexity: Not given in the sources.
- Strengths: Conceptually simple method to eliminate stale or invalid historical pixel data [S1, unofficial].
- Limitations: Prone to spatial and temporal instability if direct comparison is used without filtering [S1, unofficial].
- When to Use: When ghosting artifacts are prominent due to stale history [S1, unofficial].
- When Not to Use: Not given in the sources.

## Background
History Rejection is discussed in the context of temporal anti-aliasing for real-time froxel-based volumetric rendering [S1, unofficial]. It builds on the concept of adaptive blending [S1, unofficial]. The technique is attributed to various researchers in the field, including Malan, who proposed utilizing the range of colors in the neighborhood around a pixel to adaptively increase or decrease the blend factor [S1, unofficial].

## Sources
[S1] Temporal Anti-Aliasing for Real-Time Froxel-Based Volumetric Rendering - Advances in volumetric temporal anti-aliasing for real-time rendering of participating media, https://openalex.org/W7218067689, fetched 2026-11-01 (unofficial)
