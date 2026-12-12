# Adaptive Pruning

Also called: Triangle Pruning based on Volume Rendering Weight

## Overview
Adaptive Pruning is a sparsification routine that reduces floaters and overfitting by removing primitives that explain small amounts of data within a single training view [S1]. It distinguishes itself from standard opacity-based pruning by evaluating the maximum volume rendering blending weight ($T \cdot o$) across multiple views and enforcing a multi-view visibility constraint [S1].

## How it works
**Inputs:**
*   A set of primitives (triangles) with attributes: position, opacity ($o$), and geometric parameters [S1].
*   A set of training views (camera poses and intrinsics) [S1].
*   A pruning threshold $\tau_{prune}$ [S1].
*   A step counter and `prune_threshold` for periodic execution [S2, unofficial].

**Outputs:**
*   A filtered set of primitives with updated buffers [S2, unofficial].
*   Re-initialized optimizers and learning rate schedulers [S2, unofficial].

**Data Structures:**
*   **Primitive Buffers:** Arrays storing vertex positions, colors, opacities, and other attributes for all active primitives [S2, unofficial].
*   **Visibility Counters:** Per-primitive integers tracking the number of distinct training views rendered and total pixels covered [S1].
*   **Blending Weight Cache:** Per-primitive float storing the maximum $T \cdot o$ value observed across all views [S1].

**Steps:**

1.  **Check Execution Condition:** Pruning executes periodically [S2, unofficial]. If `step > 0`, `step % 200 == 0`, and `prune_threshold > 0`, proceed [S2, unofficial].
2.  **Calculate Blending Weights:** During rasterization for each training view, compute the volume rendering blending weight $w = T \cdot o$ for each primitive, where $T$ is the accumulated transmittance up to the primitive's depth and $o$ is its opacity [S1]. Update the per-primitive maximum weight cache if $w$ exceeds the current stored value [S1].
3.  **Track Visibility:** For each primitive, increment the view counter if rendered in a new training view, and accumulate the number of pixels it covers across all views [S1].
4.  **Determine Pruning Candidates:** Mark a primitive for removal if any condition is met: (a) its maximum cached blending weight is less than $\tau_{prune}$ [S1], (b) it was rendered in fewer than two views or covers one pixel or fewer in total [S1], or (c) its sigmoid-transformed opacity is below `prune_threshold` [S2, unofficial].
5.  **Filter Buffers:** Create a boolean mask `alive` where `alive[i]` is `True` if primitive `i` is not marked for removal [S2, unofficial]. Filter all primitive buffers and derived attributes (e.g., normals) using this mask [S2, unofficial].
6.  **Re-initialize Optimizers:** Reset the optimizers and learning rate scheduler for the remaining primitives to ensure stable training dynamics [S2, unofficial].

**Parameters:**
*   $\tau_{prune}$: User-defined threshold for the maximum volume rendering blending weight. Typical values are not specified in the sources [S1].
*   Step Interval: 200 steps [S2, unofficial].
*   Visibility Threshold: At least 2 views and more than 1 pixel of coverage [S1].
*   Opacity Threshold: `prune_threshold` [S2, unofficial].

**Edge Cases and Pitfalls:**
*   Triangles that explain small amounts of data within a single view are likely overfitted and should be removed [S1].
*   The choice of $\tau_{prune}$ determines the sensitivity to low-contributing geometry [S1].
*   Not given in the sources.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def adaptive_pruning(primitives, views, tau_prune, step, prune_threshold):
    # Step 1: Check execution condition
    if step <= 0 or step % 200 != 0 or prune_threshold <= 0:
        return primitives, None, None

    max_weights = [0.0] * len(primitives)
    view_counts = [0] * len(primitives)
    pixel_counts = [0] * len(primitives)

    # Step 2 & 3: Calculate blending weights and track visibility
    for i, prim in enumerate(primitives):
        for view in views:
            # Compute transmittance T and opacity o via standard volume rendering rasterization [G]
            # w = T * o
            # Update max_weights[i], view_counts[i], pixel_counts[i] based on w
            pass

    # Step 4: Determine pruning candidates
    alive_mask = []
    for i, prim in enumerate(primitives):
        opacity_val = 1.0 / (1.0 + math.exp(-prim.opacity))
        survives = (max_weights[i] >= tau_prune) and \
                   (view_counts[i] >= 2) and \
                   (pixel_counts[i] > 1) and \
                   (opacity_val > prune_threshold)
        alive_mask.append(survives)

    # Step 5: Filter buffers
    if sum(alive_mask) < len(primitives):
        filtered_prims = [p for p, a in zip(primitives, alive_mask) if a]
        # Filter all primitive buffers (positions, colors, opacities, normals) using alive_mask [S2, unofficial]
    else:
        filtered_prims = primitives

    # Step 6: Re-initialize optimizers
    # Reset optimizer states and learning rate scheduler for filtered_prims [G]
    return filtered_prims, None, None
```

## Operating characteristics
*   **Strengths:** Effectively removes floaters and overfitted geometry by leveraging multi-view consistency [S1]. Reduces memory footprint and improves rendering speed by reducing the number of primitives [S1].
*   **Limitations:** Requires access to all training views during the pruning step [S1].
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **When to Use:** When using triangle-based splatting methods and experiencing issues with floaters or overfitting [S1].

## Background
Adaptive Pruning was introduced in the context of Triangle Splatting for Real-Time Radiance Field Rendering [S1]. It adapts the concept of removing low-contributing primitives to the triangle-based representation, drawing inspiration from probabilistic densification frameworks [S1]. An unofficial implementation context also applies similar periodic execution and opacity-based filtering to splat buffers [S2, unofficial].

## Sources
[S1] Triangle Splatting for Real-Time Radiance Field Rendering, https://doi.org/10.1109/3DV69130.2026.00123, fetched 2026-10-27
[S2] SpaceCollectors/dust3r-3dgs, https://github.com/SpaceCollectors/dust3r-3dgs, fetched 2026-10-27 (unofficial)
