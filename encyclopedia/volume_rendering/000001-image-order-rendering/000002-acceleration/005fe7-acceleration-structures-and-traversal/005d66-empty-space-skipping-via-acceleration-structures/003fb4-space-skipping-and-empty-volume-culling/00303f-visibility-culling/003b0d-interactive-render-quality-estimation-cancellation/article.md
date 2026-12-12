# Interactive Render Quality Estimation & Cancellation

Also called: Interactive quality fallback, Octree render cancellation

## Overview
This method prevents infinite rendering loops in interactive volume rendering by detecting when traversal exceeds acceptable time budgets and forcing a lower-quality fallback on the next frame [S1, unofficial]. It operates by checking a cancellation flag after octree traversal and, if set, estimating a safe, reduced render quality based on a predefined point threshold [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Input:** The current rendering state, specifically the `_renderingRequired` structure containing the `OCTREE_RENDERING_CANCELED` flag [S1, unofficial].
*   **Input:** The parameter `OCTREE_INTERACTIVE_RENDERING_POINT_THRESHOLD` [S1, unofficial].
*   **Output:** A decision to either proceed with standard rendering or return early with a reduced quality estimate [S1, unofficial].

### Data Structures
*   `_renderingRequired`: A state structure containing the `OCTREE_RENDERING_CANCELED` flag, which is set to `true` if the previous frame's traversal exceeded the interactive time budget [S1, unofficial].

### Parameters
*   `OCTREE_INTERACTIVE_RENDERING_POINT_THRESHOLD`: A scalar value used to estimate a safe render quality when interactive traversal is canceled [S1, unofficial]. The exact numerical value is not provided in the sources.

### Steps
1.  **Check Cancellation Flag:** After completing the octree traversal for the current frame, inspect the `OCTREE_RENDERING_CANCELED` flag within `_renderingRequired` [S1, unofficial].
2.  **Evaluate State:**
    *   If `OCTREE_RENDERING_CANCELED` is `false`: Proceed with standard rendering [S1, unofficial].
    *   If `OCTREE_RENDERING_CANCELED` is `true`:
        1.  Unlock the rendering API to release any exclusive locks held during traversal [S1, unofficial].
        2.  Estimate a lower interactive render quality using `OCTREE_INTERACTIVE_RENDERING_POINT_THRESHOLD` [S1, unofficial].
        3.  Return early from the current rendering loop to avoid stalling the application [S1, unofficial].
        4.  The next frame will render using this lower quality estimate [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_frame(rendering_required, threshold):
    # 1. Perform octree traversal
    # [G] Standard octree traversal logic
    traversal_result = perform_octree_traversal()

    # 2. Check if the previous traversal triggered a cancellation
    if rendering_required.OCTREE_RENDERING_CANCELED:
        # 3. Unlock API resources
        # [G] Release exclusive locks held during traversal
        release_api_locks()

        # 4. Estimate lower quality based on threshold
        # The exact formula for estimating quality from the threshold is not provided in the sources.
        estimated_quality = threshold

        # 5. Return early to prevent infinite loop/stall
        return estimated_quality

    # 6. Proceed with full rendering if not canceled
    # [G] Standard full rendering logic
    return perform_full_render(traversal_result)

# Helper definitions for standard operations not detailed in sources
def perform_octree_traversal():
    # [G] Standard octree traversal logic
    return None

def release_api_locks():
    # [G] Release exclusive locks held during traversal
    pass

def perform_full_render(result):
    # [G] Standard full rendering logic
    return result
```

### Edge Cases and Pitfalls
*   **Infinite Rendering Loops:** Overestimating the render quality when a cancellation is detected can cause the renderer to attempt a full-quality render again, leading to an infinite loop of high-latency frames [S1, unofficial]. The mechanism prevents this by forcing a lower quality on the subsequent frame [S1, unofficial].

## Subtopics

### Visibility Coefficient Computation
A preprocessing step that computes view-dependent visibility coefficients for each octree leaf to estimate the likelihood of a node blocking light, used by the PLP algorithm at runtime [S2, unofficial].
*   **Definition:** Precomputes a set of view-dependent values based on the screen coverage of primitives in a node relative to the node's bounding box [S2, unofficial].
*   **Steps:**
    1.  For each octree leaf, place an arbitrary number of sample viewpoints around the leaf [S2, unofficial].
    2.  Pick viewpoints such that the entire node is visible from the viewpoint towards the center, maximizing the projected screen area of the node's bounding box [S2, unofficial].
    3.  For each sample viewpoint:
        a. Rasterize the node's bounding box in green [S2, unofficial].
        b. Rasterize the node's contents in red over a black background, without depth tests [S2, unofficial].
        c. Read back the frame buffer [S2, unofficial].
        d. Count green pixels ($n_g$) and red pixels ($n_r$) [S2, unofficial].
        e. Compute coefficient as $n_r / (n_r + n_g)$ [S2, unofficial].
    4.  At runtime, pick the coefficient whose corresponding sampling direction is closest to the current viewing direction [S2, unofficial].
*   **Parameters:** `num_coefficients`: The number of visibility coefficients stored per node. Typical value is 20 [S2, unofficial].
*   **Comparison:** More accurate than simpler statistics like the number of primitives in the node, while remaining cheap to store and fast to precompute [S2, unofficial].

### Alpha-based Entity/Block Culling
A pre-filtering step that skips entities with low alpha values during ray traversal to optimize performance for opaque rendering [S3, unofficial].
*   **Definition:** Filters out entities based on an alpha threshold before detailed traversal [S3, unofficial].
*   **Parameters:** Alpha threshold: 0.99f. Entities with alpha below this value are skipped [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Prevents application hangs and infinite rendering loops in interactive scenarios [S1, unofficial].
*   **Limitations:** Relies on a heuristic threshold [S1, unofficial].
*   **When to use:** Interactive volume rendering where frame rate responsiveness is critical and the underlying renderer supports octree traversal with cancellation flags [S1, unofficial].

## Background
This method originates from the iVoxel project, which focuses on interactive visualization of large datasets using octrees [S1, unofficial]. The visibility coefficient preprocessing step originates from research on out-of-core visualization of large datasets [S2, unofficial]. The alpha-based culling step originates from the VolumetricDisplay project [S3, unofficial].

## Sources
[S1] larsxschneider/iVoxel, https://github.com/larsxschneider/iVoxel, fetched 2026-10-27 (unofficial)
[S2] New Techniques for Out-Of-Core Visualization of Large Datasets, https://ctsilva.github.io/thesis/wagner-correa-thesis.pdf, fetched 2026-10-30 (unofficial)
[S3] swr06/VolumetricDisplay, https://github.com/swr06/VolumetricDisplay, fetched 2026-10-26 (unofficial)
