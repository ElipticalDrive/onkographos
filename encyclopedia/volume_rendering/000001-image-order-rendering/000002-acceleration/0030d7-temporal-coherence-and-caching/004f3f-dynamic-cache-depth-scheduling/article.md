# Dynamic Cache Depth Scheduling

Also called: Anchor-based Cache Depth Adjustment, Cache Depth Heuristic

## Overview
Dynamic Cache Depth Scheduling is a heuristic strategy that adjusts the depth of reuse and cached parameters in subsequent frame renderings based on the intensity of decoding calculations in the current frame [S1, unofficial]. It maintains image rendering quality without significant decrease or fluctuation due to cached results and suppresses rapid appearance changes caused by sudden cache flushing [S1, unofficial]. Unlike static caching, which may cause rendering errors if appearance parameters are maintained too long, this method dynamically balances performance and quality by varying how many previous frames' results are reused [S1, unofficial]. It builds on [Temporal Coherence and Caching](6372-temporal-coherence-and-caching.md) and differs from sibling methods like [Reprojection with Temporal Accumulation](8337-reprojection-with-temporal-accumulation.md) by explicitly scheduling cache depth rather than fixed accumulation weights.

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera input (pose), current frame anchor set $X_{k'}$, total anchor set $X$, maximum cache reuse depth limit [S1, unofficial].
*   **Outputs:** Rendered image, updated computation cache, new cache depth configuration [G].

**Data Structures:**
*   **Computation Cache:** Stores decoded 3D Gaussians from previous frames; its depth is dynamically adjusted [S1, unofficial].
*   **Anchor Set:** A collection of spatial anchors used to derive 3D Gaussians [S1, unofficial].
*   **Render Buffer:** Intermediate buffer storing composed Gaussians before rasterization [G].

**Parameters:**
*   **Max Cache Reuse Depth:** Set to 10 to balance performance and quality [S1, unofficial].

**Algorithm Steps:**
1.  Initialize the rendering pipeline, set the initial cache depth, and define the guiding function $H$ [S1, unofficial].
2.  While receiving camera input:
    a. Perform anchors indexing and filtering [S1, unofficial].
    b. Check if the cache has reached the maximum reuse depth; if yes, invalidate those computation cache lines [S1, unofficial].
    c. Calculate the Anchor duplicate rate [S1, unofficial].
    d. Based on the duplicate rate:
        i. If Anchor duplicate rate == 0% or it is the first frame: Decode all anchors into 3D Gaussians [S1, unofficial].
        ii. If Anchor duplicate rate == 100%: Reuse all 3D Gaussians from the cache [S1, unofficial].
        iii. Otherwise: Decode new anchors and update the computation cache with the new Gaussians [S1, unofficial].
    e. Compose the new Gaussians with the cached Gaussians [S1, unofficial].
    f. Configure the cache depth based on the guiding function and the duplicate rate [S1, unofficial].
    g. Update the render buffer [S1, unofficial].
    h. Rasterize the render buffer into an image [S1, unofficial].

**Formula:**
The expected reuse depth is determined by the guiding function $H$ applied to the ratio of current anchors to total anchors:
$$ depth = H\left(\frac{|X_{k'}|}{|X|}\right) $$
where:
*   $H$ is the guiding function of the heuristic strategy [S1, unofficial].
*   $|X_{k'}|$ is the number of anchors in the current frame [S1, unofficial].
*   $|X|$ is the total number of anchors [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dynamic_cache_depth_scheduling(camera_input, total_anchors_X, max_reuse_depth=10, guiding_function_H=lambda r: r * max_reuse_depth):
    # Initialize rendering pipeline, set cache depth and guiding function H [S1, unofficial]
    cache = {}  # Stores decoded 3D Gaussians from previous frames [G]
    current_cache_depth = 0
    first_frame = True

    while camera_input is not None:
        # 1. Anchors indexing and filtering [S1, unofficial]
        current_anchors_X_k_prime = [a for a in camera_input.anchors if a.is_valid]

        # 2. Check if cache has reached maximum reuse depth [S1, unofficial]
        if current_cache_depth >= max_reuse_depth:
            cache.clear()  # Invalidate computation cache lines [G]
            current_cache_depth = 0

        # 3. Calculate Anchor duplicate rate [S1, unofficial]
        # Exact calculation method is not specified in the sources; implemented as overlap ratio [G]
        cached_ids = set(cache.keys())
        current_ids = set(current_anchors_X_k_prime)
        duplicate_rate = len(cached_ids & current_ids) / len(current_ids) if current_ids else 0.0

        # 4. Decode or Reuse based on duplicate rate [S1, unofficial]
        if duplicate_rate == 0.0 or first_frame:
            # Decode total anchors into 3D Gaussians
            new_gaussians = {aid: derive_gaussian(aid) for aid in current_ids}
            cache.update(new_gaussians)
            active_gaussians = new_gaussians
        elif duplicate_rate == 1.0:
            # Reuse total 3D Gaussians in cache
            active_gaussians = {aid: cache[aid] for aid in current_ids}
        else:
            # Decode new anchors and update computation cache
            new_ids = current_ids - cached_ids
            new_gaussians = {aid: derive_gaussian(aid) for aid in new_ids}
            cache.update(new_gaussians)
            active_gaussians = {aid: cache[aid] for aid in current_ids}

        # 5. Compose new Gaussians and cached Gaussians [S1, unofficial]
        composed_gaussians = compose_gaussians(active_gaussians)

        # 6. Configure cache depth based on guiding function and duplicate rate [S1, unofficial]
        # Formula: depth = H(|X_k'| / |X|)
        anchor_ratio = len(current_anchors_X_k_prime) / len(total_anchors_X) if total_anchors_X else 0.0
        current_cache_depth = guiding_function_H(anchor_ratio)

        # 7. Update render buffer and rasterize [S1, unofficial]
        render_buffer = update_render_buffer(composed_gaussians)
        image = rasterize_render_buffer(render_buffer)

        first_frame = False

    return image

def derive_gaussian(anchor_id):
    # Standard derivation step not detailed in the sources [G]
    return {"id": anchor_id, "params": []}

def compose_gaussians(gaussians):
    # Standard composition step not detailed in the sources [G]
    return list(gaussians.values())

def update_render_buffer(gaussians):
    # Standard buffer update step not detailed in the sources [G]
    return {"data": gaussians}

def rasterize_render_buffer(buffer):
    # Standard rasterization step not detailed in the sources [G]
    return {"image": buffer["data"]}
```

**Edge Cases and Pitfalls:**
*   **Rendering Errors:** Maintaining the same Gaussian appearance parameters in the cache for too long can cause significant rendering errors, particularly on trajectories around a centered target [S1, unofficial]. This is mitigated by flushing the cache in time via the max reuse depth limit [S1, unofficial].
*   **Rapid Appearance Changes:** Static cache reuse depth can cause rapid changes in scene appearance when the cache is flushed; dynamic scheduling suppresses this by gradually adjusting the depth [S1, unofficial].
*   **Division by Zero:** The anchor ratio and duplicate rate calculations guard against empty anchor sets by defaulting to 0.0 [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Reusing cached Gaussians skips decoding when duplicate rates are high, reducing computational load [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. Proportional to the cache depth and the number of Gaussians stored [G].
*   **Performance:** Tested on Scaffold-GS and OctreeGS models for large-scale city modeling; balances performance and quality effectively [S1, unofficial].
*   **Strengths:** Adapts to varying scene complexity and camera motion; prevents quality degradation from stale cache; suppresses visual artifacts from cache flushing [S1, unofficial].
*   **Limitations:** Requires careful tuning of the guiding function $H$ and max reuse depth; overhead of calculating duplicate rates and managing cache [G].

## Background
Dynamic Cache Depth Scheduling was introduced in the context of large-scale Gaussian Splatting models, specifically for binocular stereo rendering and VR applications [S1, unofficial]. It addresses the redundancy in stereo rendering and the need for efficient inter-frame reuse in dynamic scenes [S1, unofficial]. The method is model-agnostic and can be applied to various rendering pipelines [S1, unofficial].

## Sources
[S1] A GS-Cache Inference Framework for Large-Scale Gaussian Splatting Models, https://arxiv.org/abs/2502.14938, fetched 2026-10-26 (unofficial)
