# GS-Cache Inference Framework

Also called: GS-Cache

## Overview
GS-Cache is a holistic rendering framework designed to support real-time rendering of large-scale 3D Gaussian Splatting (3DGS) models at the city level [S1, unofficial]. It achieves an average frame rate exceeding 72 FPS at binocular 2K resolution by employing a cache-centric de-redundancy pipeline and elastic parallel scheduling [S1, unofficial]. It sets itself apart from native 3DGS and unstructured methods by specifically targeting structured Gaussian derivation methods (e.g., Scaffold-GS, Octree-GS) that use anchors, caching decoded parameters across frames to eliminate inter-frame redundancy in the derivation stage while leaving the rasterization stage uncached to preserve occlusion quality [S1, unofficial].

## How it works
The framework operates on the set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ defined in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md) [G]. The pipeline is divided into the Anchor Decoding Stage and the Gaussian Rasterization Stage [S1, unofficial].

### Inputs and Outputs
*   **Inputs**: Camera pose parameters for the current frame; the structured Gaussian model (anchors and MLP weights); the current cache state containing previously decoded Gaussian parameters [S1, unofficial].
*   **Outputs**: A rendered 2D image (or stereo pair) and an updated cache state [S1, unofficial].

### Data Structures
1.  **Anchor Set ($X$)**: The total set of anchors required for decoding in the current frame [S1, unofficial].
2.  **Cache**: A storage structure mapping anchor indices to their derived 3D Gaussian parameters (position, covariance, opacity, spherical harmonics coefficients) [S1, unofficial].
3.  **Cache Index Map**: A mapping function translating anchor indices to cache indices [S1, unofficial].

### Algorithm Steps
1.  **Anchor Index Computation**: Using the current camera input, compute the set of anchor indices $X$ relevant for the current frame's rendering [S1, unofficial].
2.  **Anchor Filtering**: Filter the anchor set $X$ to identify anchors that are not present in the cache or require updating [S1, unofficial]. Let $X_{\text{new}}$ be the subset of anchors not in the cache, and $X_{\text{cached}}$ be the subset found in the cache [S1, unofficial].
3.  **Dynamic Cache Depth Scheduling**: Calculate the expected reuse depth $D$ using a heuristic function $H$ based on the update rate [S1, unofficial]:
    $$ D = H\left(\frac{|X'_k|}{|X|}\right) $$
    Where:
    *   $|X|$ is the total number of anchors in the current frame's anchor set [S1, unofficial].
    *   $|X'_k|$ is the number of newly decoded anchors from the previous $k$ frames [S1, unofficial].
    *   $H$ is the guiding function of the heuristic strategy [S1, unofficial].
    *   $k$ is the number of previous frames considered for the update rate calculation [S1, unofficial].
4.  **Parallel Decoding and Cache Update**: Decode the Gaussian parameters for anchors in $X_{\text{new}}$ using the structured model (e.g., MLP) [S1, unofficial]. Retrieve Gaussian parameters for anchors in $X_{\text{cached}}$ from the cache [S1, unofficial]. Update the cache with the newly decoded parameters for $X_{\text{new}}$ [S1, unofficial]. The cache eviction or depth management is guided by the calculated depth $D$ to prevent stale data from causing rendering errors [S1, unofficial].
5.  **Gaussian Rasterization**: Perform standard Gaussian rasterization using the combined set of parameters (cached and newly decoded) to generate the final image [G]. This stage is not accelerated by caching because slight perspective changes significantly affect occlusion, and caching here would degrade visual quality [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gs_cache_render(camera_pose, model, cache, cache_index_map, k, H, recent_new_decodes):
    # Step 1: Compute anchor indices for current frame
    # [G] Standard frustum and depth culling to determine visible anchors
    X = [idx for idx in model.anchors if is_in_frustum(idx, camera_pose)]

    # Step 2: Filter anchors into cached and uncached sets
    X_new = []
    X_cached = []
    for anchor_idx in X:
        cache_idx = cache_index_map(anchor_idx)
        if cache_idx in cache:
            X_cached.append(anchor_idx)
        else:
            X_new.append(anchor_idx)

    # Step 3: Dynamic Cache Depth Scheduling
    update_rate = recent_new_decodes / len(X) if len(X) > 0 else 0.0
    reuse_depth = H(update_rate)

    # Step 4: Parallel Decoding and Cache Update
    new_params = {}
    for anchor_idx in X_new:
        # Decode anchor features into neural Gaussian parameters via MLP
        params = model.decode(anchor_idx)
        new_params[anchor_idx] = params

    # Update cache with new parameters, respecting reuse_depth for eviction
    for anchor_idx, params in new_params.items():
        cache_idx = cache_index_map(anchor_idx)
        cache[cache_idx] = params

    # Update counter for next frame
    recent_new_decodes = len(X_new)

    # Step 5: Gather all parameters for rasterization
    all_params = []
    for anchor_idx in X:
        if anchor_idx in X_cached:
            cache_idx = cache_index_map(anchor_idx)
            all_params.append(cache[cache_idx])
        else:
            all_params.append(new_params[anchor_idx])

    # Step 6: Rasterization (Uncached)
    # [G] Standard 3DGS rasterization: sort Gaussians by depth, splat to screen space, alpha blend
    image = None # [G] Output of standard rasterization

    return image, cache, recent_new_decodes
```

### Parameters and Edge Cases
*   **$k$**: The number of previous frames considered for the update rate calculation [S1, unofficial].
*   **$H$**: The guiding function of the heuristic cache reuse depth scheduling strategy [S1, unofficial].
*   **Cache Flushing**: The cache must be flushed in time to avoid significant rendering errors, such as when rendering trajectories around a centered target [S1, unofficial]. Static cache reuse depth can cause rapid appearance changes upon flushing; dynamic scheduling suppresses this [S1, unofficial].
*   **Visual Quality**: Caching is only applied to the derivation stage [S1, unofficial]. The rasterization stage is excluded because occlusion changes significantly with perspective, and caching would degrade quality [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity**: Not given in the sources. The method reduces computational load in the Gaussian Derivation Stage by reusing cached parameters, while the rasterization stage remains computationally intensive but is not accelerated by caching [S1, unofficial].
*   **Measured Performance**: Achieves an average frame rate exceeding 72 FPS at binocular 2K resolution for large-scale city-level scenes [S1, unofficial].
*   **Scaling**: Performance scales with cache depth and reuse rate, increasing the theoretical upper limit of frames per second (FPS) [S1, unofficial].
*   **Strengths**: Significantly enhances rendering efficiency for large-scale structured Gaussian models by eliminating inter-frame redundancy in the derivation stage [S1, unofficial]. Supports elastic parallel scheduling [S1, unofficial].
*   **Limitations**: The approach is specific to structured Gaussian derivation methods (e.g., Scaffold-GS, Octree-GS) that use anchors [S1, unofficial]. It is not applicable to native 3DGS or unstructured methods in the same way [S1, unofficial].
*   **When to Use**: Suitable for real-time VR applications and city-level 3DGS rendering where inter-frame viewpoint changes are continuous and spatially proximate [S1, unofficial].
*   **When Not to Use**: Unsuitable for native 3DGS or unstructured Gaussian representations that do not rely on anchor-based neural derivation [S1, unofficial].

## Background
GS-Cache was introduced in the paper "A GS-Cache Inference Framework for Large-Scale Gaussian Splatting Models" [S1, unofficial]. It addresses the challenges of real-time photo-realistic rendering of large-scale 3DGS models, particularly for VR applications requiring binocular stereo rendering [S1, unofficial]. The framework was developed to overcome the bottleneck of the Gaussian Derivation Stage, which dominates computation time in structured Gaussian derivation methods as scene scale increases [S1, unofficial].

## Sources
[S1] A GS-Cache Inference Framework for Large-Scale Gaussian Splatting Models, https://arxiv.org/abs/2502.14938, fetched 2026-10-26 (unofficial)
