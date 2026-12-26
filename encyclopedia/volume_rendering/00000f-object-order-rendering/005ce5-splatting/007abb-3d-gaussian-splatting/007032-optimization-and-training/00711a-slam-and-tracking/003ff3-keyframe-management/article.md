# Keyframe Management

Also called: Keyframing

## Overview
Keyframe management limits the computational cost of joint Gaussian and camera pose optimization in SLAM systems by maintaining a sliding window $W_k$ of selected frames rather than optimizing over the entire history [S1, unofficial]. It solves the problem of balancing new information acquisition against computational overhead in long-term reconstruction, ensuring map consistency while preventing catastrophic forgetting [S1, unofficial]. It differs from fixed-interval insertion by using explicit geometric criteria (covisibility and displacement) or graph connectivity to identify informative frames [S1, unofficial][S2].

## How it works
**Inputs:** Current tracked frame $i$, last keyframe $j$, current optimization window $W_k$, camera pose estimates, and the set of 3D Gaussians $\mathcal{G}$ [S1, unofficial].
**Outputs:** Updated window $W_k$ (addition/removal of keyframes) [S1, unofficial].

**Data Structures:**
- $W_k$: A list or queue of keyframe indices/IDs.
- $\mathcal{G}$: The set of 3D Gaussians, each with a visibility flag per view.

**Gaussian Visibility:**
A Gaussian $g$ is considered visible from a view if it is used in the rasterization process and the ray's accumulated opacity $\alpha$ has not yet reached 0.5 [S1, unofficial]. This leverages the depth-sorting property of 3D Gaussian Splatting to handle occlusions without additional heuristics [S1, unofficial].

**Steps:**
1. **Covisibility Measurement:** Calculate the Intersection over Union (IoU) of observed Gaussians between the current frame $i$ and the last keyframe $j$ [S1, unofficial]. Let $V_i$ and $V_j$ be the sets of visible Gaussians in frames $i$ and $j$ respectively:
   $$ \text{Covisibility} = \frac{|V_i \cap V_j|}{|V_i \cup V_j|} $$
2. **Keyframe Registration:** Register frame $i$ as a new keyframe if the covisibility drops below a threshold $\tau_{cov}$, OR if the relative translation $t_{ij}$ is large with respect to the median depth of the scene [S1, unofficial].
3. **Keyframe Removal:** Remove a keyframe $k \in W_k$ if its overlap coefficient with the latest keyframe drops below a threshold $\tau_{rem}$ [S1, unofficial]. The overlap coefficient is computed identically to the covisibility metric between the candidate keyframe and the most recent keyframe [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_keyframe_window(current_frame_i, last_keyframe_j, window_Wk, gaussians_G, threshold_cov, threshold_rem):
    # [G] get_visible_gaussians: Returns set of Gaussian indices contributing to the frame's render before accumulated alpha reaches 0.5
    def get_visible_gaussians(frame_idx, G):
        # Standard differentiable rasterization step: project, depth-sort, accumulate alpha, return indices where alpha < 0.5
        return set()

    # [G] get_relative_translation: Computes Euclidean distance between camera centers
    def get_relative_translation(frame_i, frame_j):
        # Standard pose difference: ||T_i @ T_j^{-1} @ [0,0,0,1]^T - [0,0,0,1]^T||
        return 0.0

    # [G] get_median_depth: Computes median depth of visible Gaussians in camera space
    def get_median_depth(frame_idx, G):
        # Standard depth statistic: median of z-coordinates of visible Gaussians
        return 1.0

    visible_i = get_visible_gaussians(current_frame_i, gaussians_G)
    visible_j = get_visible_gaussians(last_keyframe_j, gaussians_G)

    intersection = len(visible_i.intersection(visible_j))
    union = len(visible_i.union(visible_j))
    covisibility = intersection / union if union > 0 else 0.0

    t_ij = get_relative_translation(current_frame_i, last_keyframe_j)
    median_depth = get_median_depth(last_keyframe_j, gaussians_G)

    is_new_keyframe = False
    if covisibility < threshold_cov:
        is_new_keyframe = True
    elif t_ij > threshold_rem * median_depth:
        is_new_keyframe = True

    if is_new_keyframe:
        window_Wk.append(current_frame_i)
        last_keyframe_j = current_frame_i

    latest_keyframe = window_Wk[-1]
    visible_latest = get_visible_gaussians(latest_keyframe, gaussians_G)

    new_window = []
    for k in window_Wk:
        if k == latest_keyframe:
            new_window.append(k)
            continue
        visible_k = get_visible_gaussians(k, gaussians_G)
        inter_k = len(visible_k.intersection(visible_latest))
        union_k = len(visible_k.union(visible_latest))
        overlap = inter_k / union_k if union_k > 0 else 0.0
        if overlap >= threshold_rem:
            new_window.append(k)

    window_Wk = new_window
    return window_Wk, last_keyframe_j
```

## Subtopics

### [Keyframe Selection](16758-keyframe-selection.md)
Keyframe selection determines which tracked frames are added to the optimization window to maintain map consistency and prevent catastrophic forgetting. It solves the problem of balancing new information acquisition against computational overhead in long-term reconstruction. This method differs from fixed-interval insertion by using explicit geometric criteria (voxel allocation) or learned visual descriptors to identify informative frames.

#### Greedy Graph Traversal for Subset Selection
An algorithm to find $N$ well-connected keyframes from the entire registered sequence by greedily expanding an active set based on cumulative inlier connectivity [S2]. It differs from local window management by selecting a globally consistent subset from the full history [S2]. Initialize active set $S_t$ with the incoming frame $I_q$ [S2]. Repeat until the desired number of keyframes $N$ is reached: visit all candidate nodes connected to members of $S_t$, compute total connectivity $c(I_i, S_t) = \sum_{I_j \in S_t} \#\text{inliers}(i, j)$, and add the node with maximum cumulative inliers: $S_{t+1} = S_t \cup \arg\max_{I_i \in M \setminus S_t} c(I_i, S_t)$ [S2]. Average connections per node are approximately 10 [S2].

## Operating characteristics
**Time Complexity:** Linear with respect to the number of Gaussians for visibility checks, and linear with respect to the window size $|W_k|$ for covisibility calculations [S1, unofficial]. The greedy graph traversal is efficient due to low average node degree (~10 connections) [S2].
**Memory Complexity:** Proportional to the size of the keyframe window $W_k$ and the number of Gaussians visible in those frames [S1, unofficial].
**Strengths:** Significantly reduces optimization overhead compared to joint optimization of all frames [S1, unofficial]. Handles occlusions naturally via Gaussian visibility ordering [S1, unofficial].
**Limitations:** Performance depends heavily on threshold selection ($\tau_{cov}, \tau_{rem}$) [S1, unofficial]. May discard useful information if thresholds are too aggressive [S1, unofficial].

## Background
Originated in the context of Direct Sparse Odometry (DSO) heuristics for managing keyframe windows in visual SLAM [S1, unofficial]. Adapted for 3D Gaussian Splatting SLAM to handle the unique visibility properties of differentiable volume rendering [S1, unofficial].

## Sources
[S1] Gaussian Splatting SLAM, https://arxiv.org/abs/2312.06741, fetched 2026-10-27 (unofficial)
[S2] Immediate 3D Gaussian Splat Reconstruction of Unordered Input with Global Consistency, https://doi.org/10.1145/3799902.3811167, fetched 2026-10-26
