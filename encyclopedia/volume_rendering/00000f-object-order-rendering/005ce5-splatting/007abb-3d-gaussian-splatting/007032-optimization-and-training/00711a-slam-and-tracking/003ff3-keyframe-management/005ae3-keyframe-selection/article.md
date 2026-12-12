# Keyframe Selection

Also called: Keyframe Selection Strategy

## Overview
Keyframe selection determines which tracked frames are added to the optimization window to maintain map consistency and prevent catastrophic forgetting [S1]. It solves the problem of balancing new information acquisition against computational overhead in long-term reconstruction [S1]. This method differs from fixed-interval insertion by using explicit geometric criteria (voxel allocation) or learned visual descriptors to identify informative frames [S1, S3].

## How it works
The method comprises two distinct strategies found in the literature: a voxel-based intersection test for dense tracking [S1] and a two-level cascade for unordered input matching [S3].

### Inputs and Outputs
- **Inputs**: Tracked frame (RGB-D or RGB), existing map (voxels or keyframe set), parameters ($N_c, N_o, N, K, \tau_m$) [S1, S3].
- **Outputs**: Boolean decision to insert a keyframe; selected keyframe candidates for matching [S1, S3].

### Data Structures
- **Voxel Map**: A 3D grid storing occupancy or neural implicit values [S1].
- **Keyframe Set ($M$)**: A collection of registered keyframes, each associated with a global descriptor $d$ and pose [S3].
- **Descriptors**: 4096-dimensional vectors normalized for cosine similarity [S3].

### Steps

#### Strategy 1: Voxel-based Allocation (Dense Tracking)
1. **Track Frame**: Perform tracking on the incoming frame against the existing map [S1].
2. **Intersection Test**: For a successfully tracked frame, test against the existing map to count $N_c$, the number of voxels that would be allocated if this frame were chosen as a new keyframe [S1].
3. **Calculate Ratio**: Compute the ratio $p_{kf} = N_c / N_o$, where $N_o$ is the number of currently observed voxels in the map [S1].
4. **Threshold Check**: Insert the frame as a keyframe if $p_{kf}$ exceeds a predefined threshold [S1].
5. **Interval Constraint** [S1]: Enforce a maximum interval $N$ between adjacent keyframes. If no keyframe has been created for the past $N$ frames, force the creation of a new keyframe to prevent missing parts in loopy camera motions [S1].

#### Strategy 2: Two-level Out-of-order Matching (Unordered Input)
1. **Global Retrieval** [S3]: Retrieve top-$K$ candidates from the set of all registered keyframes $M$ using MixVPR global descriptors. Compute similarity $s(I_q, I_i) = d_q \cdot d_i$ via cosine similarity [S3].
2. **Brute-Force Verification** [S3]: Perform brute-force feature matching using XFeat on the $K$ candidates. Retain top-$K'$ keyframes with the highest inlier count $I_i^{BF}$ [S3].
3. **Accurate Matching**: Run LightGlue (mixed precision, CUDA graphs) on the reduced set $K'$ [S3].
4. **Validation**: Validate a pair if it yields $> \tau_m$ inliers after RANSAC with a fundamental matrix model: $V = \{I_i \in K' \mid I_i^{LG} > \tau_m\}$ [S3].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def track(frame, voxel_map):
    # Standard visual tracking routine [G]
    return True

def count_new_voxels(frame, voxel_map):
    # Voxel intersection test logic [G]
    return 0

def extract_descriptor(image):
    # MixVPR forward pass [G]
    return [0.0] * 4096

def cosine_similarity(a, b):
    # Computes dot product of two normalized vectors
    return sum(x * y for x, y in zip(a, b))

def brute_force_match_xfeat(img1, img2):
    # XFeat local feature matching [G]
    return []

def lightglue_match(img1, img2):
    # LightGlue matching and RANSAC [G]
    return []

def select_keyframe_voxel(frame, voxel_map, N_o, threshold, N_max_interval, frame_count_since_kf):
    if not track(frame, voxel_map):
        return False
    N_c = count_new_voxels(frame, voxel_map)
    p_kf = N_c / N_o
    if p_kf > threshold:
        return True
    if frame_count_since_kf >= N_max_interval:
        return True
    return False

def match_keyframe_cascade(query_frame, registered_keyframes, K=20, K_prime=5, tau_m=500):
    d_q = extract_descriptor(query_frame)
    similarities = []
    for kf in registered_keyframes:
        d_i = kf.descriptor
        s = cosine_similarity(d_q, d_i)
        similarities.append((kf, s))
    candidates = sorted(similarities, key=lambda x: x[1], reverse=True)[:K]
    candidates_with_inliers = []
    for kf, _ in candidates:
        inliers = brute_force_match_xfeat(query_frame, kf.image)
        candidates_with_inliers.append((kf, len(inliers)))
    candidates_reduced = sorted(candidates_with_inliers, key=lambda x: x[1], reverse=True)[:K_prime]
    valid_pairs = []
    for kf, _ in candidates_reduced:
        inliers_lg = lightglue_match(query_frame, kf.image)
        if len(inliers_lg) > tau_m:
            valid_pairs.append(kf)
    return valid_pairs
```

### Parameters
- $N_c$: Number of voxels that would be allocated if the current frame is chosen as a new keyframe [S1].
- $N_o$: Number of currently observed voxels in the map [S1].
- $N$: Maximum number of frames allowed between keyframe insertions [S1].
- $K$: Number of MixVPR candidates. Value: 20 [S3].
- $\tau_m$: Inlier threshold for LightGlue validation. Value: 500 [S3].
- $K'$: Number of candidates retained after XFeat verification. Value: 5 [S3].

### Edge Cases and Pitfalls
- **Loopy Motions**: Without the interval constraint ($N$), the system may fail to allocate new keyframes in long-term loops, resulting in missing parts of the model [S1].
- **Catastrophic Forgetting**: Online incremental learning is prone to network forgetting, which is addressed by jointly optimizing the scene network and feature embeddings [S1].
- **Precision**: LightGlue uses mixed precision and CUDA graphs for efficiency [S3].

## Subtopics

### Keyframe Management and Optimization
Uses a global bundle adjustment strategy for enhanced pose estimation and consistent global reconstruction [S2]. Selectively caches only key sampled rays from keyframes for optimization to improve storage and retrieval efficiency [S2]. Training is continuously conducted in real-time to optimize photometric, geometric, SDF, and free space suppressing losses [S2].

### Two-level Out-of-order Matching
A speed/quality cascade for finding reliable keyframe pairs from unordered input, using learned visual place recognition followed by geometric verification [S3]. Retrieves top-K=20 candidates using MixVPR global descriptors (4096-dim) via cosine similarity [S3]. Performs accurate matching using LightGlue (mixed precision, CUDA graphs) on the reduced set [S3]. Validates a pair if it yields > $\tau_m$=500 inliers after RANSAC with a fundamental matrix model [S3]. MixVPR speed is ≈1ms/1000 pairs, XFeat ≈0.5ms/pair, and LightGlue+RANSAC ≈4ms/pair [S3].

## Operating characteristics
- **Time Complexity** [S3]: The two-level matching cascade is optimized for speed. MixVPR matches at ≈1ms/1000 pairs, XFeat at ≈0.5ms/pair, and LightGlue+RANSAC at ≈4ms/pair [S3].
- **Memory**: Selective caching of key sampled rays reduces storage overhead compared to caching all rays [S2].
- **Strengths**: Prevents catastrophic forgetting [S1]; robustly tracks frames even when added out of order or after long time gaps without dedicated relocalization [S3]; recovers thin structures [S1].
- **Limitations**: Requires explicit voxel structure for the intersection test method [S1]; relies on learned descriptors for the cascade method [S3].

## Background
Originated in the context of dense tracking and mapping with voxel-based neural implicit representations [S1]. The voxel-based strategy was introduced to ensure long-term map consistency by explicitly testing allocatable voxels rather than using heuristics or fixed intervals [S1]. The two-level matching approach was developed to handle unordered input efficiently, leveraging MixVPR and LightGlue [S3]. Global bundle adjustment strategies for keyframe management were benchmarked in real-time RGB-D SLAM contexts [S2].

## Sources
[S1] Vox-Fusion: Dense Tracking and Mapping with Voxel-based Neural Implicit Representation, https://doi.org/10.1109/ismar55827.2022.00066, fetched 2026-10-26
[S2] Benchmarking Implicit Neural Representation and Geometric Rendering in Real-Time RGB-D SLAM, https://doi.org/10.1109/cvpr52733.2024.02017, fetched 2026-10-26
[S3] Immediate 3D Gaussian Splat Reconstruction of Unordered Input with Global Consistency, https://doi.org/10.1145/3799902.3811167, fetched 2026-10-26
