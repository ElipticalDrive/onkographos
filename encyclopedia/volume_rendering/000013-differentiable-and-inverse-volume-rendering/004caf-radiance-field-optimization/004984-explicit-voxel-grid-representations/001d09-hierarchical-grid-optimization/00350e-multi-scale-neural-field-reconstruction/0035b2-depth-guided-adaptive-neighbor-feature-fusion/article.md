# Depth-Guided Adaptive Neighbor Feature Fusion

Also called: Adaptive neighbor fusion, Neighbor feature fusion

## Overview
A module that enhances point volume features by fusing features from nearby points on the same surface, selected adaptively using the predicted depth map [S1, unofficial]. It addresses the inaccuracy of geometric information in point volume features caused by occlusion or lighting variations [S1, unofficial]. It sets itself apart from standard feature aggregation by using the predicted depth map to guide the selection of neighbors on the *same* surface, rather than relying solely on spatial proximity or fixed sampling planes [S1, unofficial].

## How it works
**Inputs:**
1. Point volume features $F$ for a set of 3D points.
2. Predicted depth map $D$ for the target view [S1, unofficial].
3. Source view image features $F_{src}$ [S1, unofficial].
4. Camera intrinsics and extrinsics for the source views [G].

**Outputs:**
1. Enhanced point volume features $F'$ [S1, unofficial].
2. Auxiliary features projected onto the source view $F_{aux}$ [S1, unofficial].

**Data Structures:**
- **Point Volume:** Features are stored in multi-scale encoding volumes constructed by warping 2D image features from source views onto sweeping planes in the target view [S1, unofficial].
- **Predicted Depth Map:** A 2D tensor $D(u, v)$ aligned with the target view resolution [S1, unofficial].

**Steps:**
1. **Adaptive Neighbor Selection:** Utilize the predicted depth map $D$ to identify adjacent points that lie on the same surface [S1, unofficial]. This filters neighbors based on depth consistency rather than just Euclidean distance in 3D space [S1, unofficial].
2. **Feature Fusion:** Fuse the features of the selected neighbor points using a shared multi-head cross-attention module [S1, unofficial].
3. **Projection:** Project the features of these adaptive neighbor points onto the source view [S1, unofficial].
4. **Auxiliary Input:** Input the projected features into the NeRF model as auxiliary information [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def depth_guided_adaptive_neighbor_fusion(point_volume_features, predicted_depth_map, source_view_features, intrinsics, extrinsics):
    """
    Enhances point volume features by fusing features from nearby points on the same surface.
    """
    # Step 1: Adaptive Neighbor Selection
    # Select adjacent points from the same surface using predicted depth map.
    # [G] Implementation checks depth consistency within a local spatial window.
    neighbor_indices = []
    for i in range(len(point_volume_features)):
        p_i = point_volume_features[i]
        d_i = predicted_depth_map[p_i.u, p_i.v]
        for j in range(len(point_volume_features)):
            if i == j: continue
            p_j = point_volume_features[j]
            if spatial_distance(p_i, p_j) < RADIUS:
                d_j = predicted_depth_map[p_j.u, p_j.v]
                if abs(d_j - d_i) < DEPTH_THRESHOLD:
                    neighbor_indices.append(j)
    
    # Step 2: Feature Fusion
    # Fuse features of selected neighbors using shared multi-head cross-attention.
    # [G] Standard multi-head cross-attention with linear projections and softmax.
    queries = point_volume_features
    keys = [point_volume_features[j] for j in neighbor_indices]
    values = [point_volume_features[j] for j in neighbor_indices]
    
    fused_features = []
    for q, k, v in zip(queries, keys, values):
        q_proj = W_q @ q
        k_proj = W_k @ k
        v_proj = W_v @ v
        attn = softmax((q_proj @ k_proj.T) / sqrt(dim))
        fused_features.append(attn @ v_proj)
        
    # Step 3: Projection
    # Project features of adaptive neighbor points onto the source view.
    # [G] Requires standard perspective projection using source view camera intrinsics/extrinsics.
    auxiliary_features = []
    for feat, idx in zip(fused_features, neighbor_indices):
        p = point_volume_features[idx]
        # Project 3D point to 2D source view coordinates
        cam_coords = extrinsics @ p
        uv = intrinsics @ cam_coords
        uv = uv[:2] / uv[2]
        aux_feat = bilinear_sample(source_view_features, uv)
        auxiliary_features.append(aux_feat)
        
    return fused_features, auxiliary_features
```

**Parameters:**
- Not given in the sources.

**Edge Cases and Pitfalls:**
- Geometric information in point volume features may be inaccurate due to occlusion or lighting variations [S1, unofficial]. The method aims to mitigate this but relies on the quality of the predicted depth map [S1, unofficial].

## Subtopics

### Attention-Guided Multi-scale Residual Fusion
A module designed to refine coarse disparity $D_{t0}$ with textural and semantic guides from the target view image $I_{t0}$ in a multi-scale, progressive manner to produce final disparity estimation $\hat{D}_{t0}$ [S2]. It sets itself apart by using RGB features to guide the refinement process through Feature Fusion Blocks and Residual Units [S2]. Choose this when high-precision disparity estimation is required from coarse inputs [S2]. It consists of Feature Fusion Blocks, Residual Units, Attention Units, and Interpolation ($\times 2$) [S2]. Inputs include RGB features and Disparity field [S2]. Operations include 2D Spatial Conv, 1D Spectral Conv, Spatial-to-Angular Reshape, Angular-to-Spatial Reshape, and ReLU [S2].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Experiments demonstrate superior performance in both novel view synthesis and dense geometry modeling without per-scene optimization [S1, unofficial].

**Strengths and Limitations:**
- Strengths: Improves geometric correctness by leveraging depth-guided neighbor fusion [S1, unofficial]. Fully differentiable and trainable end-to-end [S1, unofficial].
- Limitations: Relies on the accuracy of the predicted depth map; geometric information may still be inaccurate due to occlusion or lighting [S1, unofficial].

**When to Use:**
Use when point volume features suffer from geometric inaccuracies due to occlusion or lighting [S1, unofficial].

**When Not to Use:**
Not given in the sources.

## Background
Originated in the paper "Improved Neural Radiance Fields Using Pseudo-depth and Fusion" by Jingliang Li et al. (2023) [S1, unofficial]. It is used in the context of Neural Radiance Fields (NeRF) for image-based rendering, specifically for novel view synthesis and dense geometry modeling [S1, unofficial]. It builds on multi-scale encoding volumes similar to CasMVSNet [S1, unofficial].

## Sources
[S1] Improved Neural Radiance Fields Using Pseudo-depth and Fusion, https://core.ac.uk/download/577699041.pdf, fetched 2026-10-30 (unofficial)
[S2] Scale-Consistent Fusion: From Heterogeneous Local Sampling to Global Immersive Rendering, https://doi.org/10.1109/tip.2022.3205745, fetched 2026-10-26
