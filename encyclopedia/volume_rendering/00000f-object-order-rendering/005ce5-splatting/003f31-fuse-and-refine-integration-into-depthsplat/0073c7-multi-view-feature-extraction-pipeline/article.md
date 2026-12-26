# Multi-View Feature Extraction Pipeline

Also called: Cross-View U-Net Fusion, MVSplat Multi-View Depth Estimation, Multi-View Branch, Multi-View Feature Extraction

## Overview
The Multi-View Feature Extraction Pipeline aggregates geometry-aware features from multiple input views to produce a unified low-resolution feature tensor [S2, unofficial]. It distinguishes itself by combining multi-view transformer features, monocular depth priors, and cost-volume matching evidence, outputting a fixed $H/4 \times W/4$ resolution tensor suitable for downstream compression or rendering [S2, unofficial]. It builds on [Fuse-and-Refine Integration into DepthSplat](9958-fuse-and-refine-integration-into-depthsplat.md) [S2, unofficial].

## How it works
**Inputs:**
- $N$ input views with images, camera parameters (intrinsics and extrinsics), and near/far depth ranges [S2, unofficial].
- Dataset identifier (e.g., RealEstate10K, ACID, DL3DV) [S2, unofficial].

**Outputs:**
- Fused feature tensor $F_1 \in \mathbb{R}^{N \times C \times \frac{H}{4} \times \frac{W}{4}}$, where $N$ is the number of views, $C$ is the feature dimension, and $H, W$ are the input image dimensions [S2, unofficial].

**Data Structures:**
- **Multi-view features ($F_{mv}$):** Tensor of shape $N \times C \times \frac{H}{4} \times \frac{W}{4}$ [S2, unofficial].
- **Monocular features ($F_{mono}$):** Tensor of shape $N \times C_{mono} \times \frac{H}{4} \times \frac{W}{4}$ [G].
- **Cost volumes ($V_{cv}$):** Tensor of shape $N \times D \times \frac{H}{4} \times \frac{W}{4}$, where $D$ is the number of depth candidates [G].
- **Fused features ($F_1$):** Tensor of shape $N \times C \times \frac{H}{4} \times \frac{W}{4}$ [S2, unofficial].

**Steps:**

1. **Per-View Feature Extraction:**
   Extract per-view features using a lightweight ResNet-style backbone [S2, unofficial].

2. **Multi-View Transformer Aggregation:**
   Process the per-view features with a multi-view Transformer composed of alternating self-attention and cross-view attention layers [S2, unofficial].
   - For $N > 2$ views, restrict cross-view interaction to nearby source views to maintain computational efficiency [S2, unofficial].
   - Resize the resulting features to a common spatial resolution of $\frac{H}{4} \times \frac{W}{4}$, yielding $F_{mv} \in \mathbb{R}^{N \times C \times \frac{H}{4} \times \frac{W}{4}}$ [S2, unofficial].

3. **Cost-Volume Construction:**
   Construct per-view cost volumes using plane-sweep stereo [S2, unofficial].
   - For each reference view, sample depth candidates within the near–far range [S2, unofficial].
   - Warp source view features to the reference camera at each candidate depth using known camera parameters [S2, unofficial].
   - Compute correlations between warped source features and reference features [S2, unofficial].
   - Aggregate correlations from selected neighboring views [S2, unofficial].
   - **Dataset-Specific Handling:**
     - For RealEstate10K and ACID: Construct the cost volume directly from the $\frac{1}{4}$-resolution multi-view features [S2, unofficial].
     - For DL3DV: Due to high computational overhead from large resolution and many views, bilinearly downsample the multi-view features to a lower spatial resolution for cost-volume computation, then bilinearly upsample the resulting cost-volume features back to $\frac{H}{4} \times \frac{W}{4}$ [S2, unofficial].

4. **Monocular Geometric Prior Extraction:**
   Extract per-view geometric priors independently using a monocular depth branch initialized from DepthAnything V2 [S2, unofficial].
   - Resize these features to $\frac{H}{4} \times \frac{W}{4}$ [S2, unofficial].

5. **Cross-View U-Net Fusion:**
   Fuse monocular geometric features, multi-view matching features, and cost-volume information using a cross-view U-Net [S2, unofficial].
   - Retain the low-resolution U-Net representation at $\frac{1}{4}$ input resolution as the final output $F_1$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_view_feature_extraction_pipeline(images, cameras, near_far_ranges, dataset_name):
    """
    Extracts and fuses multi-view features.
    
    Args:
        images: List of N images, shape (H, W, 3).
        cameras: List of N camera parameters (intrinsics, extrinsics).
        near_far_ranges: List of N tuples (near, far).
        dataset_name: String, one of 'RealEstate10K', 'ACID', 'DL3DV'.
        
    Returns:
        F1: Fused feature tensor, shape (N, C, H/4, W/4).
    """
    N = len(images)
    H, W = images[0].shape[:2]
    target_size = (H // 4, W // 4)
    
    # Step 1: Per-View Feature Extraction
    # Shallow ResNet-like CNN extracts 4x downsampled features
    per_view_features = [resnet_cnn(img) for img in images]
    
    # Step 2: Multi-View Transformer Aggregation
    # Alternating self- and cross-attention (Swin local window attention)
    # For N > 2, restrict cross-attention to nearby source views
    F_mv_raw = multi_view_transformer(per_view_features, cameras, restrict_neighbors=(N > 2))
    # Resize to common H/4 x W/4 resolution
    F_mv = [resize_bilinear(f, target_size) for f in F_mv_raw]
    
    # Step 3: Cost-Volume Construction
    cost_volumes = []
    for i in range(N):
        ref_feat = F_mv[i]
        ref_cam = cameras[i]
        near, far = near_far_ranges[i]
        
        # Sample depth candidates within near-far range
        depth_candidates = sample_depth_candidates(near, far)
        
        # Select neighboring views for aggregation
        source_indices = get_neighboring_views(i, N)
        
        # Dataset-specific resolution handling
        if dataset_name == 'DL3DV':
            # Temporary bilinear downsampling to reduce overhead
            low_res_size = (ref_feat.shape[2] // 2, ref_feat.shape[3] // 2)
            ref_feat_low = resize_bilinear(ref_feat, low_res_size)
            src_feats_low = [resize_bilinear(F_mv[j], low_res_size) for j in source_indices]
            
            # Compute cost volume at lower resolution
            cv_low = plane_sweep_stereo(ref_feat_low, src_feats_low, source_indices, ref_cam, depth_candidates)
            
            # Upsample back to H/4 x W/4
            cv = resize_bilinear(cv_low, target_size)
        else:
            # RealEstate10K and ACID: Direct construction from 1/4-resolution features
            cv = plane_sweep_stereo(ref_feat, [F_mv[j] for j in source_indices], source_indices, ref_cam, depth_candidates)
        cost_volumes.append(cv)
        
    # Step 4: Monocular Geometric Prior Extraction
    # Independent branch initialized from DepthAnything V2
    F_mono_raw = [monocular_depth_model(img) for img in images]
    F_mono = [resize_bilinear(f, target_size) for f in F_mono_raw]
    
    # Step 5: Cross-View U-Net Fusion
    # Fuse multi-view, monocular, and cost-volume features
    F1 = cross_view_unet(F_mv, F_mono, cost_volumes)
    
    return F1

# Standard operations / helpers
def resnet_cnn(img): return conv_net(img)
def multi_view_transformer(feats, cams, restrict_neighbors): return transformer(feats, cams, restrict_neighbors)
def resize_bilinear(tensor, size): return interpolate(tensor, size, mode='bilinear')
def sample_depth_candidates(near, far): return linspace(near, far, num=D)
def get_neighboring_views(ref_idx, N): return [j for j in range(N) if j != ref_idx][:K]
def plane_sweep_stereo(ref_feat, src_feats, src_indices, ref_cam, depths):
    cv = []
    for d in depths:
        warped = []
        for j in src_indices:
            # Warp source feature to reference camera at depth d
            w = warp_feature(src_feats[j], ref_cam, d)
            warped.append(w)
        # Compute correlations and aggregate
        corr = sum(correlate(ref_feat, w) for w in warped)
        cv.append(corr)
    return stack(cv, axis=0)
def monocular_depth_model(img): return depth_model(img)
def cross_view_unet(f_mv, f_mono, cv): return unet([f_mv, f_mono, cv])
```

**Parameters:**
- Spatial resolution scaling factor: $1/4$ of the input resolution [S2, unofficial].
- Feature dimension $C$: Not given in the sources [G].
- Number of depth candidates $D$: Not given in the sources [G].

**Edge Cases and Pitfalls:**
- **DL3DV Overhead:** Large spatial resolution and many input views cause high computational and memory overhead during cost-volume construction. Mitigated by temporary bilinear downsampling before computation and upsampling back to $1/4$ resolution [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Strengths:** Not given in the sources [G].
- **Limitations:** Not given in the sources [G].
- **When to use:** Not given in the sources [G].
- **When not to use:** Not given in the sources [G].

## Background
The method is part of the FeCoSplat framework, which builds on DepthSplat [S2, unofficial]. It was introduced in "FeCoSplat: Feedback-Guided Compression for Feed-Forward 3D Gaussian Splatting" [S2, unofficial].

## Sources
[S1] MVSplat: Efficient 3D Gaussian Splatting from Sparse Multi-view Images, https://doi.org/10.1007/978-3-031-72664-4_21, fetched 2026-10-26
[S2] FeCoSplat: Feedback-Guided Compression for Feed-Forward 3D Gaussian Splatting, https://arxiv.org/abs/2609.33330, fetched 2026-10-29 (unofficial)
