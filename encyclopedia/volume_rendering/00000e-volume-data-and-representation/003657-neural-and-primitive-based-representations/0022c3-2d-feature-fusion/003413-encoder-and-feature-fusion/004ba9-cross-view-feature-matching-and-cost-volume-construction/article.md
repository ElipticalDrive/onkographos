# Cross-View Feature Matching and Cost Volume Construction

Also called: Cost Volume Construction, Multi-View Feature Matching, Multi-View Feature Matching with Cost Volume, Plane-Sweep Cost Volume

## Overview
This method constructs a multi-view consistent depth estimate by matching 2D features extracted from multiple input images into a 3D cost volume [S1, S2]. It solves the ambiguity of single-view depth estimation by leveraging geometric constraints from neighboring views, enabling the subsequent lifting of 2D features into 3D space for volumetric reasoning [S1, S2]. It sets itself apart from sibling methods like [Attention-based Multi-View Density Prediction](10674-attention-based-multi-view-density-prediction.md) by explicitly constructing a cost volume via plane-sweep warping rather than relying solely on global attention mechanisms for density prediction, and differs from [Feature Fusion for Radiance Decoding](12875-feature-fusion-for-radiance-decoding.md) by focusing on geometric consistency for depth regression rather than radiance decoding [S1, S2].

## How it works
The method operates in three main phases: feature extraction, cost volume construction via plane-sweep, and depth regression [S1, S2].

### Inputs and Outputs
**Inputs:**
*   $N$ input RGB images $\{I_i\}_{i=1}^N$ [S1, S2].
*   Camera parameters for each view: intrinsic matrices $K_i$, rotation matrices $R_i$, and translation vectors $t_i$ [S3].
*   Depth range $[d_{min}, d_{max}]$ and number of depth candidates $D$ [S1, S2, S3].

**Outputs:**
*   A set of cost volumes $\{C_i\}_{i=1}^N$, one for each reference view [S1, S2].
*   A predicted depth map $D_i$ for each reference view (after regression) [S1, S2].

### Data Structures
1.  **Feature Map ($F_i$):**
    *   Shape: $\mathbb{R}^{C \times H/s \times W/s}$
    *   $H, W$: Original image height and width.
    *   $s$: Downsampling factor (typically 4 or 8) [S1].
    *   $C$: Feature dimension (e.g., 256 or 512 depending on backbone) [S2].
2.  **Cost Volume ($C_i$):**
    *   Shape: $\mathbb{R}^{H/s \times W/s \times D}$
    *   $D$: Number of discrete depth hypotheses [S1].
3.  **Depth Map ($D_i$):**
    *   Shape: $\mathbb{R}^{H/s \times W/s}$ (or full resolution $H \times W$ after upsampling) [S1].

### Numbered Steps

1.  **Feature Extraction:**
    For each of the $N$ input images $I_i$, apply a weight-sharing ResNet backbone [S1, S2] to extract downsampled feature maps $F_i$.
    *   Parameter: Downsampling factor $s$.
        *   $s=4$ for 256×256 resolution (e.g., RealEstate10K) [S1].
        *   $s=8$ for higher resolutions (e.g., TartanAir, ScanNet, KITTI, DL3DV) [S1].

2.  **Reference and Neighbor Selection:**
    For each reference view $i$:
    *   Select the top-2 nearest neighboring views from the remaining $N-1$ views based on camera pose proximity [S1, S2].
    *   *Note:* For efficiency, cross-view attention may be applied between the reference and these two neighbors using local window attention before warping [S2].

3.  **Depth Hypothesis Sampling:**
    Sample $D$ candidate depths $\{d_m\}_{m=1}^D$ uniformly or non-uniformly within the range $[d_{min}, d_{max}]$ [S1, S2, S3].

4.  **Feature Warping (Plane Sweep):**
    For each reference view $i$ and each depth candidate $d_m$:
    *   For each selected neighbor view $j$:
        *   Warp the feature map $F_j$ to the reference view $i$ at depth $d_m$ [S1, S2].
        *   The warping projects a pixel $p$ in the reference view to the source view $j$ using the camera geometry:
            $$ p_{j0} = K_j \left[ R_j (d_m K_i^{-1} p) + t_j \right] $$
            where $K_i, K_j$ are intrinsic matrices, $R_j, t_j$ are rotation and translation from reference to source [S3].
        *   Sample the feature value at $p_{j0}$ from $F_j$ using bilinear interpolation to obtain the warped feature $F_{j \to i}^{(m)}$ [G].

5.  **Cost Volume Construction:**
    *   Compute the similarity between the reference feature $F_i$ and the warped neighbor features $F_{j \to i}^{(m)}$ using the dot-product operation [S1, S2]:
        $$ S_{i,j}^{(m)}(u,v) = F_i(u,v) \cdot F_{j \to i}^{(m)}(u,v) $$
        where $(u,v)$ are spatial coordinates in the downsampled feature map [S1].
    *   If two neighbors are used, combine their correlation values by averaging [S1]:
        $$ C_i(u,v,m) = \frac{1}{2} \left( S_{i, j_1}^{(m)}(u,v) + S_{i, j_2}^{(m)}(u,v) \right) $$
    *   Stack the similarities for all $D$ depth candidates along the depth axis to form the cost volume $C_i \in \mathbb{R}^{H/s \times W/s \times D}$ [S1, S2].

6.  **Feature Fusion and Depth Regression:**
    *   Concatenate the monocular feature $F_{mono,i}$ (extracted from a separate monocular branch or the same ResNet) and the cost volume $C_i$ along the channel dimension [S1, S2].
    *   Pass the concatenated tensor through a 2D U-Net [S1, S2] to regress depth.
    *   The U-Net outputs a tensor of shape $\mathbb{R}^{H/s \times W/s \times D}$ representing depth probabilities [S1].
    *   Normalize the depth dimension $D$ using the softmax operation:
        $$ P_i(u,v,m) = \text{softmax}_m(C_i'(u,v,m)) $$
        where $C_i'$ is the U-Net output [S1].
    *   Compute the final depth map $D_i$ by taking the weighted average of depth candidates:
        $$ D_i(u,v) = \sum_{m=1}^D P_i(u,v,m) \cdot d_m $$
    *   *Optional:* Upsample the depth map to full resolution using a DPT head [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def resnet_backbone(x: torch.Tensor) -> torch.Tensor:
    """Weight-sharing ResNet backbone returning downsampled features [G]."""
    return F.relu(nn.Conv2d(x.shape[1], 256, kernel_size=3, stride=2, padding=1)(x))

def get_nearest_neighbors(ref_idx: int, cam_params: dict, top_k: int = 2) -> list:
    """Returns indices of top_k nearest neighbor views based on translation distance [G]."""
    t_ref = cam_params['t'][ref_idx]
    dists = [torch.norm(cam_params['t'][j] - t_ref) for j in range(len(cam_params['t'])) if j != ref_idx]
    sorted_indices = torch.argsort(dists)
    return [j for j in sorted_indices[:top_k]]

def cross_view_feature_matching_and_cost_volume(
    images: torch.Tensor,  # Shape: (N, 3, H, W)
    cam_params: dict,      # Contains K, R, t for each view as lists of tensors
    d_min: float,
    d_max: float,
    D: int,                # Number of depth candidates
    s: int                 # Downsampling factor (4 or 8)
) -> tuple:
    """
    Constructs cost volumes and predicts depth maps for N input views.
    """
    N = images.shape[0]
    H, W = images.shape[2], images.shape[3]
    h_feat, w_feat = H // s, W // s
    
    # 1. Feature Extraction
    features = []
    for i in range(N):
        F_i = resnet_backbone(images[i])
        features.append(F_i)
    
    # 2. Cost Volume Construction
    cost_volumes = []
    depth_maps = []
    depths = torch.linspace(d_min, d_max, D)
    
    for i in range(N):
        F_ref = features[i]  # (C, h_feat, w_feat)
        neighbor_indices = get_nearest_neighbors(i, cam_params, top_k=2)
        
        C_i = torch.zeros((h_feat, w_feat, D), device=images.device)
        
        for m, d_m in enumerate(depths):
            similarity_sum = torch.zeros((h_feat, w_feat), device=images.device)
            count = 0
            
            for j in neighbor_indices:
                F_src = features[j]  # (C, h_feat, w_feat)
                
                # 3. Warping
                # Create reference grid coordinates
                y, x = torch.meshgrid(torch.arange(h_feat), torch.arange(w_feat), indexing='ij')
                coords_ref = torch.stack([x.float(), y.float()], dim=-1)  # (h, w, 2)
                
                # Unproject to 3D: X_ref = d_m * K_i^-1 * p
                ones = torch.ones_like(coords_ref[..., 0])
                p_ref_hom = torch.stack([coords_ref[..., 0], coords_ref[..., 1], ones], dim=-1)  # (h, w, 3)
                p_ref_hom = p_ref_hom.permute(2, 0, 1).unsqueeze(0)  # (1, 3, h, w)
                X_ref = d_m * torch.linalg.inv(cam_params['K'][i]) @ p_ref_hom  # (1, 3, h, w)
                
                # Transform to source camera frame: X_src = R_j * X_ref + t_j
                X_src = (cam_params['R'][j] @ X_ref) + cam_params['t'][j].unsqueeze(-1).unsqueeze(-1)  # (1, 3, h, w)
                
                # Project to source image: p_src = K_j * X_src
                p_src_hom = cam_params['K'][j] @ X_src  # (1, 3, h, w)
                p_src = p_src_hom[:, :2, :, :] / p_src_hom[:, 2:, :, :]  # (1, 2, h, w)
                
                # Normalize to [-1, 1] for sampling
                p_src_norm = 2.0 * p_src / torch.tensor([w_feat, h_feat], device=images.device).view(1, 2, 1, 1) - 1.0
                p_src_norm = p_src_norm.permute(0, 2, 3, 1).squeeze(0)  # (h, w, 2)
                
                # Sample features using bilinear interpolation [G]
                warped_F = F.grid_sample(F_src.unsqueeze(0), p_src_norm.unsqueeze(0), mode='bilinear', align_corners=False).squeeze(0)  # (C, h, w)
                
                # 4. Correlation (Dot Product)
                corr = torch.sum(F_ref * warped_F, dim=0)  # (h, w)
                similarity_sum += corr
                count += 1
            
            if count > 0:
                C_i[:, :, m] = similarity_sum / count
        
        cost_volumes.append(C_i)
        
        # 5. Depth Regression
        # Concatenate monocular feature and cost volume in channel dimension [S1]
        # F_mono_i shape: (C_mono, h, w). C_i shape: (h, w, D)
        # Align shapes for 2D U-Net input: (C_total, h, w)
        F_mono_i = F_ref  # Using reference feature as monocular proxy if separate branch not provided
        concat_input = torch.cat([F_mono_i, C_i.permute(2, 0, 1)], dim=0)  # (C+C, h, w)
        
        # U-Net forward pass (placeholder for standard 2D U-Net architecture)
        # U-Net outputs depth probabilities over D candidates: (D, h, w)
        U_net_output = nn.Conv2d(concat_input.shape[0], D, kernel_size=3, padding=1)(concat_input)
        
        # Normalize depth dimension with softmax
        P_i = torch.softmax(U_net_output, dim=0)  # (D, h, w)
        
        # Weighted average of depth candidates
        depth_map = torch.sum(P_i * depths.view(D, 1, 1), dim=0)  # (h, w)
        depth_maps.append(depth_map)
        
    return cost_volumes, depth_maps
```

### Parameters
*   **$s$ (Downsampling factor):** 4 for 256×256 resolution; 8 for higher resolutions (TartanAir, ScanNet, KITTI, DL3DV) [S1].
*   **$D$ (Depth candidates):** Not given in the sources.
*   **$d_{min}, d_{max}$ (Depth range):** Not given in the sources.
*   **$N$ (Number of views):** Typically small (e.g., 3-5) for efficiency, selecting top-2 neighbors [S1].

### Edge Cases and Pitfalls
*   **Occlusions:** Features from occluded regions will not match correctly. The method relies on multi-view consistency, so occlusions can lead to incorrect depth estimates [S1].
*   **Texture-less Regions:** Lack of texture makes feature matching ambiguous. Integrating monocular depth features helps mitigate this [S1].
*   **Reflective Surfaces:** Reflections can cause incorrect feature matches. Monocular priors are used to handle these challenging scenarios [S1].
*   **Precision:** Warping requires accurate camera parameters. Errors in $K, R, t$ will lead to misalignment in the cost volume [S3].
*   **Boundaries:** Pixels near image boundaries may not have valid correspondences in neighboring views. Padding or masking may be required [G].

## Subtopics

### [Depth Module for Geometric Prior](13083-depth-module-for-geometric-prior.md)
The Depth Module for Geometric Prior is a component in feed-forward 3D Gaussian Splatting architectures that regresses a dense per-pixel depth map from monocular features and a cost volume. This depth map serves as a geometric prior for lifting 2D image features into 3D space, enabling the construction of 3D point clouds and voxel-based features for volumetric reasoning. It distinguishes itself from sibling methods like Low-cost Cross-View Aggregation by explicitly providing the depth geometry required for the subsequent 3D lifting stage, rather than just aggregating features.

### [Low-cost Cross-View Aggregation](15153-low-cost-cross-view-aggregation.md)
Low-cost Cross-View Aggregation is a CNN-based framework designed to process extremely long input sequences for large-scale indoor whole-scene reconstruction. It solves the problem of computationally intractable feature matching in long-sequence 3D Gaussian Splatting by constructing adaptive cost volumes among nearby views and aggregating features using a multi-scale structure. It sets itself apart from transformer-based alternatives by enabling efficient feature extraction and matching without global attention, thereby allowing long sequence reconstruction.

### [Variance-based Feature Aggregation](18102-variance-based-feature-aggregation.md)
Variance-based Feature Aggregation constructs a 3D geometry encoding volume by projecting 2D features from multiple input views into a shared 3D space and fusing them using statistical variance as the consistency metric.

### Hierarchical Matching
Hierarchical Matching performs a coarse depth prediction at a lower resolution (e.g., 1/8 or 1/4 of original image) and then refines it [S1]. It upsamples the coarse depth prediction by 2× and performs a correspondence search on feature maps with 2× higher resolution, restricted to the neighbors of the upsampled coarse depth [S1]. This constructs a smaller cost volume for the fine stage because the search range is limited by the coarse prediction [S1]. It uses the same feature fusion and depth regression procedure as the coarse stage to get higher-resolution depth predictions, which are subsequently upsampled to full resolution using a DPT head [S1]. Hierarchical scales typically use 2-scale features, e.g., 1/8 and 1/4, or 1/4 and 1/2 resolutions [S1].

### Feature Fusion and Depth Regression
Feature Fusion and Depth Regression concatenates the monocular feature $F_{mono,i}$ and the cost volume $C_i$ in the channel dimension [S1]. It passes the concatenated tensor through a 2D U-Net to regress depth [S1]. It normalizes the $D$ dimension (depth candidates) with the softmax operation and performs a weighted average of all depth candidates using the softmax probabilities to obtain the final depth output [S1]. The U-Net output tensor has shape $(H/s, W/s, D)$, where $D$ is the number of depth candidates [S1].

### Adaptive Depth Hypothesis Sampling and Cost Volume Construction
Adaptive Depth Hypothesis Sampling and Cost Volume Construction consolidates multiple feature volumes $\{V_i\}_{i=1}^N$ into a 3D cost volume $V$ using a variance-based aggregation strategy [S3]. It regularizes the cost volume into a depth probability volume using a 3D U-Net [S3]. It determines the probability $P_j(p)$ on a specified depth plane $D_j(p)$ for pixel $p$ [S3]. The warping definition is $p_{i0} = K_i [(R_i (d K^{-1} p) + t_i)]$, where $p$ is a pixel in the reference view, $p_{i0}$ is the corresponding pixel in the $i$-th source view, $d$ is the depth plane hypothesis, $K_i$ and $K$ are intrinsic matrices of the $i$-th source and reference cameras, and $R_i$ and $t_i$ are rotation and translation between views [S3]. The estimated depth is calculated as $\hat{D}(p) = \sum_{j=1}^J P_j(p) D_j(p)$, where $\hat{D}(p)$ is the estimated depth value for pixel $p$ [S3].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot (H/s) \cdot (W/s) \cdot D \cdot k)$, where $N$ is the number of views, $H, W$ are image dimensions, $D$ is the number of depth candidates, $s$ is the downsampling factor, and $k$ is the number of neighbors selected (typically 2) [S1, S2]. The warping and correlation steps dominate the computation [S1, S2].
*   **Memory Complexity:** $O(N \cdot (H/s) \cdot (W/s) \cdot D)$ to store the cost volumes [S1, S2]. This can be significant for high-resolution images and large $D$ [S1, S2].
*   **Measured Performance:** Inference time is measured on a single A100 GPU for two input views at 256×256 resolutions [S1]. Specific times are not given in the sources [S1].
*   **Scaling:** The method scales efficiently to a larger number of input views by selecting only the top-2 nearest neighbors for each reference view, achieving a good speed-accuracy trade-off [S1].
*   **Strengths:** Robust to occlusions and texture-less regions when combined with monocular features; provides multi-view consistent depth estimates [S1].
*   **Limitations:** Computationally expensive for high resolutions and large $D$; sensitive to camera calibration errors; struggles with reflective surfaces without monocular priors [S1].

## Background
The method originates from the field of Multi-View Stereo (MVS) and has been adapted for feed-forward 3D Gaussian Splatting architectures [S1, S2]. The plane-sweep cost volume construction is a classic technique in MVS [S2, S3]. The integration of monocular depth features to handle challenging scenarios like occlusions and texture-less regions was proposed in DepthSplat [S1]. The variance-based aggregation strategy was introduced in a neural volume rendering network based on attention mechanisms [S3]. The method is used in applications such as 3D Gaussian Splatting for novel view synthesis and depth estimation [S1, S2].

## Sources
[S1] DepthSplat: Connecting Gaussian Splatting and Depth, https://doi.org/10.1109/cvpr52734.2025.01534, fetched 2026-10-26
[S2] VolSplat: Rethinking Feed-Forward 3D Gaussian Splatting with Voxel-Aligned Prediction, https://doi.org/10.1007/978-3-032-37232-1_1, fetched 2026-10-26
[S3] Multi-View Stereo Network Based on Attention Mechanism and Neural Volume Rendering, https://doi.org/10.3390/electronics12224603, fetched 2026-10-26
