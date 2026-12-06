# FineSplat

Also called: Detailed Splats, Fine Patches, Local Groups

## Overview
FineSplat is a feed-forward 3D Gaussian Splatting framework that predicts a set of 3D Gaussians from $N$ context views (with or without known poses) using a two-stage dual-grouping strategy to balance local detail preservation with global multi-view reasoning [S1, unofficial]. It sets itself apart from siblings like [SparSplat](15813-sparsplat.md) and [Generalizable Pixel-Wise 3D Gaussian Splatting](17059-generalizable-pixel-wise-3d-gaussian-splatting.md) by employing high-resolution $4 \times 4$ patch tokens and a serialized 3D spatial grouping mechanism, which avoids the prohibitive cost of global multi-view attention while preserving fine-grained visual information [S1, unofficial].

## How it works
FineSplat operates in two stages: view-wise token grouping (Stage 1) and 3D spatial token grouping (Stage 2) [S1, unofficial].

### Inputs and Outputs
*   **Inputs:** $N$ context views (images $I \in \mathbb{R}^{N \times H \times W \times 3}$) and their camera poses (intrinsics and extrinsics) [S1, unofficial]. The number of views $N$ is sampled from $\{6, 12, 24, 32\}$ during training [S1, unofficial].
*   **Outputs:** A set of 3D Gaussian primitives defined by mean $\mu$, scale $s$, rotation $q$, opacity $\alpha$, and color $c$ [G].

### Data Structures
*   **Tokens:** $z \in \mathbb{R}^{M \times d}$, where $M = N \frac{H}{p} \frac{W}{p}$ is the number of fine-grained tokens, $p=4$ is the patch size, and $d$ is the token dimension [S1, unofficial].
*   **Gaussian Primitives:** Predicted per token. Each $4 \times 4$ token generates $K=4$ Gaussians, one for each $2 \times 2$ sub-patch [S1, unofficial].

### Step-by-Step Method

#### 1. Scene Normalization
To handle scale ambiguity in feed-forward reconstruction, scene scale is normalized using context camera poses [S1, unofficial]:
1.  Express all context camera poses in the mean context camera frame [S1, unofficial].
2.  Rescale translations so that all context camera centers lie within $[-1, 1]^3$ [S1, unofficial].
3.  Apply the same transformation to target poses [S1, unofficial].

#### 2. Stage 1: View-Wise Token Grouping
This stage encodes fine-grained features using limited attention scope [S1, unofficial].

1.  **Feature Extraction:** Encode input images into feature maps $F^l$ for levels $l \in \{1, 2, 3\}$ (finest to coarsest) using a backbone network [G].
2.  **Token Initialization:** Fuse features into $M$ fine-grained tokens $z^{(0)}$ using Equation (1) [S1, unofficial]:
    $$ z^{(0)} = \text{fuse}(\text{up}(\text{fuse}(\text{up}(F^3) + F^2)) + F^1) $$
    where $\text{up}(\cdot)$ is bilinear upsampling and $\text{fuse}(\cdot)$ is a convolutional fusion block [S1, unofficial].
3.  **Group-Wise Attention:** Perform attention within small view groups to keep reasoning affordable, exchanging information across views via coarser global tokens (Multi-View Pyramid architecture) [S1, unofficial].

#### 3. Stage 2: 3D Spatial Token Grouping
This stage refines tokens using 3D spatial proximity and rendering errors [S1, unofficial]. It is repeated for $T=4$ steps [S1, unofficial].

**For each step $t \in \{1, \dots, T\}$:**

1.  **Gaussian Prediction:** Decode tokens $z^{(t-1)}$ into an initial set of Gaussians using a lightweight linear Gaussian head $\mathcal{D}$ [S1, unofficial].
2.  **Patch-Aligned Sub-Pixel Reconstruction:**
    *   Predict 4 Gaussians per $4 \times 4$ token, assigning each to a non-overlapping $2 \times 2$ sub-patch [S1, unofficial].
    *   Learn a 2D image-space offset $\Delta = (\Delta_x, \Delta_y)$ for each Gaussian [S1, unofficial].
    *   Bound the offset using sub-patch stride $s=2$:
        $$ \delta_x = 2s \tanh(\Delta_x), \quad \delta_y = 2s \tanh(\Delta_y) $$
        This ensures $\delta_x, \delta_y \in [-s/2, s/2]$, keeping Gaussians within their $2 \times 2$ sub-patch [S1, unofficial].
    *   Compute displaced image coordinate $(u, v) = (u_c, v_c) + \delta$, where $(u_c, v_c)$ is the sub-patch center [S1, unofficial].
    *   Unproject $(u, v)$ using predicted camera intrinsics to get a direction vector [S1, unofficial]. Transform and normalize this direction using camera-to-world rotation, using camera translation as ray origin [S1, unofficial].
3.  **Error Feature Computation:**
    *   Render the predicted Gaussians into every context view to get rendered images $\hat{I}_n$ [S1, unofficial].
    *   Compute signed pixel error map $E_n = \hat{I}_n - I_n$ [S1, unofficial].
    *   Compute feature-level difference $\Delta \phi_n = \phi(\hat{I}_n) - \phi(I_n)$ using a pretrained ResNet-18 encoder $\phi(\cdot)$ [S1, unofficial].
    *   Combine with finest-scale features $F_n^1$ from Stage 1 via linear embeddings $E_{\text{err}}$ and $E_{\text{feat}}$:
        $$ F_n^{\text{err}} = [E_{\text{err}}(E_n, \Delta \phi_n); E_{\text{feat}}(F_n^1)] \in \mathbb{R}^{\frac{H}{p} \times \frac{W}{p} \times d_e} $$
        where $[\cdot; \cdot]$ denotes concatenation [S1, unofficial].
4.  **Error Aggregation:**
    *   For each token, gather two error signals [S1, unofficial]:
        *   **Self error ($e_{\text{self}}$):** From the patch where the token was predicted [S1, unofficial].
        *   **Aggregated error ($e_{\text{agg}}$):** Averaged over all context views where the token is visible (projected onto error feature maps and filtered by frustum/occlusion) [S1, unofficial].
5.  **3D Spatial Grouping (Serialized Attention):**
    *   Lift tokens to 3D space using predicted Gaussian centers [S1, unofficial].
    *   Order tokens along a space-filling curve [S1, unofficial].
    *   Partition tokens into groups of $S$ consecutive points along the curve [S1, unofficial].
    *   Apply self-attention within each group [S1, unofficial].
    *   Use four attention blocks, each using a different space-filling curve, so each token meets a different set of neighbors [S1, unofficial].
    *   Update tokens:
        $$ \Delta z_j^{(i)} = \text{Linear}(\text{SerialAttn}(h_j^{(i)})) $$
        $$ z_j^{(i+1)} = z_j^{(i)} + \Delta z_j^{(i)} $$
        where $h_j^{(i)}$ is the feature of token $j$ in group $i$ [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class FineSplat:
    def __init__(self, patch_size=4, num_steps=4, sub_patch_stride=2):
        self.patch_size = patch_size
        self.num_steps = num_steps
        self.sub_patch_stride = sub_patch_stride
        self.backbone = None 
        self.fuse_block = nn.Conv2d(...)
        self.gaussian_head = nn.Linear(...)
        self.resnet_encoder = None 
        self.error_embedder = nn.Linear(...)
        self.feature_embedder = nn.Linear(...)
        self.serial_attention_blocks = [nn.TransformerEncoderLayer(...) for _ in range(4)]

    def normalize_scene(self, context_poses):
        """Normalize scene scale to [-1, 1]^3 based on context camera centers."""
        # 1. Compute mean context camera frame
        # 2. Transform poses to this frame
        # 3. Compute median scale of camera centers
        # 4. Rescale translations so centers are in [-1, 1]^3
        # 5. Apply same transform to target poses
        return normalized_poses

    def stage_1(self, images):
        """Stage 1: View-Wise Token Grouping."""
        F = self.backbone(images)
        F1, F2, F3 = F[0], F[1], F[2]
        up_coarse = torch.nn.functional.interpolate(self.fuse_block(F3), scale_factor=2, mode='bilinear')
        fused_mid = self.fuse_block(up_coarse + F2)
        up_mid = torch.nn.functional.interpolate(fused_mid, scale_factor=2, mode='bilinear')
        z0 = self.fuse_block(up_mid + F1)
        z0 = self.view_wise_attention(z0)
        return z0

    def differentiable_rasterize(self, gaussians, poses):
        """Standard differentiable splatting of Gaussians to image space."""
        # Projects Gaussians to 2D, sorts by depth, and alpha-blends colors
        return torch.zeros_like(self.context_images) 

    def aggregate_token_errors(self, tokens, error_features, poses):
        """Gathers self and aggregated error features per token based on visibility."""
        # Projects token 3D centers to 2D, checks frustum/occlusion, 
        # and concatenates e_self and e_agg
        return token_errors

    def serialized_attention_step(self, tokens, token_errors, token_3d):
        """Applies serialized attention using space-filling curves."""
        updated_tokens = tokens
        for i, curve_func in enumerate(self.space_filling_curves):
            # Compute Morton/Z-order indices for 3D positions
            curve_indices = curve_func(token_3d)
            sorted_idx = torch.argsort(curve_indices)
            ordered_tokens = tokens[sorted_idx]
            ordered_errors = token_errors[sorted_idx]
            
            # Group into windows of size S and apply attention
            grouped_tokens = self.serial_attention_blocks[i](ordered_tokens, ordered_errors)
            
            # Scatter back
            updated_tokens = torch.zeros_like(tokens)
            updated_tokens[sorted_idx] = grouped_tokens
        return updated_tokens

    def forward(self, context_images, context_poses):
        """Full FineSplat pipeline."""
        normalized_poses = self.normalize_scene(context_poses)
        tokens = self.stage_1(context_images)
        self.stage_1_features = self.extract_stage_1_features(context_images)
        
        for t in range(self.num_steps):
            gaussians = self.gaussian_head(tokens)
            rendered_images = self.differentiable_rasterize(gaussians, normalized_poses)
            
            error_features = []
            for n in range(len(context_images)):
                E_n = rendered_images[n] - context_images[n]
                Delta_phi_n = self.resnet_encoder(rendered_images[n]) - self.resnet_encoder(context_images[n])
                F_n_1 = self.stage_1_features[n]
                F_n_err = torch.cat([self.error_embedder(torch.cat([E_n, Delta_phi_n], dim=1)), self.feature_embedder(F_n_1)], dim=1)
                error_features.append(F_n_err)
                
            token_errors = self.aggregate_token_errors(tokens, error_features, normalized_poses)
            token_3d = self.get_gaussian_centers(gaussians)
            tokens = self.serialized_attention_step(tokens, token_errors, token_3d)
            
        return self.gaussian_head(tokens)
```

### Parameters
*   **Patch size ($p$):** $4 \times 4$ pixels [S1, unofficial].
*   **Sub-patch stride ($s$):** $2$ [S1, unofficial].
*   **Number of steps ($T$):** $4$ [S1, unofficial].
*   **Number of Gaussians per token ($K$):** $4$ [S1, unofficial].
*   **Group size ($S$):** Size of groups for serialized attention (number of consecutive points along the space-filling curve) [S1, unofficial].
*   **Number of context views ($N$):** Sampled from $\{6, 12, 24, 32\}$ during training [S1, unofficial].

### Edge Cases and Pitfalls
*   **Blind Spots in View Grouping:** Fixed view grouping in Stage 1 leaves blind spots where fine-grained tokens in different groups cannot interact [S1, unofficial]. This is mitigated by Stage 2's 3D spatial grouping, which connects tokens across view groups once lifted to 3D [S1, unofficial].
*   **Scale Ambiguity:** Feed-forward reconstruction suffers from scale ambiguity [S1, unofficial]. This is handled by normalizing the scene scale using context camera poses, ensuring all context camera centers lie within $[-1, 1]^3$ [S1, unofficial].
*   **Diminishing Returns:** Quality improves gradually with more Stage 2 steps, but going beyond 4 steps yields no further gain [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** FineSplat is efficient due to its dual-grouping strategy [S1, unofficial]. It avoids global multi-view attention by using view-wise grouping in Stage 1 and serialized 3D spatial grouping in Stage 2 [S1, unofficial].
*   **Memory Complexity:** Uses a small primitive budget [S1, unofficial]. For example, it uses 62K Gaussians on DL3DV with 6 views [S1, unofficial].
*   **Performance:**
    *   **DL3DV (6 views):** 27.325 PSNR, 0.871 SSIM, 0.115 LPIPS [S1, unofficial].
    *   **RE10K (6 views):** 27.394 PSNR, 0.886 SSIM, 0.116 LPIPS [S1, unofficial].
    *   **Mip-NeRF 360 (128 views):** 23.463 PSNR, 0.706 SSIM, 0.214 LPIPS [S1, unofficial].
*   **Strengths:** High quality with fine-grained details, efficient reconstruction time, strong generalization to unseen datasets (zero-shot) [S1, unofficial].
*   **Limitations:** Performance may degrade if the number of input views is very large and tokens observing the same surface are separated into different view groups, though Stage 2 compensates for this [S1, unofficial].

## Background
FineSplat was introduced in 2026 by [S1, unofficial]. It is trained on the DL3DV dataset and evaluated on DL3DV, RealEstate10K (RE10K), and Mip-NeRF 360 for novel view synthesis [S1, unofficial]. It builds on the principles of feed-forward 3D Gaussian Splatting, addressing the trade-off between fine-grained detail and computational cost in multi-view reasoning [S1, unofficial].

## Sources
[S1] FineSplat: Fine Patches, Local Groups, Detailed Splats, https://arxiv.org/abs/2610.25011, fetched 2026-10-29 (unofficial)
