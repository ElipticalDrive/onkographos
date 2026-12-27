# FineSplat

Also called: Detailed Splats, Fine Patches, Local Groups

## Overview
FineSplat is a feed-forward 3D Gaussian Splatting framework that predicts a set of 3D Gaussians from $N$ context views (with or without known poses) using a two-stage dual-grouping strategy to balance local detail preservation with global multi-view reasoning [S1, unofficial]. It distinguishes itself from siblings like [SparSplat](15813-sparsplat.md) and [Generalizable Pixel-Wise 3D Gaussian Splatting](17059-generalizable-pixel-wise-3d-gaussian-splatting.md) by employing high-resolution 4x4 patch tokens and a serialized attention mechanism in 3D space, avoiding the prohibitive cost of global multi-view attention while preserving fine-grained visual information [S1, unofficial].

## How it works
FineSplat operates in two stages: view-wise token grouping (Stage 1) and 3D spatial token grouping with error feedback (Stage 2) [S1, unofficial].

### Inputs and Outputs
*   **Inputs:** $N$ context views $I \in \mathbb{R}^{N \times H \times W \times 3}$, optionally with camera poses [S1, unofficial].
*   **Outputs:** A set of 3D Gaussian primitives (centers, covariances, colors, opacities) representing the scene [S1, unofficial].

### Data Structures
1.  **Tokens:** $z \in \mathbb{R}^{M \times d}$, where $M = N \cdot \frac{H}{p} \cdot \frac{W}{p}$ is the number of fine-grained tokens, $p$ is the patch size (default 4), and $d$ is the token dimension [S1, unofficial].
2.  **Gaussian Primitives:** Predicted per token, with $K$ Gaussians generated per token (default $K=4$) [S1, unofficial].
3.  **Error Feature Maps:** $F_n^{err} \in \mathbb{R}^{\frac{H}{p} \times \frac{W}{p} \times d_e}$ for each view $n$, combining pixel error, feature difference, and image context [S1, unofficial].

### Parameters
*   $p$: Patch size. Default: 4 (4x4 pixels) [S1, unofficial].
*   $T$: Number of iterative refinement steps in Stage 2. Default: 4 [S1, unofficial].
*   $K$: Number of Gaussians per token. Default: 4 [S1, unofficial].
*   $S$: Size of groups for serialized attention in 3D spatial grouping (number of consecutive points along the space-filling curve) [S1, unofficial].
*   $s$: Sub-patch stride. Default: 2 (for 4x4 tokens divided into 2x2 sub-patches) [S1, unofficial].
*   $N$: Number of input context views. Training samples $N \in \{6, 12, 24, 32\}$ [S1, unofficial].

### Steps

#### Stage 1: View-Wise Token Grouping
1.  **Feature Extraction:** Extract feature maps $F^l$ for levels $l \in \{1, 2, 3\}$ (finest to coarsest) from the input images using a backbone architecture [S1, unofficial].
2.  **Token Initialization:** Fuse features into $M$ fine-grained tokens $z^{(0)}$ using the following equation:
    $$ z^{(0)} = \text{fuse}\left(\text{up}\left(\text{fuse}\left(\text{up}(F^3) + F^2\right)\right) + F^1\right) $$
    where $\text{up}(\cdot)$ denotes bilinear upsampling and $\text{fuse}(\cdot)$ is a convolutional fusion block [S1, unofficial].
3.  **View-Wise Attention:** Encode tokens using view-wise token grouping, which performs fine-grained attention within small view groups and exchanges information across all views via coarser global tokens, restricting attention scope to keep computation affordable [S1, unofficial].

#### Stage 2: 3D Spatial Token Grouping and Refinement
Repeat for $t = 1$ to $T$ (default 4 steps):

1.  **Gaussian Prediction:** Decode tokens $z^{(t-1)}$ into an initial set of 3D Gaussians using a lightweight linear Gaussian head $\mathcal{D}$ [S1, unofficial].
    *   **Patch-Aligned Sub-Pixel Reconstruction:** For each 4x4 token, predict 4 Gaussians, assigning each to a non-overlapping 2x2 sub-patch [S1, unofficial].
    *   **Offset Prediction:** Learn a 2D image-space offset $\Delta = (\Delta_x, \Delta_y)$ for each Gaussian [S1, unofficial].
    *   **Bound Offset:** Compute bounded shifts $\delta_x, \delta_y$ to ensure Gaussians stay within their 2x2 sub-patch:
        $$ \delta_x = 2s \tanh(\Delta_x), \quad \delta_y = 2s \tanh(\Delta_y) $$
        where $s=2$ is the sub-patch stride, ensuring $\delta_x, \delta_y \in [-s/2, s/2]$ [S1, unofficial].
    *   **Ray Unprojection:** For a sub-patch with center $(u_c, v_c)$, compute displaced coordinate $(u, v) = (u_c, v_c) + \delta$ [S1, unofficial]. Unproject using predicted camera intrinsics to get direction [S1, unofficial]. Transform and normalize direction using camera-to-world rotation, using camera translation as ray origin [S1, unofficial].
2.  **Rendering:** Render the predicted Gaussians into every context view $n$ to obtain rendered images $\hat{I}_n$ [S1, unofficial].
3.  **Error Feature Computation:** For each view $n$, compute error features $F_n^{err}$ [S1, unofficial]:
    *   **Signed Error Map:** $E_n = \hat{I}_n - I_n$ [S1, unofficial].
    *   **Feature Difference:** $\Delta\phi_n = \phi(\hat{I}_n) - \phi(I_n)$, where $\phi(\cdot)$ is a pretrained ResNet-18 encoder [S1, unofficial].
    *   **Combine:** Concatenate embeddings of error and finest-scale features $F_n^1$:
        $$ F_n^{err} = [E_{err}(E_n, \Delta\phi_n); E_{feat}(F_n^1)] \in \mathbb{R}^{\frac{H}{p} \times \frac{W}{p} \times d_e} $$
        where $E_{err}$ and $E_{feat}$ are linear embedding layers [S1, unofficial].
4.  **Error Aggregation:** For each token, gather two error signals [S1, unofficial]:
    *   **Self Error ($e_{self}$):** From the patch where the token is predicted [S1, unofficial].
    *   **Aggregated Error ($e_{agg}$):** Average of error features over all context views where the token is visible (projected via $\pi_n(\cdot)$ and occlusion tested) [S1, unofficial].
5.  **3D Spatial Grouping:** Lift tokens to 3D space using predicted Gaussian centers [S1, unofficial]. Regroup tokens based on spatial proximity in 3D world coordinates [S1, unofficial].
    *   **Serialized Attention:** Order points along a space-filling curve, partition into groups of $S$ consecutive points, and apply self-attention within each group [S1, unofficial].
    *   **Multiple Curves:** Use four attention blocks, each with a different space-filling curve, so each token meets a different set of neighbors [S1, unofficial].
    *   **Update:** Compute token residual $\Delta z_j^{(i)} = \text{Linear}(\text{SerialAttn}(h_j^{(i)}))$ and update $z_j^{(i+1)} = z_j^{(i)} + \Delta z_j^{(i)}$ [S1, unofficial].
6.  **Re-decode:** Decode updated tokens into a new set of Gaussian primitives [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class FineSplat:
    def __init__(self, patch_size=4, num_steps=4, sub_patch_stride=2, num_gaussians_per_token=4):
        self.p = patch_size
        self.T = num_steps
        self.s = sub_patch_stride
        self.K = num_gaussians_per_token
        # Extracts multi-scale features F1, F2, F3 [S1, unofficial]
        self.backbone = nn.Module()
        self.fuse_block = nn.Conv2d(...)  # Convolutional fusion block [S1, unofficial]
        self.gaussian_head = nn.Linear(...)  # Lightweight linear Gaussian head D [S1, unofficial]
        self.resnet_encoder = None  # Pretrained ResNet-18 encoder phi [S1, unofficial]
        self.err_enc = nn.Linear(...)  # Linear embedding layer E_err [S1, unofficial]
        self.feat_enc = nn.Linear(...)  # Linear embedding layer E_feat [S1, unofficial]
        self.serial_attn_blocks = [nn.MultiheadAttention(...) for _ in range(4)]  # 4 serialized attention blocks [S1, unofficial]
        self.space_filling_curves = ['hilbert', 'z_order', 'peano', 'moore']  # Four distinct curves [S1, unofficial]
        self.linear_proj = nn.Linear(...)  # Linear layer for token residual [S1, unofficial]

    def stage_1(self, images):
        N, H, W, _ = images.shape
        F1, F2, F3 = self.backbone(images)  # Extract multi-scale features [S1, unofficial]
        # z^(0) = fuse(up(fuse(up(F^3) + F^2)) + F^1)
        F3_up = self.up(F3.permute(0, 3, 1, 2))
        temp = self.fuse_block(F3_up + F2.permute(0, 3, 1, 2))
        temp2 = self.up(temp)
        z0 = self.fuse_block(temp2 + F1.permute(0, 3, 1, 2))
        z0 = z0.permute(0, 2, 3, 1).reshape(N * (H // self.p) * (W // self.p), -1)
        z0 = self.view_wise_attention(z0)  # Fine-grained attention within view groups [S1, unofficial]
        return z0

    def stage_2(self, z_prev, images, poses):
        gaussians = self.gaussian_head(z_prev)  # Decode to K Gaussians per token [S1, unofficial]
        rendered_images = self.render(gaussians, poses)  # Standard 3DGS differentiable rasterization [G]
        
        error_features = []
        for n in range(len(images)):
            E_n = rendered_images[n] - images[n]  # Signed error map [S1, unofficial]
            phi_hat = self.resnet_encoder(rendered_images[n])
            phi_gt = self.resnet_encoder(images[n])
            Delta_phi_n = phi_hat - phi_gt  # Feature difference [S1, unofficial]
            F_n_1 = self.get_finest_features(n)  # Finest-scale features from Stage 1 [S1, unofficial]
            E_err_emb = self.err_enc(torch.cat([E_n, Delta_phi_n], dim=-1))
            F_feat_emb = self.feat_enc(F_n_1)
            F_n_err = torch.cat([E_err_emb, F_feat_emb], dim=-1)  # Concatenate embeddings [S1, unofficial]
            error_features.append(F_n_err)
            
        token_errors = self.aggregate_token_errors(z_prev, error_features, poses)  # Self & aggregated errors [S1, unofficial]
        centers_3d = self.get_centers_3d(gaussians)  # Extract centers from Gaussian parameters [G]
        
        z_new = z_prev
        for i, curve in enumerate(self.space_filling_curves):
            indices = self.order_by_curve(centers_3d, curve)  # Map to 1D curve index [G]
            groups = self.create_groups(indices, S=self.s)  # Split into contiguous chunks of size S [G]
            for group in groups:
                group_tokens = z_new[group]
                group_errors = token_errors[group]
                attn_input = torch.cat([group_tokens, group_errors], dim=-1)
                attn_out = self.serial_attn_blocks[i](attn_input)
                delta_z = self.linear_proj(attn_out)
                z_new[group] = group_tokens + delta_z  # Update tokens [S1, unofficial]
        return z_new

    def render(self, gaussians, poses):
        # Sources do not specify the exact implementation for this helper.
        pass

    def aggregate_token_errors(self, z, error_features, poses):
        # Sources do not specify the exact implementation for this helper.
        pass

    def get_centers_3d(self, gaussians):
        # Sources do not specify the exact implementation for this helper.
        pass

    def order_by_curve(self, points, curve):
        # Sources do not specify the exact implementation for this helper.
        pass

    def create_groups(self, indices, S):
        # Sources do not specify the exact implementation for this helper.
        pass
```

### Edge Cases and Pitfalls
*   **Blind Spots:** Fixed view grouping in Stage 1 leaves blind spots where fine-grained tokens in different groups cannot interact [S1, unofficial]. Stage 2's 3D spatial grouping connects tokens across view groups once lifted to 3D [S1, unofficial].
*   **Scale Ambiguity:** Feed-forward reconstruction is scale-ambiguous [S1, unofficial]. The method handles this by normalizing scene scale using context camera poses: poses are expressed in the mean context camera frame, and translations are rescaled so all context camera centers lie within $[-1, 1]^3$ [S1, unofficial].
*   **Iteration Count:** Quality improves gradually with more Stage 2 steps, but going beyond 4 steps yields no further gain [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** FineSplat is efficient due to the dual-grouping strategy [S1, unofficial]. Stage 1 uses local view-wise attention, and Stage 2 uses serialized attention with space-filling curves, which scales favorably with token count compared to explicit k-nearest-neighbor search [S1, unofficial].
*   **Memory Complexity:** Uses a compact Gaussian representation [S1, unofficial]. On DL3DV with 6 views, it uses 62K Gaussians; on Mip-NeRF 360 with 128 views, it uses 1.6M Gaussians [S1, unofficial].
*   **Performance:**
    *   DL3DV (6 views): 27.325 PSNR, 0.871 SSIM, 0.115 LPIPS [S1, unofficial].
    *   RE10K (6 views): 27.394 PSNR, 0.886 SSIM, 0.116 LPIPS [S1, unofficial].
    *   Mip-NeRF 360 (128 views): 23.463 PSNR, 0.706 SSIM, 0.214 LPIPS [S1, unofficial].
*   **Strengths:** High quality with small primitive budget; fast reconstruction time compared to baselines like ZipSplat and YoNoSplat; handles varying numbers of input views [S1, unofficial].
*   **Limitations:** Performance may degrade if a single pass must reconstruct a very large scene with many views, as tokens observing the same surface are more often separated into different view groups (mitigated by Stage 2) [S1, unofficial].

## Background
FineSplat is a feed-forward 3D Gaussian Splatting framework presented by Xu et al. [S1, unofficial]. It is trained on the DL3DV dataset and evaluated on DL3DV, RealEstate10K (RE10K), and Mip-NeRF 360 for novel view synthesis [S1, unofficial]. It builds on the principles of feed-forward generalizable reconstruction [Feed-forward Generalizable Reconstruction](16746-feed-forward-generalizable-reconstruction.md) [S1, unofficial].

## Sources
[S1] FineSplat: Fine Patches, Local Groups, Detailed Splats, https://arxiv.org/abs/2610.25011, fetched 2026-10-29 (unofficial)
