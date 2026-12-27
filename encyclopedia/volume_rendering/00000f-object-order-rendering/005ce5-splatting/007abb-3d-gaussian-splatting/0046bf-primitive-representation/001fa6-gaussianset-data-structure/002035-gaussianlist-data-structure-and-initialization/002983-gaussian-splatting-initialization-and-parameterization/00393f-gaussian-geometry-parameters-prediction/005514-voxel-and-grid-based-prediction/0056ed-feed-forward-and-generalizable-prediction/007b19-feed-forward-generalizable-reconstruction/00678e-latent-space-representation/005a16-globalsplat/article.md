# GlobalSplat
## Overview
GlobalSplat is a feed-forward 3D Gaussian Splatting framework that aligns multi-view inputs into a fixed set of global latent scene tokens before decoding explicit 3D geometry, preventing representation bloat and ensuring global consistency [S1]. It sets itself apart from siblings like [CodecSplat](18143-codecsplat.md) and [latentSplat](18652-latentsplat.md) by using an iterative, disentangled dual-branch attention architecture and a coarse-to-fine capacity curriculum to achieve a superior quality-efficiency trade-off in large-context settings [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** A set of $C$ input views $\mathcal{I} = \{I_i\}_{i=1}^C$ with corresponding camera poses $T_i$ and intrinsics $\kappa_i$ [S1].
*   **Output:** A fixed set of $N$ 3D Gaussians $\{g_k\}_{k=1}^N$, each defined by mean $\mu$, scale $S$, rotation $R$, opacity $\alpha$, and SH coefficients $c$ [S1].

**Data Structures:**
*   **Latent Tokens:** A set of $M$ learnable latent tokens $l_j \in \mathbb{R}^d$ and learnable register tokens. In the standard configuration, $M=2048$ and $d=512$ [S1].
*   **Patch Features:** Input images are patchified into $8 \times 8$ patches [S1].
*   **Gaussian Candidates:** For each latent token, the decoder predicts $K_s=16$ candidates for geometry and appearance attributes [S1].

**Preprocessing:**
1.  **Scene Normalization:** Map the scene into a canonical coordinate system using a similarity transform [S1].
    *   Compute the canonical frame origin as the mean camera center: $\bar{o} = \frac{1}{C} \sum_{i=1}^C o_i$ [S1].
    *   Compute axes by averaging camera viewing directions and re-orthonormalizing [S1].
    *   Let $T_{\text{avg}}$ be the resulting average pose [S1].
    *   Express all cameras in this frame: $\hat{T}_i = T_{\text{avg}}^{-1} T_i$ [S1].
    *   Compute scene scale $s = \max_{a,b} \|\hat{o}_a - \hat{o}_b\|_2$ [S1].
    *   Scale camera translations: $\tilde{o}_i = \frac{\hat{o}_i}{s}$ [S1].
2.  **Image Preprocessing:** Resize image to height 256 preserving aspect ratio, round width to multiple of patch size 8, update intrinsics, apply centered square crop, and final resize to $256 \times 256$ [S1].

**Encoding (Dual-Branch Iterative Attention):**
1.  **Input Context Construction:** For each input view $i$ and patch $p$:
    *   Extract RGB patch tokens $u_{i,p}^{\text{rgb}}$ [S1].
    *   Compute dense Plücker-ray features and patchify to get $r_{i,p}$ [S1].
    *   Map rays with a learned linear layer: $\hat{r}_{i,p} = W_{\text{ray}} r_{i,p}$ [S1].
    *   Compute per-view camera code $e_i$ from absolute camera center $o_i$ and intrinsics $\kappa_i$ using Fourier features and MLP [S1].
    *   Add per-view code to patches: $u_{i,p}^{\text{cam}} = \hat{r}_{i,p} + e_i$ [S1].
    *   Concatenate to form input context: $u_{i,p} = [u_{i,p}^{\text{cam}} ; u_{i,p}^{\text{rgb}}]$ [S1].
2.  **Iterative Refinement:** Initialize $M$ latent tokens [S1]. For each of $B=4$ encoder blocks $j \in \{0, \dots, B-1\}$:
    *   Project latent tokens into geometry and appearance streams: $f_{\text{geo}}^{(0)}, f_{\text{app}}^{(0)} = \text{Proj}_{\text{geo}}(l), \text{Proj}_{\text{app}}(l)$ [S1].
    *   For each branch $i \in \{\text{geo}, \text{app}\}$, apply cross-attention between input patches $x$ (the collection of $u_{i,p}$) and stream features, followed by $L=2$ self-attention blocks:
        $$f_{i}^{(j+1)} = \text{SelfAtt}_{i}\left (\text{CrossAtt}_{i}(x, f_{i}^{(j)})\right )$$ [S1].
    *   Fuse streams using a 2-layer mixer MLP to update latent tokens for the next block:
        $$l_{\text{geo}}^{(j+1)}, l_{\text{app}}^{(j+1)} = \text{MLP}(\text{Concat}(f_{\text{geo}}^{(j+1)}, f_{\text{app}}^{(j+1)}))$$ [S1].

**Decoding and Candidate Prediction:**
1.  Project final latent tokens to decoder features: $G_{\text{geo}} = \text{Proj}_{\text{geo}}^{\text{dec}}(l_{\text{geo}}^{(B)})$, $G_{\text{app}} = \text{Proj}_{\text{app}}^{\text{dec}}(l_{\text{app}}^{(B)})$ [S1].
2.  For each latent token $p$, predict 16 candidates for geometry and appearance attributes [S1]:
    *   Geometry: $\mathbf{X}_p \in \mathbb{R}^{16 \times 3}$ (means), $\mathbf{S}_p \in \mathbb{R}^{16 \times 3}$ (scales), $\mathbf{R}_p \in \mathbb{R}^{16 \times 6}$ (rotations), $\mathbf{O}_p \in \mathbb{R}^{16 \times 1}$ (opacity logits), $\boldsymbol{\ell}_p \in \mathbb{R}^{16 \times 1}$ (importance scores) [S1].
    *   Appearance: $\mathbf{C}_p \in \mathbb{R}^{16 \times (3D_{\text{SH}})}$ (SH coefficients), where $D_{\text{SH}} = 16$ for SH degree 3 [S1].

**Coarse-to-Fine Capacity Curriculum:**
1.  **Stage Parameter:** Training proceeds through stages $s \in \{0, 1, 2, 3, 4\}$ [S1].
2.  **Grouping:** At stage $s$, partition the 16 candidates into $G = 2^s$ groups of size $b_s = 16/G$ [S1].
3.  **Merging:** For each group $g$ and latent token $p$, compute importance weights $\pi_k$ (denoted $w_{p,g,i}$ in sources) using temperature-scaled softmax on the gate logits $\ell_{p,g,i}$:
    $$w_{p,g,i} = \frac{\exp (\ell _{p,g,i}/\tau )}{\sum _{j=1}^{b_s}\exp (\ell _{p,g,j}/\tau )}$$ [S1].
4.  **Aggregation:** Merge candidates into a single Gaussian $\bar{g}$ using weighted aggregation of attributes $\mathbf{z}$:
    $$\bar{\mathbf{z}}_{p,g} = \sum _{i=1}^{b_s} w_{p,g,i}\,\mathbf{z}_{p,g,i}$$ [S1].
5.  **Curriculum Schedule:** Start with $G=1$ (all 16 candidates merged into 1 Gaussian) [S1]. Incrementally increase capacity to $G \in \{2, 4, 8\}$ [S1]. The final model uses $G=8$ [S1].
6.  **Final Count:** With $M=2048$ tokens and $G=8$, the total number of Gaussians is $N = 2048 \times 8 = 16,384$ [S1].

**Gaussian Parameterization:**
*   **Means:** Initialized with a fixed forward offset of 1.5 [S1].
*   **Scales:** Predicted in log space as an offset from -2 [S1].
*   **Opacity:** Predicted in logit space as an offset from -5 [S1].
*   **Rotations:** Use continuous 6D parameterization as residual offsets from a static rotation [S1].

**Rendering:**
1.  Project 3D Gaussians to 2D image plane.
2.  Accumulate color via front-to-back alpha blending:
    $$C = \sum _{i=1}^{M} c_i \alpha '_i \prod _{j=1}^{i-1} (1 - \alpha '_j)$$ [S1].
    where $\alpha '_i$ is the product of base opacity $\alpha_i$ and projected 2D Gaussian density [S1].

**Training Objectives:**
*   **Rendering Loss:** $\mathcal{L}_{\text{ren}} = \|I_t - \hat{I}_t\|_2^2 + \lambda_{\text{perc}}\mathcal{L}_{\text{perc}}(I_t, \hat{I}_t)$ [S1].
*   **Self-Supervised Consistency Loss:** Partition views into $\mathcal{I}_a, \mathcal{I}_b$ [S1]. Minimize distance between rendered opacity $O$ and depth $D$ maps with stop-gradient (sg):
    $$\mathcal{L}_{\text{con}} = \|O(\mathcal{I}_a) - \text{sg}(O(\mathcal{I}_b))\|_2^2 + \|D(\mathcal{I}_a) - \text{sg}(D(\mathcal{I}_b))\|_2^2$$ [S1].
*   **Regularization Loss:** $\mathcal{L}_{\text{reg}} = \lambda_{\text{thr}}\mathcal{L}_{\text{thr}} + \lambda_{\text{fru}}\mathcal{L}_{\text{fru}}$, consisting of soft thresholding on features and a frustum constraint [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class GlobalSplat:
    def __init__(self, M=2048, d=512, B=4, L=2, K_s=16, G_final=8, SH_degree=3):
        self.M = M
        self.d = d
        self.B = B
        self.L = L
        self.K_s = K_s
        self.G_final = G_final
        self.D_SH = (SH_degree + 1) ** 2  # 16

        # Learnable latent tokens and register tokens [S1]
        self.latent_tokens = nn.Parameter(torch.randn(M, d))

        # Encoder projections [S1]
        self.proj_geo = nn.Linear(d, d)
        self.proj_app = nn.Linear(d, d)

        # Mixer MLP [S1]
        self.mixer_mlp = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

        # Decoder projections [S1]
        self.proj_dec_geo = nn.Linear(d, d)
        self.proj_dec_app = nn.Linear(d, d)

        # Candidate prediction heads [S1]
        # Geometry: X(16x3), S(16x3), R(16x6), O(16x1), l(16x1) -> total 16*14
        self.geo_head = nn.Linear(d, 16 * 14)
        # Appearance: C(16x(3*D_SH)) -> total 16*48
        self.app_head = nn.Linear(d, 16 * (3 * self.D_SH))

        # Ray projection [S1]
        self.W_ray = nn.Linear(6, 256)

    def normalize_scene(self, poses, intrinsics):
        # poses: [C, 4, 4], intrinsics: [C, 3, 3]
        centers = poses[:, :3, 3]  # [C, 3]
        o_avg = centers.mean(dim=0)  # [3]
        # Average viewing direction [G]
        view_dirs = -poses[:, :3, 2]
        avg_view_dir = view_dirs.mean(dim=0)
        avg_view_dir = avg_view_dir / (torch.norm(avg_view_dir) + 1e-8)
        # Construct T_avg [G]
        T_avg = torch.eye(4)
        T_avg[:3, 3] = o_avg
        # Re-orthonormalize axes [G]
        z = avg_view_dir
        x = torch.cross(torch.tensor([0, 0, 1]), z)
        if torch.norm(x) < 1e-8: x = torch.tensor([1, 0, 0])
        x = x / torch.norm(x)
        y = torch.cross(z, x)
        T_avg[:3, :3] = torch.stack([x, y, z], dim=1)
        T_avg_inv = torch.inverse(T_avg)
        # Transform poses [S1]
        T_hat = T_avg_inv @ poses  # [C, 4, 4]
        o_hat = T_hat[:, :3, 3]  # [C, 3]
        # Scale normalization [S1]
        dists = torch.norm(o_hat.unsqueeze(1) - o_hat.unsqueeze(0), dim=2)  # [C, C]
        s = dists.max()
        o_scaled = o_hat / s
        # Update intrinsics for scale [G]
        intrinsics_scaled = intrinsics / s
        return o_scaled, intrinsics_scaled

    def preprocess_image(self, img):
        # img: [C, 3, H, W]
        # Resize to height 256 preserving aspect ratio [S1]
        h, w = img.shape[2], img.shape[3]
        scale = 256.0 / h
        new_w = int(round(w * scale / 8) * 8)
        img = F.interpolate(img, size=(256, new_w), mode='bilinear', align_corners=False)
        # Centered square crop to 256x256 [S1]
        img = img[:, :, :256, :256]
        return img

    def extract_patch_features(self, img, poses, intrinsics):
        # Patchify into 8x8 [S1]
        patches = F.unfold(img, kernel_size=8, stride=8)  # [C, 3*64, num_patches]
        patches = patches.permute(0, 2, 1).reshape(-1, 8, 8, 3)  # [C*num_patches, 8, 8, 3]
        u_rgb = patches.flatten(2).permute(0, 2, 1) # [C, N, 192]

        # Compute Plucker rays per patch [S1]
        # Simplified: assume ray features r are computed per patch
        # Map rays [S1]
        r_hat = self.W_ray(r)  # [C, N, 256]
        # Per-view camera code [S1]
        # e_i from center and intrinsics [G]
        e = torch.zeros(img.shape[0], 256)
        # Concatenate [S1]
        u_cam = r_hat + e.unsqueeze(1)
        u = torch.cat([u_cam, u_rgb], dim=-1)  # [C, N, 512]
        return u

    def encode(self, input_context):
        # input_context: [C, N, 512]
        l = self.latent_tokens.unsqueeze(0).expand(input_context.shape[0], -1, -1) # [C, M, d]
        for j in range(self.B):
            f_geo = self.proj_geo(l)
            f_app = self.proj_app(l)
            # Cross attention [S1]
            f_geo, _ = self.cross_attn_geo(f_geo, input_context, input_context)
            f_app, _ = self.cross_attn_app(f_app, input_context, input_context)
            # Self attention L times [S1]
            for k in range(self.L):
                f_geo, _ = self.self_attn_geo[k](f_geo, f_geo, f_geo)
                f_app, _ = self.self_attn_app[k](f_app, f_app, f_app)
            # Fuse [S1]
            fused = torch.cat([f_geo, f_app], dim=-1)
            l = self.mixer_mlp(fused)
        return l

    def decode(self, latent_tokens):
        # latent_tokens: [C, M, d]
        l_geo = self.proj_dec_geo(latent_tokens)
        l_app = self.proj_dec_app(latent_tokens)
        geo_preds = self.geo_head(l_geo).reshape(-1, self.M, self.K_s, 14) # [C, M, 16, 14]
        app_preds = self.app_head(l_app).reshape(-1, self.M, self.K_s, 3 * self.D_SH) # [C, M, 16, 48]
        return geo_preds, app_preds

    def merge_candidates(self, geo_preds, app_preds, stage):
        G = 2 ** stage
        b_s = self.K_s // G
        # Reshape to [C, M, G, b_s, features]
        geo_preds = geo_preds.reshape(-1, self.M, G, b_s, 14)
        app_preds = app_preds.reshape(-1, self.M, G, b_s, 3 * self.D_SH)
        # Gate logits are the last 1 dimension of geo_preds [S1]
        logits = geo_preds[..., -1:]  # [C, M, G, b_s, 1]
        # Softmax weights [S1]
        weights = F.softmax(logits / 0.1, dim=-2)  # tau=0.1 [G]
        # Weighted aggregation [S1]
        geo_merged = (geo_preds[..., :-1] * weights).sum(dim=-2)
        app_merged = (app_preds * weights.expand_as(app_preds)).sum(dim=-2)
        return geo_merged, app_merged

    def forward(self, img, poses, intrinsics, stage):
        img = self.preprocess_image(img)
        o_scaled, k_scaled = self.normalize_scene(poses, intrinsics)
        input_context = self.extract_patch_features(img, poses, k_scaled)
        latent_tokens = self.encode(input_context)
        geo_preds, app_preds = self.decode(latent_tokens)
        geo_merged, app_merged = self.merge_candidates(geo_preds, app_preds, stage)
        return geo_merged, app_merged
```
## Operating characteristics
*   **Time Complexity:** Inference is a single forward pass through the encoder-decoder network [S1]. On RealEstate10K with 24 input views, inference time is <78 ms [S1].
*   **Memory Complexity:** Peak GPU memory usage is 1.79 GB on RealEstate10K with 24 views [S1]. Disk size is 4 MB [S1].
*   **Scalability:** The number of Gaussians is fixed at 16K (range 2K-32K) regardless of the number of input views, making it highly scalable to large-context settings (16-36 views) without representation bloat [S1].
*   **Strengths:** Ultra-low GPU memory, minimal disk size, extremely fast inference, and strong quality-efficiency trade-off in large-context settings compared to dense baselines [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** When computational efficiency, low memory footprint, and fast inference are critical, especially for large-context novel view synthesis with many input views [S1].
*   **When not to use:** Not given in the sources.
## Background
GlobalSplat was introduced by R. Itkin et al. in 2025 [S1]. It addresses the limitation of current feed-forward 3DGS pipelines where primitives are formed in dense view-aligned spaces and aligned globally afterward, leading to representation bloat and fragile global consistency as more input views are added [S1]. It builds on the principles of feed-forward and generalizable prediction [15832-feed-forward-and-generalizable-prediction.md] and latent space representation [19901-latent-space-representation.md] [G]. It is compared against baselines like C3G, which uses full self-attention and single-Gaussian decoding [S1].
## Sources
[S1] GlobalSplat: Efficient Feed-Forward 3D Gaussian Splatting via Global Scene Tokens, https://doi.org/10.1007/978-3-032-37595-7_10, fetched 2026-10-29
