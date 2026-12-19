# GlobalSplat


## Overview
GlobalSplat is a feed-forward 3D Gaussian Splatting framework that aligns multi-view inputs into a fixed set of global latent scene tokens before decoding explicit 3D geometry, preventing representation bloat and ensuring global consistency [S1]. Unlike dense pipelines that form view-aligned primitives and aggregate them globally, GlobalSplat learns a compact, scene-centric latent representation that resolves cross-view correspondences before decoding, allowing it to maintain a strict, view-invariant budget of Gaussians regardless of input view count [S1]. It sets itself apart from siblings like [CodecSplat](18143-codecsplat.md) and [latentSplat](18652-latentsplat.md) by using an iterative, disentangled dual-branch attention architecture and a coarse-to-fine capacity curriculum to achieve a superior quality-efficiency trade-off in large-context settings [S1].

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
    *   *Note: The sources describe the fusion updating the latent tokens for the subsequent block [S1].*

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

class GlobalSplat:
    def __init__(self, M=2048, d=512, B=4, L=2, K_s=16, G_final=8):
        self.M = M
        self.d = d
        self.B = B
        self.L = L
        self.K_s = K_s
        self.G_final = G_final
        
        # Learnable latent tokens
        self.latent_tokens = nn.Parameter(torch.randn(M, d))
        
        # Encoder components
        self.proj_geo = nn.Linear(d, d)
        self.proj_app = nn.Linear(d, d)
        self.cross_attn_geo = CrossAttention(dim=d)
        self.cross_attn_app = CrossAttention(dim=d)
        self.self_attn_geo = nn.ModuleList([SelfAttention(dim=d) for _ in range(L)])
        self.self_attn_app = nn.ModuleList([SelfAttention(dim=d) for _ in range(L)])
        self.mixer_mlp = nn.Sequential(
            nn.Linear(2 * d, 2 * d),
            nn.ReLU(),
            nn.Linear(2 * d, d)
        )
        
        # Decoder components
        self.proj_dec_geo = nn.Linear(d, d)
        self.proj_dec_app = nn.Linear(d, d)
        self.geo_decoder = nn.Linear(d, 16 * (3 + 3 + 6 + 1 + 1)) # X, S, R, O, l
        self.app_decoder = nn.Linear(d, 16 * (3 * 16)) # C (SH degree 3 -> 16 coeffs per channel)
        
        # Ray projection
        self.W_ray = nn.Linear(6, 256) # Assuming Plucker rays are 6D
        
    def normalize_scene(self, poses, intrinsics):
        # Compute canonical frame
        centers = poses[:, :3, 3]
        o_avg = centers.mean(dim=0)
        # Axes from average viewing direction (simplified)
        # T_avg is constructed from o_avg and averaged axes
        # For implementation, assume T_avg is computed and inverse is available
        T_avg_inv = None # Sources do not specify exact implementation details for this step.
        T_hat = T_avg_inv @ poses # Homogeneous transformation
        
        # Scale normalization
        o_hat = T_hat[:, :3, 3]
        s = torch.norm(o_hat.unsqueeze(1) - o_hat.unsqueeze(0), dim=2).max()
        o_scaled = o_hat / s
        return o_scaled, intrinsics # Return normalized camera params

    def preprocess_image(self, img):
        # Resize to height 256, round width to multiple of 8, crop to 256x256
        # Update intrinsics accordingly
        pass # Sources do not specify exact implementation details for this step.

    def extract_patch_features(self, img, poses, intrinsics):
        # Patchify image into 8x8 patches
        # Compute Plucker rays for each pixel/patch
        # Map rays: r_hat = W_ray * r
        # Compute per-view code e_i from center and intrinsics
        # Concatenate: u = [r_hat + e_i; rgb_patch]
        pass # Sources do not specify exact implementation details for this step.

    def encode(self, input_context):
        # input_context: list of tensors for each view, shape [num_patches, d_input]
        # Initialize latent tokens
        l = self.latent_tokens.clone()
        
        for j in range(self.B):
            # Project to streams
            f_geo = self.proj_geo(l)
            f_app = self.proj_app(l)
            
            # Cross Attention with input patches
            # Note: input_context contains all patches from all views
            f_geo = self.cross_attn_geo(query=f_geo, key=input_context, value=input_context)
            f_app = self.cross_attn_app(query=f_app, key=input_context, value=input_context)
            
            # Self Attention blocks
            for k in range(self.L):
                f_geo = self.self_attn_geo[k](f_geo)
                f_app = self.self_attn_app[k](f_app)
            
            # Fuse and update latent tokens
            fused = torch.cat([f_geo, f_app], dim=-1)
            l = self.mixer_mlp(fused)
            
        return l

    def decode(self, latent_tokens):
        # Project to decoder features
        l_geo = self.proj_dec_geo(latent_tokens)
        l_app = self.proj_dec_app(latent_tokens)
        
        # Predict candidates
        # Geometry: X, S, R, O, l
        geo_preds = self.geo_decoder(l_geo) # [M, 16 * 14]
        # Appearance: C
        app_preds = self.app_decoder(l_app) # [M, 16 * 48]
        
        return geo_preds, app_preds

    def merge_candidates(self, geo_preds, app_preds, stage):
        # Stage s determines G = 2^s
        G = 2 ** stage
        b_s = self.K_s // G
        
        # Reshape to [M, G, b_s, features]
        # ... implementation of reshaping and grouping ...
        pass # Sources do not specify exact implementation details for this step.
        
        # Compute weights using gate logits (last 16 values of geo_preds for importance)
        # ... softmax with temperature ...
        pass # Sources do not specify exact implementation details for this step.
        
        # Weighted aggregation
        # ... return merged Gaussians ...
        pass # Sources do not specify exact implementation details for this step.

    def forward(self, input_views, stage):
        # 1. Normalize scene
        # 2. Preprocess images
        # 3. Extract features
        input_context = self.extract_patch_features(...)
        
        # 4. Encode
        latent_tokens = self.encode(input_context)
        
        # 5. Decode
        geo_preds, app_preds = self.decode(latent_tokens)
        
        # 6. Merge
        gaussians = self.merge_candidates(geo_preds, app_preds, stage)
        
        return gaussians

class CrossAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
    def forward(self, query, key, value):
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)
        attn = torch.softmax(q @ k.transpose(-2, -1) / (q.shape[-1]**0.5), dim=-1)
        return self.out_proj(attn @ v)

class SelfAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
    def forward(self, x):
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        attn = torch.softmax(q @ k.transpose(-2, -1) / (q.shape[-1]**0.5), dim=-1)
        return self.out_proj(attn @ v)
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
