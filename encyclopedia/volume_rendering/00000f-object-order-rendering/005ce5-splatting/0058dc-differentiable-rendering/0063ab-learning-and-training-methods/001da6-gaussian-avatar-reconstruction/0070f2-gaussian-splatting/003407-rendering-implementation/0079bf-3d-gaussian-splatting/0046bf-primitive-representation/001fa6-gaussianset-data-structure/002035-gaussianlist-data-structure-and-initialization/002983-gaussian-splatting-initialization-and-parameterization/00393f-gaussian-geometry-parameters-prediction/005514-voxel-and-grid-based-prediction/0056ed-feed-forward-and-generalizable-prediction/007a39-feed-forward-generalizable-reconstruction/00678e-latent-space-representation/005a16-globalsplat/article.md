# GlobalSplat

Also called: GlobalSplat: Efficient Feed-Forward 3D Gaussian Splatting via Global Scene Tokens

## Overview
GlobalSplat is a feed-forward 3D Gaussian Splatting framework that aligns multi-view inputs into a fixed set of global latent scene tokens before decoding explicit 3D geometry, preventing representation bloat and ensuring global consistency [S1]. Unlike sibling methods such as [CodecSplat](18143-codecsplat.md) and [latentSplat](18652-latentsplat.md) which may rely on dense view-aligned primitives or different compression strategies, GlobalSplat uses an iterative, disentangled dual-branch architecture and a coarse-to-fine capacity curriculum to achieve a superior quality-efficiency trade-off in large-context settings [S1]. It maintains a strict, view-invariant budget of Gaussians regardless of the number of input views, enabling ultra-low GPU memory usage and fast inference [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $C$ input views $\mathcal{I} = \{I_i\}_{i=1}^C$, where each view consists of an RGB image $I_i$, camera pose $T_i$, and intrinsics $\kappa_i$ [S1].
*   **Output:** A set of $N$ 3D Gaussians $\mathcal{G} = \{\mu_j, \Sigma_j, \alpha_j, c_j\}_{j=1}^N$, where $N$ is fixed (typically 16,384) [S1].

**Data Structures:**
1.  **Latent Tokens:** A fixed set of $M=2048$ learnable latent tokens $l_j \in \mathbb{R}^d$ with $d=512$, plus learnable register tokens [S1].
2.  **Patch Features:** Input images are processed into $8 \times 8$ patches [S1]. For $256 \times 256$ input, this yields $32 \times 32 = 1024$ patches per view [S1].
3.  **Gaussian Candidates:** Each latent token predicts $K_s=16$ candidates for geometry and appearance attributes [S1].
    *   Geometry: $\mathbf{X}_p \in \mathbb{R}^{16 \times 3}$ (means), $\mathbf{S}_p \in \mathbb{R}^{16 \times 3}$ (log-scales), $\mathbf{R}_p \in \mathbb{R}^{16 \times 6}$ (6D rotations), $\mathbf{O}_p \in \mathbb{R}^{16 \times 1}$ (opacity logits), $\boldsymbol{\ell}_p \in \mathbb{R}^{16 \times 1}$ (importance scores) [S1].
    *   Appearance: $\mathbf{C}_p \in \mathbb{R}^{16 \times (3 D_{\text{SH}})}$ (SH coefficients), where $D_{\text{SH}} = 16$ for SH degree 3 [S1].

**Preprocessing:**
1.  **Scene Normalization:**
    *   Compute canonical frame origin: $\bar{o} = \frac{1}{C} \sum_{i=1}^C o_i$ [S1].
    *   Compute axes by averaging camera viewing directions and re-orthonormalizing [S1]. Let $T_{\text{avg}}$ be the resulting average pose [S1].
    *   Align cameras: $\hat{T}_i = T_{\text{avg}}^{-1} T_i$ [S1].
    *   Compute scene scale: $s = \max_{a,b} \|\hat{o}_a - \hat{o}_b\|_2$ [S1].
    *   Scale translations: $\tilde{o}_i = \frac{\hat{o}_i}{s}$ [S1].
2.  **Image Preprocessing:**
    *   Resize image to height 256 preserving aspect ratio [S1].
    *   Round width to a multiple of patch size 8 [S1].
    *   Update intrinsics.
    *   Apply centered square crop.
    *   Final resize to $256 \times 256$ [S1].
3.  **Context Construction:**
    *   Extract patchified RGB tokens $u_{i,p}^{\text{rgb}}$ [S1].
    *   Compute dense Plücker-ray features and patchify to get $r_{i,p}$ [S1].
    *   Map rays: $\hat{r}_{i,p} = W_{\text{ray}} r_{i,p}$ [S1].
    *   Encode camera center $o_i$ with Fourier features $\text{PE}(o_i)$ and intrinsics $\kappa_i$ with MLP $\text{MLP}_K$ [S1].
    *   Compute per-view code: $e_i = W_{\text{proj}}([\text{MLP}_K(\phi(\kappa_i)); \text{PE}(o_i)])$ [S1].
    *   Add per-view code to patches: $u_{i,p}^{\text{cam}} = \hat{r}_{i,p} + e_i$ [S1].
    *   Concatenate: $u_{i,p} = [u_{i,p}^{\text{cam}} ; u_{i,p}^{\text{rgb}}]$ [S1].

**Encoding (Dual-Branch Iterative Attention):**
1.  Initialize latent tokens $l^{(0)}$ [S1].
2.  For each encoder block $b \in \{1, \dots, B\}$ where $B=4$:
    *   Project tokens to streams: $f_{\text{geo}}^{(b)}, f_{\text{app}}^{(b)} = \text{Proj}_{\text{geo}}(l^{(b)}), \text{Proj}_{\text{app}}(l^{(b)})$ [S1].
    *   For each stream $i \in \{\text{geo}, \text{app}\}$:
        *   Apply cross-attention with input patches $x$: $f'_{i} = \text{CrossAtt}_i(x, f_{i}^{(b)})$ [S1].
        *   Apply $L=2$ self-attention blocks: $f_{i}^{(b)} = \text{SelfAtt}_i(f'_{i})$ [S1].
    *   Fuse streams: $l^{(b)} = \text{MLP}(\text{Concat}(f_{\text{geo}}^{(b)}, f_{\text{app}}^{(b)}))$ [S1].

**Decoding and Merging:**
1.  Project final tokens to candidate attributes:
    *   $G_{\text{geo}} = \text{Proj}_{\text{geo}}^{\text{dec}}(l_{\text{geo}}^{(B)})$ [S1]
    *   $G_{\text{app}} = \text{Proj}_{\text{app}}^{\text{dec}}(l_{\text{app}}^{(B)})$ [S1].
2.  **Coarse-to-Fine Curriculum:**
    *   Training stage $s \in \{0, 1, 2, 3, 4\}$ [S1]. Final model uses $s=3$ [S1].
    *   Number of Gaussians per token: $G = 2^s$ [S1].
    *   Group size: $b_s = 16/G$.
    *   Partition 16 candidates into $G$ groups [S1].
    *   Compute weights using gate logits $\ell_{p,g,i}$ and temperature $\tau$:
        $$ w_{p,g,i} = \frac{\exp(\ell_{p,g,i}/\tau)}{\sum_{j=1}^{b_s} \exp(\ell_{p,g,j}/\tau)} $$
    *   Merge attributes for group $g$:
        $$ \bar{\mathbf{z}}_{p,g} = \sum_{i=1}^{b_s} w_{p,g,i} \mathbf{z}_{p,g,i} $$
    *   The temperature $\tau$ is a hyperparameter [S1].
3.  **Gaussian Parameterization:**
    *   Means $\mu$: Initialized with fixed forward offset of 1.5 [S1].
    *   Scales $s$: Predicted in log space as offset from -2 [S1].
    *   Opacity $\alpha$: Predicted in logit space as offset from -5 [S1].
    *   Rotations $q$: Continuous 6D parameterization as residual offsets from static rotation [S1].
    *   Colors $c$: View-dependent color coefficients modeled via Spherical Harmonics (SH) degree 3, predicted as $\mathbf{C}_p \in \mathbb{R}^{16 \times (3 D_{\text{SH}})}$ [S1].

**Rendering:**
1.  Project 3D Gaussians to 2D image plane.
2.  Sort Gaussians by depth along the ray.
3.  Accumulate color via alpha blending:
    $$ C = \sum_{i=1}^{M} c_i \alpha'_i \prod_{j=1}^{i-1} (1 - \alpha'_j) $$
    where $\alpha'_i$ is the product of base opacity $\alpha_i$ and projected 2D Gaussian density [S1].

**Training Losses:**
1.  **Rendering Loss:** $\mathcal{L}_{\text{ren}} = \|I_t - \hat{I}_t\|_2^2 + \lambda_{\text{perc}}\mathcal{L}_{\text{perc}}(I_t, \hat{I}_t)$ [S1].
2.  **Self-Supervised Consistency:** Partition views into $\mathcal{I}_a, \mathcal{I}_b$.
    $$ \mathcal{L}_{\text{con}} = \|O(\mathcal{I}_a) - \text{sg}(O(\mathcal{I}_b))\|_2^2 + \|D(\mathcal{I}_a) - \text{sg}(D(\mathcal{I}_b))\|_2^2 $$
    where $O, D$ are rendered opacity and depth maps, $\text{sg}$ is stop-gradient [S1].
3.  **Regularization:** $\mathcal{L}_{\text{reg}} = \lambda_{\text{thr}}\mathcal{L}_{\text{thr}} + \lambda_{\text{fru}}\mathcal{L}_{\text{fru}}$ (soft thresholding and frustum constraint) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def fourier_encoding(x, num_freqs=64, start_freq=0, end_freq=None):
    if end_freq is None:
        end_freq = start_freq + num_freqs
    freq_bands = torch.linspace(start_freq, end_freq, num_freqs, device=x.device).view(1, -1)
    x = x.unsqueeze(-1) * freq_bands * torch.pi
    return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)

def compute_average_pose(centers, view_dirs):
    o_avg = centers.mean(dim=0)
    avg_dir = view_dirs.mean(dim=0)
    avg_dir = avg_dir / (avg_dir.norm() + 1e-8)
    up = torch.tensor([0.0, 0.0, 1.0], device=centers.device)
    if torch.abs(torch.dot(avg_dir, up)) > 0.999:
        up = torch.tensor([1.0, 0.0, 0.0], device=centers.device)
    x_axis = torch.cross(avg_dir, up)
    x_axis = x_axis / (x_axis.norm() + 1e-8)
    y_axis = torch.cross(x_axis, avg_dir)
    R = torch.stack([x_axis, y_axis, avg_dir], dim=1)
    T_avg = torch.eye(4, device=centers.device)
    T_avg[:3, :3] = R
    T_avg[:3, 3] = o_avg
    return T_avg

def compute_plucker_rays(poses, intrinsics, patch_centers_2d):
    C, N, _ = patch_centers_2d.shape
    K_inv = intrinsics.inverse().unsqueeze(1)
    dirs_cam = K_inv @ patch_centers_2d.unsqueeze(-1)
    dirs_cam = dirs_cam.squeeze(1)
    dirs_cam = dirs_cam / (dirs_cam.norm(dim=-1, keepdim=True) + 1e-8)
    R_w2c = poses[:, :3, :3]
    dirs_world = torch.bmm(dirs_cam, R_w2c.transpose(1, 2))
    origins = poses[:, :3, 3].unsqueeze(1).expand(-1, N, -1)
    moments = torch.cross(origins, dirs_world)
    return torch.cat([dirs_world, moments], dim=-1)

class GlobalSplat:
    def __init__(self, num_tokens=2048, token_dim=512, num_candidates=16, 
                 num_encoder_blocks=4, self_attn_depth=2, sh_degree=3):
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.num_candidates = num_candidates
        self.num_encoder_blocks = num_encoder_blocks
        self.sh_degree = sh_degree
        self.D_SH = (sh_degree + 1) ** 2
        
        self.latents = nn.Parameter(torch.randn(num_tokens, token_dim))
        
        self.proj_geo = nn.Linear(token_dim, token_dim)
        self.proj_app = nn.Linear(token_dim, token_dim)
        self.encoder_blocks = nn.ModuleList([
            DualBranchBlock(token_dim, num_candidates, self_attn_depth) 
            for _ in range(num_encoder_blocks)
        ])
        
        self.dec_geo = nn.Linear(token_dim, num_candidates * (3 + 3 + 6 + 1 + 1))
        self.dec_app = nn.Linear(token_dim, num_candidates * (3 * self.D_SH))
        
        self.W_ray = nn.Linear(6, 256)
        
        self.MLP_K = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128))
        self.W_proj = nn.Linear(128 + 128, 256)
        
        self.temperature = 0.01

    def normalize_scene(self, poses, intrinsics):
        C = poses.shape[0]
        centers = poses[:, :3, 3]
        view_dirs = -poses[:, :3, 2]
        T_avg = compute_average_pose(centers, view_dirs)
        T_inv = T_avg.inverse()
        T_hat = torch.bmm(T_inv.unsqueeze(0).expand(C, -1, -1), poses)
        o_hat = T_hat[:, :3, 3]
        s = torch.norm(o_hat.unsqueeze(1) - o_hat.unsqueeze(0), dim=2).max()
        o_scaled = o_hat / s
        T_aligned = T_hat.clone()
        T_aligned[:, :3, 3] = o_scaled
        return T_aligned, intrinsics

    def preprocess_image(self, images):
        return F.interpolate(images, size=(256, 256), mode='bilinear', align_corners=False)

    def extract_context(self, images, poses, intrinsics):
        C, _, H, W = images.shape
        patches = F.unfold(images, kernel_size=8, stride=8)
        u_rgb = patches.permute(0, 2, 1).reshape(C, -1, 3*64)
        
        patch_centers_2d = torch.zeros(C, 1024, 2, device=images.device)
        r_patches = compute_plucker_rays(poses, intrinsics, patch_centers_2d)
        
        r_hat = self.W_ray(r_patches)
        
        centers = poses[:, :3, 3]
        pe_centers = fourier_encoding(centers, num_freqs=64)
        K_flat = intrinsics.reshape(-1, 9)
        K_enc = self.MLP_K(K_flat)
        
        e = self.W_proj(torch.cat([K_enc, pe_centers], dim=1))
        e = e.unsqueeze(1).expand(-1, 1024, -1)
        
        u_cam = r_hat + e
        u = torch.cat([u_cam, u_rgb.float()], dim=-1)
        return u

    def forward(self, images, poses, intrinsics, stage=3):
        T_aligned, _ = self.normalize_scene(poses, intrinsics)
        images_proc = self.preprocess_image(images)
        x = self.extract_context(images_proc, T_aligned, intrinsics)
        
        l = self.latents
        for block in self.encoder_blocks:
            l = block(x, l)
            
        geo_feat = self.dec_geo(l)
        app_feat = self.dec_app(l)
        
        geo_feat = geo_feat.view(self.num_tokens, self.num_candidates, -1)
        app_feat = app_feat.view(self.num_tokens, self.num_candidates, -1)
        
        X = geo_feat[:, :, :3]
        S = geo_feat[:, :, 3:6]
        R = geo_feat[:, :, 6:12]
        O = geo_feat[:, :, 12:13]
        L_gate = geo_feat[:, :, 13:14]
        
        C = app_feat
        
        G = 2 ** stage
        b_s = self.num_candidates // G
        
        final_X = []
        final_S = []
        final_R = []
        final_O = []
        final_C = []
        
        for p in range(self.num_tokens):
            for g in range(G):
                start_idx = g * b_s
                end_idx = (g + 1) * b_s
                
                c_X = X[p, start_idx:end_idx]
                c_S = S[p, start_idx:end_idx]
                c_R = R[p, start_idx:end_idx]
                c_O = O[p, start_idx:end_idx]
                c_C = C[p, start_idx:end_idx]
                c_L = L_gate[p, start_idx:end_idx]
                
                weights = F.softmax(c_L / self.temperature, dim=0)
                
                m_X = torch.sum(weights.unsqueeze(-1) * c_X, dim=0)
                m_S = torch.sum(weights.unsqueeze(-1) * c_S, dim=0)
                m_R = torch.sum(weights.unsqueeze(-1) * c_R, dim=0)
                m_O = torch.sum(weights.unsqueeze(-1) * c_O, dim=0)
                m_C = torch.sum(weights.unsqueeze(-1) * c_C, dim=0)
                
                final_X.append(m_X)
                final_S.append(m_S)
                final_R.append(m_R)
                final_O.append(m_O)
                final_C.append(m_C)
                
        final_X = torch.stack(final_X, dim=0)
        final_S = torch.stack(final_S, dim=0)
        final_R = torch.stack(final_R, dim=0)
        final_O = torch.stack(final_O, dim=0)
        final_C = torch.stack(final_C, dim=0)
        
        final_X = final_X + 1.5
        final_S = final_S - 2.0
        final_O = final_O - 5.0
        
        scales = torch.exp(final_S)
        opacities = torch.sigmoid(final_O)
        
        return {
            'means': final_X,
            'scales': scales,
            'rotations': final_R,
            'opacities': opacities,
            'colors': final_C
        }

class DualBranchBlock(nn.Module):
    def __init__(self, dim, num_candidates, self_attn_depth):
        super().__init__()
        self.cross_geo = CrossAttention(dim, num_candidates)
        self.cross_app = CrossAttention(dim, num_candidates)
        self.self_geo = nn.ModuleList([SelfAttentionBlock(dim) for _ in range(self_attn_depth)])
        self.self_app = nn.ModuleList([SelfAttentionBlock(dim) for _ in range(self_attn_depth)])
        self.mixer = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        
    def forward(self, x, l):
        f_geo = self.cross_geo.proj(l)
        f_app = self.cross_app.proj(l)
        
        f_geo = self.cross_geo(x, f_geo)
        f_app = self.cross_app(x, f_app)
        
        for sa in self.self_geo:
            f_geo = sa(f_geo)
        for sa in self.self_app:
            f_app = sa(f_app)
            
        l_new = self.mixer(torch.cat([f_geo, f_app], dim=-1))
        return l_new

class CrossAttention(nn.Module):
    def __init__(self, dim, num_patches):
        super().__init__()
        self.num_patches = num_patches
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
    def forward(self, x, l):
        B, N, D = x.shape
        M = l.shape[1]
        
        Q = self.q_proj(l).view(B, M, -1)
        K = self.k_proj(x).view(B, N, -1)
        V = self.v_proj(x).view(B, N, -1)
        
        scores = torch.matmul(Q, K.transpose(-2, 1)) / (D ** 0.5)
        attn = F.softmax(scores, dim=-1)
        
        out = torch.matmul(attn, V)
        out = out.view(B, M, D)
        return self.out_proj(out)

class SelfAttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads=8, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim)
        )
        
    def forward(self, x):
        x = self.norm1(x + self.attn(x, x, x)[0])
        x = self.norm2(x + self.mlp(x))
        return x
```

## Operating characteristics
*   **Time Complexity:** Inference is a single forward pass through the encoder-decoder network. On RealEstate10K with 24 input views, inference time is <78 ms [S1].
*   **Memory Complexity:** Peak GPU memory is 1.79 GB for 24 views on RealEstate10K [S1]. The representation size is fixed at 16K Gaussians, occupying ~4 MB on disk [S1].
*   **Performance:** On RealEstate10K with 12 views, GlobalSplat16K achieves PSNR 28.57, SSIM 0.885, LPIPS 0.138 [S1]. With 24 views, it achieves 28.5 PSNR [S1].
*   **Strengths:** Compact representation (16K Gaussians) regardless of input view count; fast inference; low memory footprint; global consistency via latent tokens.
*   **Limitations:** Fixed number of Gaussians may limit detail in very complex scenes compared to dense methods; requires careful tuning of the coarse-to-fine curriculum.
*   **When to use:** When computational resources (GPU memory, inference time) are constrained, or when a fixed-size asset is required.
*   **When not to use:** When maximum possible geometric detail is required and memory/time are not constraints, or when input views are very few (e.g., <4) where global context is insufficient.

## Background
GlobalSplat was introduced by R. Itkin et al. in 2025 [S1]. It addresses the limitation of current feed-forward 3DGS pipelines where primitives are formed in dense view-aligned spaces, leading to representation bloat and fragile global consistency as more views are added [S1]. It builds on the principle of "align first, decode later" [S1]. The method is evaluated on RealEstate10K and ACID datasets [S1].

## Sources
[S1] GlobalSplat: Efficient Feed-Forward 3D Gaussian Splatting via Global Scene Tokens, https://doi.org/10.1007/978-3-032-37595-7_10, fetched 2026-10-29
