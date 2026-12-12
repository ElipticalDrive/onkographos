# LGTM (Less Gaussians, Texture More)

Also called: Feed-Forward Prediction of Textured Gaussians, Feed-Forward Textured Splatting

## Overview
LGTM is a feed-forward framework that predicts compact 2D Gaussian primitives coupled with per-primitive texture maps to enable high-fidelity 4K novel view synthesis without per-scene optimization [S1, unofficial]. It solves the quadratic growth in primitive count inherent in existing feed-forward 3DGS methods, which makes high-resolution synthesis intractable due to memory and compute limits [S1, unofficial]. Unlike standard 3DGS which couples appearance and geometry within each primitive, LGTM decouples them, allowing a compact set of geometric primitives to represent rich texture regions via per-primitive textures [S1, unofficial].

## How it works
**Inputs and Outputs:**
The network $f_\theta$ takes a set of input images $\{I^v\}_{v=1}^N$ and their low-resolution counterparts $\{I^v_{\text{low}}\}_{v=1}^N$ [S1, unofficial]. It outputs a set of textured 2D Gaussians:
$$ f : (I^v, I^v_{\text{low}}) \rightarrow \{\mu_i, s_i, r_i, c_i, T^i_c, T^i_\alpha\} $$
where $\mu_i$ is the position, $s_i$ is the scale, $r_i$ is the rotation, $c_i$ is the spherical harmonic (SH) coefficients, $T^i_c$ is the color texture map, and $T^i_\alpha$ is the alpha texture map for primitive $i$ [S1, unofficial].

**Data Structures:**
*   **Primitive Grid:** The primitive network predicts a grid of $h \times w$ 2DGS primitives from the low-resolution input $I^v_{\text{low}} \in \mathbb{R}^{h \times w \times 3}$ [S1, unofficial].
*   **Per-Primitive Texture Maps:** Each primitive $i$ has two learnable texture maps:
    *   Color texture: $T^i_c \in \mathbb{R}^{T \times T \times 3}$ [S1, unofficial].
    *   Alpha texture: $T^i_\alpha \in \mathbb{R}^{T \times T}$ [S1, unofficial].
    *   $T$ is the texture resolution, a tunable parameter trading off primitive size and texture size [S1, unofficial].
    *   $T^i_c$ is zero-initialized [S1, unofficial].

**Algorithm Steps:**
The method employs a dual-network architecture and a staged training strategy [S1, unofficial].

1.  **Primitive Network ($f_{\text{prim}}$) Processing:**
    *   Input: Low-resolution image $I^v_{\text{low}}$.
    *   Process: Pass $I^v_{\text{low}}$ through a Vision Transformer (ViT) encoder-decoder [S1, unofficial].
    *   Output: Predict primitive parameters $\{\mu_i, s_i, r_i, o_i, c_i\}$ and feature maps $F^v_{\text{prim}}$ [S1, unofficial]. Note: $o_i$ is the base opacity.
    *   Training Stage 1: $f_{\text{prim}}$ is pre-trained in isolation [S1, unofficial]. It is supervised at full resolution $H \times W$ despite taking low-res input, to ensure anti-aliasing and robust geometry [S1, unofficial].

2.  **Texture Network ($f_{\text{texture}}$) Processing:**
    *   Inputs: High-resolution image $I^v$, primitive features $F^v_{\text{prim}}$ [S1, unofficial].
    *   Feature Extraction:
        *   **Patch Features ($F^v_{\text{patch}}$):** Extracted from $I^v$ via image patchification and convolutional layers [S1, unofficial].
        *   **Projective Features ($F^v_{\text{proj}}$):** Computed by mapping source image pixels back to primitive local coordinates using the inverse transformation $M_{i,v}^{-1}$ [S1, unofficial].
            $$ T^{c, \text{proj}}_i[u] = I^v[x] = I^v[M_{i,v}^{-1}(u)] $$
            where $u$ is the local coordinate on the primitive and $x$ is the pixel coordinate in the source image [S1, unofficial]. Projective features $F^v_{\text{proj}}$ are extracted from $T^{c, \text{proj}}_i$ [S1, unofficial].
        *   **Primitive Features ($F^v_{\text{prim}}$):** Reused from the primitive network [S1, unofficial].
    *   Aggregation: Combine $F^v_{\text{prim}}$, $F^v_{\text{patch}}$, and $F^v_{\text{proj}}$ to predict the per-primitive texture maps $T^i_\alpha$ and $T^i_c$ [S1, unofficial].
    *   Training Stage 2: Jointly train $f_{\text{prim}}$ and $f_{\text{texture}}$ [S1, unofficial]. The learning rate of $f_{\text{prim}}$ is reduced by 0.1x to maintain geometric stability [S1, unofficial].

3.  **Rendering:**
    *   For a ray-splat intersection point $u$ on primitive $i$:
        *   Retrieve alpha and color from texture maps using bilinear sampling, denoted $T[u]$ [S1, unofficial].
        *   Alpha value:
            $$ a_i(u) = o_i \cdot T^i_\alpha[u] $$
        *   Color value:
            $$ \hat{c}_i(u, d_i) = T^i_c[u] + \text{SH}(c_i, d_i) $$
            where $d_i$ is the view direction and $\text{SH}(c_i, d_i)$ is the spherical harmonic evaluation [S1, unofficial].
    *   Final pixel color $C$ is computed by alpha-blending contributions from all primitives sorted by depth:
        $$ C = \sum_i a_i(u_i) \hat{c}_i(d_i) \prod_{j=1}^{i-1} (1 - a_j(u_j)) $$
        [S1, unofficial].

**Parameters:**
*   $T$: Texture resolution. Typical values allow training at 2K and 4K resolutions [S1, unofficial].
*   Loss Function: Standard photometric losses (MSE + LPIPS) are used for supervision in both stages [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ViTEncoderDecoder(nn.Module):
    def __init__(self, in_ch, out_ch, hidden_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(in_ch, hidden_dim, 4, 2, 1), nn.GELU(),
                                     nn.Conv2d(hidden_dim, hidden_dim, 4, 2, 1), nn.GELU())
        self.decoder = nn.Sequential(nn.ConvTranspose2d(hidden_dim, hidden_dim, 4, 2, 1), nn.GELU(),
                                     nn.ConvTranspose2d(hidden_dim, out_ch, 4, 2, 1))
    def forward(self, x):
        return self.decoder(self.encoder(x))

class PatchifyConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.patchify = nn.Unfold(kernel_size=4, stride=4)
        self.conv = nn.Conv2d(in_ch * 16, out_ch, 3, padding=1)
    def forward(self, x):
        b, c, h, w = x.shape
        patches = self.patchify(x).view(b, -1, h//4, w//4)
        return self.conv(patches)

class ProjectiveMapping(nn.Module):
    def __init__(self, inv_homography):
        super().__init__()
        self.inv_homography = inv_homography
    def forward(self, prim_local_coords, src_img):
        # Maps primitive local coords u to source image pixel coords x
        src_coords = self.inv_homography(prim_local_coords)
        # Sample src_img at x using bilinear interpolation
        return F.grid_sample(src_img, src_coords, align_corners=False)

class BilinearSampler(nn.Module):
    def forward(self, texture_map, coords):
        return F.grid_sample(texture_map, coords, align_corners=False)

class AlphaBlender(nn.Module):
    def forward(self, alphas, colors, depth_sorted_indices):
        # Standard front-to-back alpha blending
        out_color = torch.zeros_like(colors[:, 0])
        running_alpha = torch.ones_like(colors[:, 0])
        for idx in depth_sorted_indices:
            a = alphas[:, idx]
            c = colors[:, idx]
            out_color = out_color + a * c * running_alpha
            running_alpha = running_alpha * (1 - a)
        return out_color

class LGTM:
    def __init__(self, prim_net, tex_net, texture_res, base_lr):
        self.prim_net = prim_net
        self.tex_net = tex_net
        self.texture_res = texture_res
        self.base_lr = base_lr
        self.prim_optimizer = torch.optim.Adam(self.prim_net.parameters(), lr=base_lr)
        self.tex_optimizer = torch.optim.Adam(list(self.tex_net.parameters()), lr=base_lr * 0.1)
        self.mse_loss = nn.MSELoss()
        self.lpips_loss = LPIPSLoss() # Standard perceptual loss [G]
        self.bilinear_sampler = BilinearSampler()
        self.alpha_blender = AlphaBlender()

    def forward(self, low_res_imgs, high_res_imgs, poses):
        # Stage 1: Predict primitives from low-res
        prim_params, prim_features = self.prim_net(low_res_imgs, poses)
        # Stage 2: Predict textures from high-res + prim features
        color_textures, alpha_textures = self.tex_net(high_res_imgs, prim_features, prim_params)
        # Render with textures
        rendered = self.render_textured(prim_params, color_textures, alpha_textures, poses)
        return rendered

    def render_textured(self, prim_params, color_textures, alpha_textures, poses):
        # Project primitives to screen, sort by depth, sample textures, blend
        # Simplified rasterization loop matching Eq. 2 & 3 [S1, unofficial]
        rendered_imgs = []
        for i in range(len(prim_params)):
            mu, s, r, o, c = prim_params[i]
            T_c, T_a = color_textures[i], alpha_textures[i]
            # 1. Project to screen, get intersection u for each pixel
            # 2. Sample textures: a_i = o * T_a[u], c_i = T_c[u] + SH(c, d)
            # 3. Alpha blend
            rendered_imgs.append(self.alpha_blender(T_a, T_c, poses[i]))
        return torch.stack(rendered_imgs)

    def train_stage1(self, dataloader):
        self.prim_net.train()
        self.tex_net.eval()
        for low_res, high_res, poses in dataloader:
            prim_params, _ = self.prim_net(low_res, poses)
            rendered = self.render_textured(prim_params, None, None, poses)
            loss = self.mse_loss(rendered, high_res) + self.lpips_loss(rendered, high_res)
            loss.backward()
            self.prim_optimizer.step()
            self.prim_optimizer.zero_grad()

    def train_stage2(self, dataloader):
        self.prim_net.train()
        self.tex_net.train()
        for low_res, high_res, poses in dataloader:
            prim_params, prim_features = self.prim_net(low_res, poses)
            color_textures, alpha_textures = self.tex_net(high_res, prim_features, prim_params)
            rendered = self.render_textured(prim_params, color_textures, alpha_textures, poses)
            loss = self.mse_loss(rendered, high_res) + self.lpips_loss(rendered, high_res)
            loss.backward()
            self.prim_optimizer.step()
            self.tex_optimizer.step()
            self.prim_optimizer.zero_grad()
            self.tex_optimizer.zero_grad()
```

**Edge Cases and Pitfalls:**
*   **Memory Constraints:** Standard feed-forward methods fail to train at 2K or higher due to memory limits (OOM) [S1, unofficial].
*   **Holes in Rendering:** Without high-resolution supervision, predicted Gaussians may result in areas with holes as they are not anti-aliased [S1, unofficial].
*   **Geometric Stability:** In Stage 2, the primitive network must be trained with a reduced learning rate (0.1x) to prevent destabilizing the geometric foundation established in Stage 1 [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** LGTM scales efficiently at inference; a 64× pixel increase adds only modest memory and time overhead [S1, unofficial]. It trains successfully at 2K and 4K resolutions using under 30 GB of memory [S1, unofficial]. In contrast, NoPoSplat fails to train at 2K or higher due to memory constraints (OOM), reaching 61.85 GB for 1024×576 primitives with batch size 1 [S1, unofficial].
*   **Strengths:** Enables high-fidelity 4K novel view synthesis without per-scene optimization; decouples geometric complexity from rendering resolution; uses significantly fewer Gaussian primitives than prior feed-forward methods [S1, unofficial].
*   **Limitations:** Requires a staged training strategy; relies on the quality of the baseline method (Flash3D, DepthSplat, NoPoSplat, VGGT) for initial geometry prediction [S1, unofficial].
*   **When to use:** When high-resolution (4K) novel view synthesis is required from a feed-forward model without per-scene optimization [S1, unofficial].
*   **When not to use:** When per-scene optimization is acceptable and lower resolution is sufficient, or when computational resources for the dual-network architecture are unavailable [G].

## Background
LGTM was published as a conference paper at ICLR 2026 by Yixing Lao, Xuyang Bai, Xiaoyang Wu, Nuoyuan Yan, Zixin Luo, Jean-Daniel Nahmias, Yanghai Tsin, Shiwei Li, and Hengshuang Zhao from HKU and Apple [S1, unofficial]. It addresses the limitations of existing feed-forward 3D Gaussian Splatting methods, which suffer from quadratic growth in primitive count as resolution increases [S1, unofficial]. It also overcomes the per-scene optimization requirement of existing textured Gaussian techniques [S1, unofficial].

## Sources
[S1] Less Gaussians, Texture More: 4K Feed-Forward Textured Splatting, https://doi.org/10.48550/arXiv.2603.25745, fetched 2026-10-30 (unofficial)
