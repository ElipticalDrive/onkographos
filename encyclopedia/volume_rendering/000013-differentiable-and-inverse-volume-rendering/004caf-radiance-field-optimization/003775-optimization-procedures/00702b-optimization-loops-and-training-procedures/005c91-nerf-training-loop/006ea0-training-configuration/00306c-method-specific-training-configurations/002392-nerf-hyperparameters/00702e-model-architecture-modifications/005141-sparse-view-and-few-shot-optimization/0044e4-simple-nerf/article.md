# Simple-NeRF

Also called: SimpleNeRF

## Overview
Simple-NeRF is a regularization method for sparse-input Neural Radiance Fields (NeRF) that mitigates overfitting, floaters, and shape-radiance ambiguity by employing two simpler augmented NeRF models to provide depth supervision to the main NeRF [S1, S2]. Unlike prior works that require pre-training on large datasets (e.g., PixelNeRF, IBRNet) or external depth models (e.g., DDP-NeRF, SCADE), SimpleNeRF obtains depth supervision through augmented models without pre-training [S1]. Its approach of using augmented models in tandem with the main radiance field model is closest to the Dual-Student architecture, but uses complementary abilities rather than identical replicas [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sparse set of $N$ input images $\{I_i\}$ and their corresponding camera poses. Sparse depth maps $\{D_i\}$ obtained from Structure from Motion (SfM) are used as initial labels [S2].
*   **Outputs:** A trained main NeRF model capable of rendering novel views and estimating depth. Augmented models are discarded after training [S1, S2].

**Data Structures:**
The architecture consists of four neural networks (MLPs), each comprising a coarse MLP ($N1$) and a fine MLP ($N2$) [S1, S2]:
1.  **Main Model:** $N1_m, N2_m$. Standard NeRF architecture [S2].
2.  **Smoothing (Points) Augmentation:** $N1_s, N2_s$ [S2].
3.  **Lambertian (Views) Augmentation:** $N1_l, N2_l$ [S2].

Each MLP predicts volume density $\sigma$ and latent features $h$ (coarse) or color $c$ (fine) [S1, S2]. The positional encoding function is $\gamma(x, d_1, d_2) = [\sin(2^{d_1}\pi x), \cos(2^{d_1}\pi x), \dots, \sin(2^{d_2-1}\pi x), \cos(2^{d_2-1}\pi x)]$; when $d_1=0$, $x$ is concatenated to the sine/cosine terms [S2].

**Parameters:**
*   $l_p$: Highest positional encoding frequency for position in the Main Model.
*   $l_v$: Highest positional encoding frequency for view direction in the Main Model.
*   $l_{ps}$: Reduced highest positional encoding frequency for position in the Smoothing Augmentation ($l_{ps} < l_p$) [S2].
*   $e_\tau$: Threshold for reprojection Mean Squared Error (MSE) to filter unreliable depth estimates. Value not explicitly given in sources [S1].
*   $k$: Size of the patch ($k \times k$) used for reprojection comparison. Value not explicitly given in sources [S1].

**Numbered Steps:**

1.  **Initialize Models:** Initialize Main Model ($N1_m, N2_m$), Smoothing Augmentation ($N1_s, N2_s$), and Lambertian Augmentation ($N1_l, N2_l$) [S2].
2.  **Sample Points:** For a pixel $q$ and viewing direction $v$, sample $N$ points $p_i$ along the ray using stratified sampling for the coarse network and dense sampling around the coarse depth for the fine network [S1, S2].
3.  **Forward Pass (Main Model):**
    *   Coarse: $\sigma_i^m, h_i^m = N1_m(\gamma(p_i, 0, l_p))$ [S2].
    *   Fine: $c_i^m = N2_m(h_i^m, \gamma(v, 0, l_v))$ [S2].
    *   Compute coarse depth $z_c$ and fine depth $z_f$ from volume rendering [S1, S2].
4.  **Forward Pass (Smoothing Augmentation):**
    *   Coarse: $\sigma_i^s, h_i^s = N1_s(\gamma(p_i, 0, l_{ps}))$ [S2].
    *   Fine: $c_i^s = N2_s(h_i^s, \gamma(p_i, l_{ps}, l_p), \gamma(v, 0, l_v))$. The remaining high-frequency positional encodings ($\gamma(p_i, l_{ps}, l_p)$) are concatenated to the input of the fine MLP along with the view direction [S2].
    *   Compute coarse depth $z_s$ [S2].
5.  **Forward Pass (Lambertian Augmentation):**
    *   Coarse: $\sigma_i^l, h_i^l = N1_l(\gamma(p_i, 0, l_p))$ [S2].
    *   Fine: $c_i^l = N2_l(h_i^l, \gamma(v, 0, 0))$. View-dependent radiance is disabled; color depends on position alone [S1, S2].
    *   Compute coarse depth $z_l$ [S1].
6.  **Compute Reliability Masks:**
    *   For each pixel $q$, reproject a $k \times k$ patch centered at $q$ using the estimated depths ($z_c$ for main, $z_a$ for augmented) onto the nearest training view [S1, S2].
    *   Compute MSE intensities $e_c$ (main) and $e_a$ (augmented) between the reprojected patches and the training image [S1, S2].
    *   Compute mask $m_a$ for the augmented model:
        $$
        m_a = \begin{cases} 
        1 & \text{if } (e_a \le e_c) \text{ and } (e_a \le e_\tau) \\
        -1 & \text{if } (e_c < e_a) \text{ and } (e_c \le e_\tau) \\
        0 & \text{otherwise}
        \end{cases}
        $$
        Similarly, compute mask $m_m$ for the main model by swapping roles [S2].
7.  **Compute Losses:**
    *   **Depth Supervision Loss ($L_{aug}$):** Apply depth supervision between Main and Augmented models using stop-gradient ($\hat{\nabla}$) on the target depth [S2]:
        $$
        L_{aug} = \mathbb{1}\{m_a=1\} \odot \|z_m - \hat{\nabla}(z_a)\|^2 + \mathbb{1}\{m_m=1\} \odot \|\hat{\nabla}(z_m) - z_a\|^2
        $$
        Compute $L_s$ (Smoothing) and $L_l$ (Lambertian) separately and sum them: $L_{depth} = L_s + L_l$ [S2].
    *   **Coarse-Fine Consistency Loss ($L_{cfc}$):** Ensure hierarchical sampling consistency between coarse depth $z_c$ and fine depth $z_f$ of the main model [S2]:
        $$
        L_{cfc} = \mathbb{1}\{m_f=1\} \odot \|z_c - \hat{\nabla}(z_f)\|^2 + \mathbb{1}\{m_c=1\} \odot \|\hat{\nabla}(z_c) - z_f\|^2
        $$
        Where $m_f$ and $m_c$ are reliability masks computed similarly to $m_a$ but comparing coarse and fine depths of the main model [S2].
    *   **Photometric Loss ($L_{color}$):** Standard volume rendering loss between rendered color and ground truth image [S1, S2].
8.  **Update:** Minimize total loss $L = L_{color} + L_{depth} + L_{cfc}$ using gradient descent [S1, S2].
9.  **Inference:** Use only the Main Model ($N1_m, N2_m$) to render novel views [S1, S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=256, num_layers=8):
        super().__init__()
        layers = []
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

def positional_encoding(x, d1, d2):
    # x: (..., 3), d1, d2: int
    # If d1=0, concatenate x. Then sin/cos for frequencies d1 to d2-1.
    freq_bands = []
    if d1 == 0:
        freq_bands.append(x)
    for i in range(d1, d2):
        freq_bands.append(torch.sin(2**i * torch.pi * x))
        freq_bands.append(torch.cos(2**i * torch.pi * x))
    return torch.cat(freq_bands, dim=-1)

def volume_render(sigma, c, z_vals):
    # sigma: (..., N), c: (..., 3), z_vals: (..., N)
    # Compute weights and rendered color/depth
    deltas = z_vals[..., 1:] - z_vals[..., :-1]
    delta_inf = torch.tensor(1e10).to(z_vals.device)
    deltas = torch.cat([deltas, delta_inf], dim=-1)
    alpha = 1.0 - torch.exp(-sigma * deltas)
    transmittance = torch.cumprod(1.0 - alpha + 1e-10, dim=-2)
    weights = alpha * transmittance
    color = torch.sum(weights.unsqueeze(-1) * c, dim=-2)
    depth = torch.sum(weights * z_vals, dim=-2)
    return depth, color

class SimpleNeRF:
    def __init__(self, l_p, l_v, l_ps, e_tau):
        self.N1_m = MLP(3, 4) # Coarse: outputs sigma(1) + h(3)
        self.N2_m = MLP(4 + 3*l_v, 3) # Fine: outputs color
        self.N1_s = MLP(3, 4)
        self.N2_s = MLP(4 + 3*(l_p - l_ps) + 3*l_v, 3)
        self.N1_l = MLP(3, 4)
        self.N2_l = MLP(4, 3)
        self.l_p = l_p
        self.l_v = l_v
        self.l_ps = l_ps
        self.e_tau = e_tau

    def forward_main(self, points, views):
        pe_p = positional_encoding(points, 0, self.l_p)
        sigma_c, h_c = torch.split(self.N1_m(pe_p), [1, 3], dim=-1)
        pe_v = positional_encoding(views, 0, self.l_v)
        c_f = self.N2_m(torch.cat([h_c, pe_v], dim=-1))
        return sigma_c, c_f

    def forward_smoothing(self, points, views):
        pe_p_coarse = positional_encoding(points, 0, self.l_ps)
        sigma_c, h_c = torch.split(self.N1_s(pe_p_coarse), [1, 3], dim=-1)
        pe_p_fine = positional_encoding(points, self.l_ps, self.l_p)
        pe_v = positional_encoding(views, 0, self.l_v)
        c_f = self.N2_s(torch.cat([h_c, pe_p_fine, pe_v], dim=-1))
        return sigma_c, c_f

    def forward_lambertian(self, points, views):
        pe_p = positional_encoding(points, 0, self.l_p)
        sigma_c, h_c = torch.split(self.N1_l(pe_p), [1, 3], dim=-1)
        c_f = self.N2_l(h_c) # View direction ignored
        return sigma_c, c_f

    def compute_reprojection_mask(self, depth_map, rendered_color, gt_image, k=3):
        # Geometric reprojection to nearest view requires camera intrinsics/extrinsics.
        # Assuming `reproject_and_extract_patch` returns the GT patch at projected coordinates.
        # We compute MSE between the reprojected patch and the GT patch.
        # In a full implementation, this uses camera matrices to map 3D points back to 2D.
        pass # Geometric reprojection depends on camera parameters not in scope.

    def train_step(self, rays, gt_images, gt_depths, camera_params):
        # Sample points along rays
        points, views, z_vals = sample_rays(rays, near=0.0, far=1.0, num_samples=192)
        
        # Forward passes
        sigma_m, c_m = self.forward_main(points, views)
        sigma_s, c_s = self.forward_smoothing(points, views)
        sigma_l, c_l = self.forward_lambertian(points, views)
        
        # Render depths and colors
        z_c_m, color_m = volume_render(sigma_m, c_m, z_vals)
        z_c_s, _ = volume_render(sigma_s, c_s, z_vals)
        z_c_l, _ = volume_render(sigma_l, c_l, z_vals)
        
        # Compute masks for depth supervision
        # m_s: 1 if smoothing is better, -1 if main is better
        m_s = torch.where((torch.abs(z_c_s - z_c_m) <= self.e_tau) & (torch.abs(z_c_s - z_c_m) <= torch.abs(z_c_m - z_c_s)), 1, 
                  torch.where(torch.abs(z_c_m - z_c_s) <= self.e_tau, -1, 0))
        # For L_aug, we need masks indicating which depth is reliable relative to GT.
        # Simplified: assume `compute_reprojection_mask` returns m_s and m_l as described.
        m_s = self.compute_reprojection_mask(z_c_s, color_m, gt_images)
        m_l = self.compute_reprojection_mask(z_c_l, color_m, gt_images)
        
        # Depth Supervision Loss
        loss_s = torch.where(m_s == 1, torch.norm(z_c_m - z_c_s.detach(), p=2, dim=-1)**2, 
                     torch.where(m_s == -1, torch.norm(z_c_s - z_c_m.detach(), p=2, dim=-1)**2, torch.zeros_like(z_c_m)))
        loss_l = torch.where(m_l == 1, torch.norm(z_c_m - z_c_l.detach(), p=2, dim=-1)**2, 
                     torch.where(m_l == -1, torch.norm(z_c_l - z_c_m.detach(), p=2, dim=-1)**2, torch.zeros_like(z_c_m)))
        L_depth = loss_s + loss_l
        
        # Coarse-Fine Consistency Loss
        # Compute fine depth for main model
        z_f_m, _ = volume_render(self.N2_m(torch.cat([torch.split(self.N1_m(positional_encoding(points, 0, self.l_p)), [1, 3], dim=-1)[1], positional_encoding(views, 0, self.l_v)], dim=-1)), z_vals)
        # Compute masks for coarse vs fine
        m_cf = self.compute_reprojection_mask(z_c_m, color_m, gt_images) # Simplified comparison
        loss_cfc = torch.where(m_cf == 1, torch.norm(z_c_m - z_f_m.detach(), p=2, dim=-1)**2, 
                       torch.where(m_cf == -1, torch.norm(z_f_m - z_c_m.detach(), p=2, dim=-1)**2, torch.zeros_like(z_c_m)))
        L_cfc = loss_cfc
        
        # Photometric Loss
        L_color = torch.norm(color_m - gt_images, p=2, dim=-1)**2
        
        total_loss = L_color + L_depth + L_cfc
        return total_loss
```

**Subtopics:**
*   **Smoothing Augmentation:** Reduces positional encoding frequency to prevent sharp depth discontinuities (floaters). Chosen when the scene has smooth surfaces or when floaters are prominent [S2].
*   **Lambertian Augmentation:** Disables view-dependent radiance to resolve shape-radiance ambiguity. Chosen when specular reflections cause duplication artifacts [S1].

## Operating characteristics
*   **Time Complexity:** Training takes approximately 1.5 times longer than standard NeRF [S2]. This is because the augmented models are applied only to the coarse NeRF, but the coarse MLP is queried 192 times (vs 64 in standard NeRF) while the fine MLP is queried 192 times (same as standard), totaling 384 queries per pixel compared to 256 [S2]. Disabling the coarse-fine consistency loss ($L_{cfc}$) increases training time by almost 2x because augmentations must then be applied to the fine NeRF as well [S2].
*   **Memory Complexity:** Increases due to the storage of parameters for two additional augmented models (4 MLPs total vs 2) [S2].
*   **Performance:** On the LLFF dataset with 2 views, Simple-NeRF achieves SSIM 0.6501, PSNR 19.57, LPIPS 0.2688, outperforming RegNeRF and FreeNeRF [S1]. On RealEstate-10K with 2 views, it achieves MAE 0.3269 and SROCC 0.9215, outperforming DS-NeRF [S2].
*   **Strengths:** Mitigates both floaters and incorrect depth issues (unlike RegNeRF which fuses objects). Does not require pre-training on large datasets (unlike PixelNeRF, IBRNet) or external depth models (unlike DDP-NeRF, SCADE) [S1, S2].
*   **Limitations:** Limited to cases where the base model achieves reasonable performance; may not help if the base model is very poor [S2]. Transparent floaters persist in regions visible in only one training view because reliable depth supervision is not available there [S2]. The depth supervision loss is imposed only on the mean depth, not the variance [S2].

## Background
Simple-NeRF was introduced by Nagabhushan Somraj et al. in 2023 [S1]. It is part of the "Simple Radiance Fields" (Simple-RF) family, which extends the regularization strategy to TensoRF and ZipNeRF [S2]. The method is based on the observation that simpler models (with reduced capacity) can provide better depth supervision in sparse view settings by avoiding overfitting to noise or ambiguous geometry [S1]. It builds on the DS-NeRF baseline [S2].

## Sources
[S1] SimpleNeRF: Regularizing Sparse Input Neural Radiance Fields with Simpler Solutions, https://doi.org/10.1145/3610548.3618188, fetched 2026-10-26
[S2] Simple-RF: Regularizing Sparse Input Radiance Fields with Simpler Solutions, https://arxiv.org/abs/2404.19015v5, fetched 2026-10-27
