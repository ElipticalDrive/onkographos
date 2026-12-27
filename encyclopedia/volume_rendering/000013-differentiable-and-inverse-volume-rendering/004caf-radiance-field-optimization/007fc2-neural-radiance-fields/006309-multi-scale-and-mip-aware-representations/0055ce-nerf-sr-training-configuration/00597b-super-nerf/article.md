# Super-NeRF
## Overview
Super-NeRF is a method for NeRF super-resolution that generates plausible, 3D-consistent high-resolution (HR) details using only low-resolution (LR) observations, without requiring HR ground truth [S1]. It distinguishes itself from NeRF-SR by coupling the NeRF with a GAN-based 2D super-resolution backbone and per-view latent codes to explicitly search the latent space of a powerful SR prior, rather than relying on simple linear formulations or HR refinement via per-patch warping [S1, S2]. The method employs a Consistency Controlling Super Resolution (CCSR) module and mutual learning between a fixed LR NeRF and a learnable HR NeRF to ensure view consistency [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of low-resolution (LR) images $C_{LR,i}$ with corresponding camera poses [S1].
*   A pre-trained LR NeRF (fixed during Super-NeRF training) [S1].
*   A pre-trained 2D SR backbone (ESRGAN) [S1].

**Outputs:**
*   A high-resolution (HR) NeRF model capable of rendering novel views at super-resolved resolution [S1].
*   A Consistency Controlling Latent Code (CCLC) for each view, which guides the 2D SR module [S1].

### Data Structures and Layout

**1. LR NeRF:**
*   Lightweight MLP structure, approximately 1/4 the size of the HR NeRF [S1].
*   Uses lower-dimensional positional encoding to capture coarse details [S1].
*   Pre-trained on LR images and kept fixed during Super-NeRF optimization [S1].

**2. HR NeRF:**
*   Standard NeRF structure with higher-dimensional positional encoding to capture fine details [S1].
*   Learnable parameters optimized during training [S1].

**3. CCSR Module Components:**
*   **CCLC (Consistency Controlling Latent Code):** A learnable latent code for each view. For an LR image of size $H \times W$, the CCLC is a tensor of dimensions $3 \times (sH) \times (sW)$, where 3 corresponds to the image channels and $s$ is the super-resolution multiplier [S1].
*   **2D SR Module:** A pre-trained ESRGAN backbone [S1].
*   **CEM (Consistency Enforcing Module):** A post-processing step that enforces consistency with the LR input [S1].

**4. Parameters:**
*   $s$: Super-resolution multiplier. Set to 4 for the 4x SR backbone [S1].

### Algorithm Steps

1.  **Pre-training:** Train the LR NeRF on LR images for approximately 30 minutes [S1]. Pre-train the ESRGAN backbone [S1].
2.  **Initialization:** Initialize the HR NeRF and the CCLC for each training view [S1].
3.  **Training Iteration:** For each iteration:
    a.  Randomly select a training viewpoint $i$ [S1].
    b.  **SR Generation:** Concatenate the LR input $C_{LR,i}$ to a random CCLC and pass it to the ESRGAN backbone to generate an initial super-resolved image $\tilde{C}_{HR,i}$ [S1].
    c.  **Consistency Enforcement:** Apply the Consistency Enforcing Module (CEM) to $\tilde{C}_{HR,i}$ to produce the final CCSR output $C_{HR,i}$, ensuring it matches the LR input after blurring [S1].
    d.  **Ray Sampling:** Upsample rays for viewpoint $i$ to match the HR resolution [S1].
    e.  **LR Rendering:** Query the fixed LR NeRF with the upsampled rays to obtain the rendered image $C_{LN,i}$ [S1].
    f.  **HR Rendering:** Query the learnable HR NeRF with the same rays to obtain the rendered image $C_{HN,i}$ [S1].
    g.  **Loss Computation:** Calculate the total loss $L$ using $C_{HR,i}$, $C_{LN,i}$, and $C_{HN,i}$ [S1].
    h.  **Optimization:** Update the HR NeRF parameters and the CCLC for view $i$ using gradient descent [S1].

### Formulas

**1. Consistency Enforcing Module (CEM) Objective:**
Find a solution $C_{HR,i}$ that minimizes the distance to the SR output $\tilde{C}_{HR,i}$ while satisfying the constraint that blurring $H$ yields the LR image $C_{LR,i}$ [S1]:
$$ \arg \min | \tilde{C}_{HR,i} - C_{HR,i} |, \quad \text{s.t.} \quad H C_{HR,i} = C_{LR,i} $$
where $H$ is the blur/downsampling kernel [S1].

**2. CEM Output Adjustment:**
The final CCSR output $C_{HR,i}$ is calculated by mapping LR content via orthogonal projection and ESRGAN output via the remainder matrix [S1]:
$$ C_{HR,i} = (I - H^T (H H^{-1} H)) \tilde{C}_{HR,i} + H^T (H H^{-1}) C_{LR,i} $$
where $H^{-1}$ denotes the Moore-Penrose pseudo-inverse for numerical stability [G].

**3. Mutual Learning Loss ($L_{SR}$):**
Combines constraints from the LR NeRF ($C_{LN,i}$) and HR NeRF ($C_{HN,i}$) against the CCSR output ($C_{HR,i}$) using a trade-off function $\alpha(t)$ [S1]:
$$ L_{SR} = \alpha(t) | C_{LN,i} - C_{HR,i} | + (1 - \alpha(t)) | C_{HN,i} - C_{HR,i} | $$
where $t$ is the iteration time, $\alpha(0) = 1$, and $\lim_{t\to\infty} \alpha(t) = 0$ [S1]. This gradually shifts supervision from the LR NeRF (view consistency) to the HR NeRF (detail generation) [S1].

**4. Range Penalty Loss ($L_{range}$):**
Penalizes CCSR output colors exceeding the valid range [0, 1] [S1]:
$$ L_{range} = \frac{1}{N} \sum_x | \hat{x} - \text{truncate}_{0,1}(\hat{x}) |_1 $$
where $N$ is the number of pixels, and $\text{truncate}_{0,1}(\hat{x})$ is defined as:
$$ \text{truncate}_{0,1}(\hat{x}) = \begin{cases} 0 & \text{if } \hat{x} < 0 \\ 1 & \text{if } \hat{x} > 1 \\ \hat{x} & \text{otherwise} \end{cases} $$
[S1].

**5. Total Loss:**
$$ L = L_{SR} + L_{range} $$
[S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def apply_cem(sr_output, lr_input, blur_kernel):
    # CEM Output Adjustment: C_HR = (I - H^T (H H^-1 H)) * C_tilde_HR + H^T (H H^-1) * C_LR
    # H^-1 denotes the Moore-Penrose pseudo-inverse [G].
    H = blur_kernel
    H_pinv = torch.linalg.pinv(H)
    B, C, H_h, W_w = sr_output.shape
    N = C * H_h * W_w
    sr_flat = sr_output.view(B, N)
    lr_flat = lr_input.view(B, N)

    proj_lr = H.T @ (H @ H_pinv)
    proj_sr = torch.eye(N, device=H.device) - H.T @ (H @ H_pinv @ H)

    out_flat = proj_sr @ sr_flat.T + proj_lr @ lr_flat.T
    return out_flat.T.view(B, C, H_h, W_w)

def truncate_0_1(x):
    return torch.clamp(x, 0.0, 1.0)

def compute_range_penalty(pred):
    # L_range = 1/N * sum |x - truncate(x)|_1
    truncated = truncate_0_1(pred)
    diff = pred - truncated
    return torch.mean(torch.sum(torch.abs(diff), dim=(1, 2, 3)))

def compute_l1_loss(pred, target):
    return torch.mean(torch.abs(pred - target))

def alpha_schedule(t, total_iters):
    # alpha(0) = 1, lim t->inf alpha(t) = 0. Linear decay [G].
    return max(0.0, 1.0 - (t / total_iters))

def generate_rays(pose, height, width):
    # Standard ray generation from camera pose [G]
    device = pose.device
    y, x = torch.meshgrid(torch.linspace(-1, 1, height), torch.linspace(-1, 1, width), indexing='ij')
    ones = torch.ones_like(x)
    pts = torch.stack([x, y, ones], dim=-1)
    pts = pts.view(-1, 3)
    rays_d = (pts @ pose[:3, :3].T) @ pose[:3, 3]
    rays_o = pose[:3, 3]
    rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
    t_vals = torch.linspace(0.1, 1.0, 128)
    return rays_o, rays_d, t_vals

def render_nerf(nerf_model, rays_o, rays_d, t_vals):
    # Standard volume rendering [G]
    pts = rays_o.unsqueeze(-2) + rays_d.unsqueeze(-2) * t_vals.unsqueeze(-1)
    pts = pts.view(-1, 3)
    raw = nerf_model(pts)
    raw = raw.view(len(rays_o), len(t_vals), -1)
    alphas = torch.sigmoid(raw[..., :1])
    weights = alphas * torch.cumprod(torch.ones_like(alphas) - alphas + 1e-10, dim=1)
    comp_colors = torch.sum(weights * torch.sigmoid(raw[..., 1:4]), dim=1)
    return comp_colors.view(len(rays_o), 3, 1, 1)

def train_super_nerf(lr_images, poses, lr_nerf, esrgan_backbone, hr_nerf, cclcs,
                     num_iters, blur_kernel):
    # lr_images: (N, 3, H, W), poses: list of (4, 4)
    # cclcs: list of (3, sH, sW)
    optimizer = torch.optim.Adam(list(hr_nerf.parameters()) + cclcs, lr=1e-4)

    for t in range(num_iters):
        # 1. Randomly choose training viewpoint i
        i = torch.randint(0, len(lr_images), (1,)).item()

        lr_img = lr_images[i]  # (3, H, W)
        pose = poses[i]
        cclc = cclcs[i]  # (3, sH, sW)

        # 2. Super-resolve LR image with CCSR (ESRGAN)
        # Concatenate LR input to random CCLC
        esrgan_input = torch.cat([lr_img, cclc], dim=0)
        tilde_C_HR = esrgan_backbone(esrgan_input)  # (3, sH, sW)

        # 3. Refine tilde_C_HR by CEM to get C_HR
        C_HR = apply_cem(tilde_C_HR.unsqueeze(0), lr_img.unsqueeze(0), blur_kernel).squeeze(0)

        # 4. Upsample rays for viewpoint i
        rays_o, rays_d, t_vals = generate_rays(pose, cclc.shape[1], cclc.shape[2])

        # 5. Query LR NeRF
        C_LN = render_nerf(lr_nerf, rays_o, rays_d, t_vals)

        # 6. Query HR NeRF
        C_HN = render_nerf(hr_nerf, rays_o, rays_d, t_vals)

        # 7. Compute loss
        alpha = alpha_schedule(t, num_iters)
        loss_sr = alpha * compute_l1_loss(C_LN, C_HR) + (1 - alpha) * compute_l1_loss(C_HN, C_HR)
        loss_range = compute_range_penalty(C_HR)
        loss = loss_sr + loss_range

        # 8. Train HR NeRF and CCLC
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Edge Cases and Pitfalls
*   **Precision:** The CEM formula involves matrix operations ($H^T (H H^{-1} H)$) which may be sensitive to the properties of the blur kernel $H$ [S1].
*   **Boundaries:** The range penalty loss handles colors outside [0, 1], while the CEM strictly enforces the blurring constraint $H C_{HR,i} = C_{LR,i}$ to maintain consistency with the LR input [S1].
*   **Degenerate Input:** If the LR images are extremely noisy or have severe artifacts, the ESRGAN may generate inconsistent details, which the CEM may not fully correct if the LR constraint is weak [S1].
*   **Training Time:** The method requires significant training time (10 hours for Super-NeRF on a single RTX 3090) [S1].

## Operating characteristics

*   **Time Complexity:** Training involves iterative optimization of the HR NeRF and CCLC [S1]. The average training time for Super-NeRF is 10 hours on a single NVIDIA RTX 3090 GPU [S1]. Pre-training the LR NeRF takes 30 minutes [S1].
*   **Memory Complexity:** The method requires storing the LR NeRF, HR NeRF, and CCLC for each view [S1]. The LR NeRF is lightweight (1/4 size of HR NeRF) [S1].
*   **Measured Performance:** Super-NeRF achieves 4x super-resolution of NeRFs on various datasets (LLFF, Synthesis360, Blender, FaceScape) [S1].
*   **Scaling:** The method is designed for 4x super-resolution ($s=4$) [S1].
*   **Strengths:** Generates plausible 3D-consistent HR details without HR ground truth; explores the SR solution space using CCLC for better view consistency compared to NeRF-SR [S1, S2].
*   **Limitations:** Relies on a pre-trained 2D SR prior (ESRGAN); training time is longer than standard NeRF training [S1].
*   **When to use:** When HR ground truth is unavailable and high-quality, view-consistent super-resolution of NeRFs is required [S1].

## Background

Super-NeRF was proposed in the paper "Super-NeRF: View-Consistent Detail Generation for NeRF Super-Resolution" [S1]. It addresses the limitations of NeRF-SR, which uses a simple linear formulation from LR to HR causing aliasing at edges and relies on HR refinement via per-patch warping [S1]. Super-NeRF focuses on generating plausible 3D-consistent HR details based on LR observations only, exploring the SR solution space using CCLC [S1]. It was published in IEEE Transactions on Pattern Analysis and Machine Intelligence in 2023 [S1].

## Sources

[S1] Super-NeRF: View-Consistent Detail Generation for NeRF Super-Resolution, https://doi.org/10.1109/tvcg.2024.3490840, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
