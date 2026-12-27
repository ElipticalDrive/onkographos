# DäRF

Also called: Monocular Depth Adaptation for boosting Radiance Fields from Sparse Input Views

## Overview
DäRF is a framework for robust few-shot NeRF reconstruction that combines NeRF with monocular depth estimation (MDE) through online complementary training [S1, unofficial]. It adapts the MDE network to NeRF's absolute scaling and multiview consistency while using MDE's geometry prior to regularize NeRF [S1, unofficial]. Unlike SCADE [50], which applies pretrained MDE only to seen views and uses probabilistic modeling for uncertainty, DäRF jointly optimizes NeRF and MDE at a specific scene and distills the monocular depth prior to NeRF at both seen and unseen views [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of sparse input RGB images $S = \{I_i\}$ with known camera poses; a pretrained MDE network $G_\phi$ (initially frozen, then adapted); a NeRF representation $F_\theta$ [S1, unofficial].
*   **Outputs:** Optimized NeRF parameters $\theta$ and adapted MDE parameters $\phi$; rendered images and depth maps for seen and unseen viewpoints [S1, unofficial].

**Data Structures:**
*   **NeRF ($F_\theta$):** Standard MLP taking 3D coordinate $x \in \mathbb{R}^3$ and viewing direction $d \in \mathbb{R}^2$, outputting color $\mathbf{c}$ and density $\sigma$ [S1, unofficial].
*   **MDE Network ($G_\phi$):** Takes an RGB image $I$, outputs a relative depth map $D^*$ [S1, unofficial].
*   **Ray Sampling:** Points $x_t$ sampled along rays $r$ from camera poses in $S$ [S1, unofficial].

**Numbered Steps:**
1.  **Ray Casting and Rendering:** For each input image $I_i$ and novel viewpoint, cast rays [S1, unofficial]. Sample points $x_t$ along rays [S1, unofficial]. Query $F_\theta$ for density $\sigma$ and color $\mathbf{c}$ [S1, unofficial]. Render color $C$ and depth $D$ using volume rendering [S1, unofficial].
2.  **Monocular Depth Extraction:** Pass input image $I_i$ through $G_\phi$ to get relative depth $D^*$ [S1, unofficial].
3.  **Patch-wise Scale-Shift Fitting:** To align relative depth $D^*$ with rendered metric depth $D$, compute local scale $w$ and shift $q$ for each image patch [S1, unofficial]. Global fitting fails due to depth differences between objects; patch-wise fitting handles local consistency [S1, unofficial].
    *   For a patch $p$, solve for $w_p, q_p$ minimizing:
        $$ \min_{w_p, q_p} \sum_{j \in p} \| w_p D^*_j + q_p - D_j \|^2 $$
    *   Apply stop-gradient $\text{sg}(\cdot)$ to $D$ or $D^*$ during this optimization to prevent gradient flow from NeRF loss to MDE during alignment calculation [G].
4.  **Confidence Modeling:** Verify accurate depth information to handle ambiguity (e.g., relative depths not being multiview-consistent, convexity problems) [S1, unofficial]. [G] Typically involves computing a confidence mask based on the residual error between aligned depth and rendered depth, or geometric consistency checks across views.
5.  **Geometry Distillation Loss:** Compute loss between aligned MDE depth and rendered depth to inject MDE's geometric prior into NeRF [S1, unofficial].
    $$ L_{depth} = \sum_{p} \sum_{j \in p} \text{Confidence}_{j} \| (w_p D^*_j + q_p) - D_j \|_1 $$
    where $\text{Confidence}_{j}$ is derived from the confidence modeling step [S1, unofficial].
6.  **Complementary Training:** Jointly optimize NeRF parameters $\theta$ and MDE parameters $\phi$ using the combined loss to adapt MDE toward multiview-consistent geometry and regularize NeRF [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def volume_render(color, density, near=0.0, far=1.0):
    N = color.shape[0]
    t = torch.linspace(near, far, N)
    dt = t[1] - t[0]
    alpha = 1.0 - torch.exp(-density * dt)
    T = torch.cumprod(1.0 - alpha + 1e-10, dim=0)
    weights = alpha * T
    rendered_color = torch.sum(weights.unsqueeze(-1) * color, dim=0)
    rendered_depth = torch.sum(weights * t, dim=0)
    return rendered_color, rendered_depth

def update_parameters(model, optimizer, loss):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

def train_darf(input_images, camera_poses, nerf_model, mde_network, num_epochs, patch_size=16):
    nerf_opt = torch.optim.Adam(nerf_model.parameters())
    mde_opt = torch.optim.Adam(mde_network.parameters())
    for epoch in range(num_epochs):
        for image, pose in zip(input_images, camera_poses):
            # 1. Ray casting and rendering
            rays = generate_rays(pose)
            points = sample_along_rays(rays)
            density, color = nerf_model(points, rays.directions)
            rendered_color, rendered_depth = volume_render(color, density)

            # 2. Monocular depth extraction
            mde_depth = mde_network(image)

            # 3. Patch-wise scale-shift fitting
            aligned_mde_depth = torch.zeros_like(mde_depth)
            H, W = mde_depth.shape
            for y in range(0, H, patch_size):
                for x in range(0, W, patch_size):
                    y_end, x_end = min(y + patch_size, H), min(x + patch_size, W)
                    patch_mde = mde_depth[y:y_end, x:x_end].flatten()
                    patch_nerf = rendered_depth[y:y_end, x:x_end].flatten()
                    A = torch.stack([patch_mde, torch.ones_like(patch_mde)], dim=1)
                    wq, _, _, _ = torch.linalg.lstsq(A, patch_nerf)
                    w, q = wq[0], wq[1]
                    aligned_mde_depth[y:y_end, x:x_end] = w * mde_depth[y:y_end, x:x_end] + q

            # Stop-gradient to prevent gradient flow into MDE during alignment
            aligned_mde_depth = aligned_mde_depth.detach()

            # 4. Confidence modeling
            residual = torch.abs(aligned_mde_depth - rendered_depth)
            confidence_mask = torch.exp(-residual)

            # 5. Geometry distillation loss
            depth_loss = torch.mean(confidence_mask * torch.abs(aligned_mde_depth - rendered_depth))
            color_loss = torch.mean((rendered_color - image) ** 2)
            total_loss = color_loss + depth_loss

            # 6. Complementary training
            update_parameters(nerf_model, nerf_opt, total_loss)
            update_parameters(mde_network, mde_opt, total_loss)
```

**Parameters:**
*   Patch size for scale-shift fitting: Not given in the sources. [S1, unofficial]
*   Learning rates for $\theta$ and $\phi$: Not given in the sources. [S1, unofficial]

**Edge Cases and Pitfalls:**
*   **Global Alignment Failure:** Using global scale-shift fitting fails if dominant objects skew statistics [S1, unofficial].
*   **Ambiguity:** MDE may produce inconsistent depths across views; addressed by joint optimization and confidence modeling [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Measured Performance:** Achieves state-of-the-art results quantitatively and qualitatively on real-world indoor and outdoor scene datasets for few-shot NeRF optimization [S1, unofficial].
*   **Strengths:** Robust geometry reconstruction and artifact removal in both unseen and seen viewpoints; adapts MDE to NeRF's absolute scaling; handles ambiguity via patch-wise fitting and joint optimization [S1, unofficial].
*   **Limitations:** Requires joint optimization of two networks; relies on pretrained MDE quality [S1, unofficial].
*   **When to use:** Few-shot NeRF reconstruction where sparse input views lead to ambiguity and artifacts [S1, unofficial].
*   **When not to use:** Not given in the sources. [S1, unofficial]

## Background
DäRF was proposed to address the challenges of using MDE with NeRF, specifically ambiguity problems exhibited by monocular depths [S1, unofficial]. It builds on the idea that MDE networks have strong generalization capability [S1, unofficial]. Unlike SCADE [50], which uses probabilistic modeling to handle MDE uncertainty, DäRF directly removes ambiguity by finetuning MDE with canonical geometry captured by NeRF [S1, unofficial]. The method was evaluated on real-world indoor and outdoor scene datasets [S1, unofficial].

## Sources
[S1] DaRF: Boosting Radiance Fields from Sparse Inputs with Monocular Depth Adaptation, https://doi.org/10.48550/arxiv.2305.19201, fetched 2026-10-29 (unofficial)
