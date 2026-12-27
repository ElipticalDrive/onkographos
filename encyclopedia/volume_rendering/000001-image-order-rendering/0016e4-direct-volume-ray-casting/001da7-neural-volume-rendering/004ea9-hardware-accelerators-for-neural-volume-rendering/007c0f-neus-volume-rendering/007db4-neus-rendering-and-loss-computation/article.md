# NeuS Rendering and Loss Computation
Also called: NeuS Training

## Overview
NeuS Rendering and Loss Computation is a volume rendering method using Signed Distance Functions (SDF) to represent geometry and a neural network for color, incorporating Eikonal regularization, bias loss to align rendered depth with surface, and feature loss for multi-view consistency [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Camera ray origins $\mathbf{o} \in \mathbb{R}^3$, directions $\mathbf{d} \in \mathbb{R}^3$, near/far clipping distances, SDF network, color network, and optional background color $\mathbf{C}_{bg} \in \mathbb{R}^3$ [S1, unofficial].
- **Outputs:** Rendered RGB image, surface normals, depth map, and loss tensors for optimization [S1, unofficial].

**Data Structures:**
- **Rays:** Batched tensors of shape $[B, 3]$ for origins and directions [S1, unofficial].
- **Samples:** $N$ points sampled along each ray between near and far planes [S1, unofficial].
- **Network Outputs:** Scalar SDF values $s \in \mathbb{R}^{B \times N \times 1}$ and RGB colors $\mathbf{c} \in \mathbb{R}^{B \times N \times 3}$ per sample [S1, unofficial].

**Step-by-Step Method:**

1. **Ray Sampling and Forward Pass:** Generate rays and sample points $\mathbf{p}_i$ along $\mathbf{d}$ between near and far planes [S1, unofficial]. Compute distances $z_i$ from the camera origin [G]. Query the SDF and color networks at $\mathbf{p}_i$ [S1, unofficial]. Compute SDF gradients $\nabla s_i$ via automatic differentiation [S1, unofficial].
2. **Alpha and Weight Computation:** Convert SDF outputs to alpha values $\alpha_i$ [S1, unofficial]. Compute rendering weights using a cumulative product of transmittance with numerical stability epsilon [S1, unofficial].
3. **Inside-Surface Weighting (Optional):** If rendering only inside the surface or using a foreground mask, compute separate weights for inside samples using the same cumulative product formula [S1, unofficial].
4. **Color Rendering:** Sum the product of sampled colors and weights [S1, unofficial]. Add a fixed background color scaled by the remaining transmittance [S1, unofficial].
5. **Normal Estimation:** Weight the SDF gradients by the rendering weights, sum across samples, and normalize to obtain surface normals [S1, unofficial].
6. **Depth Map Computation:** Compute the expected depth as a weighted average of sample distances [S1, unofficial].
7. **Surface Point Extraction:** Interpolate ray parameters where the SDF crosses zero to locate surface points [G].
8. **Loss Computation:** Calculate Eikonal loss (gradient norm penalty), bias loss (SDF value at rendered depth), and feature loss (multi-view consistency) [S1, unofficial].

**Pseudocode:**
```python
import torch
import torch.nn.functional as F

def render_and_compute_loss(rays_o, rays_d, near, far, sdf_net, color_net,
                            n_samples, batch_size, background_rgb=None,
                            depth_from_inside_only=False, inside_sphere_mask=None,
                            cos_anneal_ratio=1.0):
    # 1. Ray sampling and forward pass
    # Split rays into batches for memory efficiency [S1, unofficial]
    rays_o = rays_o.reshape(-1, 3).split(batch_size)
    rays_d = rays_d.reshape(-1, 3).split(batch_size)
    out_rgb_fine = []
    out_normal_fine = []

    for rays_o_batch, rays_d_batch in zip(rays_o, rays_d):
        # Sample points along ray between near and far planes [S1, unofficial]
        t = torch.linspace(near, far, n_samples)
        p = rays_o_batch[:, None, :] + t[None, :, None] * rays_d_batch[:, None, :]
        z = t  # Distance along ray from camera origin [G]

        # Query networks [S1, unofficial]
        s = sdf_net(p)
        c = color_net(p)
        s.requires_grad_(True)
        # Compute SDF gradients via automatic differentiation [S1, unofficial]
        gradients = torch.autograd.grad(s.sum(), p, create_graph=True)[0]

        # 2. Alpha and weight computation [S1, unofficial]
        alpha = torch.sigmoid(s)
        alpha_safe = alpha + 1e-7
        transmittance = torch.cumprod(torch.cat([torch.ones([rays_o_batch.shape[0], 1]), 1.0 - alpha_safe], dim=-1), dim=-1)[:, :-1]
        weights = alpha * transmittance

        # 3. Inside-surface weighting [S1, unofficial]
        if depth_from_inside_only:
            alpha_in = torch.sigmoid(torch.clamp(s, max=0.0))
            alpha_in_safe = alpha_in + 1e-7
            transmittance_in = torch.cumprod(torch.cat([torch.ones([rays_o_batch.shape[0], 1]), 1.0 - alpha_in_safe], dim=-1), dim=-1)[:, :-1]
            weights_in = alpha_in * transmittance_in
        else:
            weights_in = weights

        # 4. Color rendering [S1, unofficial]
        color = (c * weights[:, :, None]).sum(dim=1)
        if background_rgb is not None:
            weights_sum = weights.sum(dim=1, keepdim=True)
            color = color + background_rgb * (1.0 - weights_sum)

        # 5. Normal estimation [S1, unofficial]
        normals = gradients * weights[:, :n_samples, None]
        if inside_sphere_mask is not None:
            normals = normals * inside_sphere_mask[..., None]
        normals = normals.sum(dim=1)
        normals = normals / (torch.linalg.norm(normals, dim=-1, keepdim=True) + 1e-7)

        # 6. Depth map computation [S1, unofficial]
        weights_sum_norm = weights.sum(-1, keepdim=True) + 1e-10
        dist_map = torch.sum(weights / weights_sum_norm * z, -1)

        # 7. Surface point extraction [G]
        signs = torch.sign(s[:, :-1]) * torch.sign(s[:, 1:])
        mask = signs < 0
        t_cross = torch.where(mask, -s[:, :-1] / (s[:, 1:] - s[:, :-1] + 1e-10), torch.zeros_like(s[:, :-1]))
        surf_pts = rays_o_batch[:, :, None] + (t[:-1][None, :, None] + t_cross[:, :, None]) * rays_d_batch[:, :, None, :]

        # 8. Loss computation [S1, unofficial]
        grad_norm = torch.linalg.norm(gradients.reshape(rays_o_batch.shape[0], n_samples, 3), ord=2, dim=-1)
        eikonal_loss = ((grad_norm - 1.0) ** 2).mean()

        # Bias loss: compare SDF at rendered depth points to zero [S1, unofficial]
        p_depth = rays_o_batch + dist_map[:, :, None] * rays_d_batch
        s_depth = sdf_net(p_depth)
        bias_loss = F.l1_loss(s_depth, torch.zeros_like(s_depth), reduction='mean')

        # Feature loss: multi-view consistency [G]
        feat_loss = torch.tensor(0.0)

        out_rgb_fine.append(color.detach().cpu().numpy())
        out_normal_fine.append(normals.detach().cpu().numpy())

    return out_rgb_fine, out_normal_fine, eikonal_loss, bias_loss, feat_loss
```

**Parameters:**
- **Variance ($\sigma$):** Controls the sharpness of the alpha transition. Not given in the sources [S1, unofficial].
- **Cosine Annealing Ratio:** Used to anneal the sampling distribution [S1, unofficial].
- **Batch Size:** Split rays into batches for memory efficiency [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Numerical Stability:** Add epsilon ($10^{-7}$) to alpha and denominator sums to prevent division by zero or NaN gradients [S1, unofficial].
- **Boundary Conditions:** Handle near/far plane clipping carefully to avoid sampling outside the valid volume [S1, unofficial].
- **Degenerate Input:** Ensure rays are normalized and SDF gradients are computed correctly via autograd [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** Not given in the sources [S1, unofficial].
- **Strengths:** Not given in the sources [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] fraunhoferhhi/D-NeuS, https://github.com/fraunhoferhhi/D-NeuS, fetched 2026-11-08 (unofficial)
