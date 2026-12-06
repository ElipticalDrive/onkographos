# NeRF with Unknown Camera Parameters

Also called: Joint Camera Pose and Radiance Field Refinement, Joint Optimization of NeRF and Poses, Joint optimisation of NeRF and camera parameters, NeRF with unknown cameras, NeRF without known camera parameters, NeRF-- (NeRF without known camera parameters)

## Overview
This method mitigates reconstruction artifacts caused by imperfect or entirely absent camera parameters (intrinsics and extrinsics) by jointly refining camera parameters and radiance field weights during training [S1, S3, unofficial]. Unlike standard NeRF which assumes known camera poses, this approach simultaneously optimizes the neural network parameters $\theta$ and the camera poses $P$ (and optionally intrinsics) by minimizing the photometric error between rendered and ground-truth images [S2][S3, unofficial]. It sets itself apart from siblings like [NoPe-NeRF](8705-nope-nerf.md) by focusing on the fundamental joint optimization of poses and fields without necessarily relying on auxiliary depth priors for the core pose update, though such priors can be integrated [S2][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ RGB images $\{I_i\}_{i=1}^N$ without known camera parameters.
*   **Outputs:** Optimized NeRF model parameters $\Theta$ and camera parameters $\Pi = \{P_i, f_i\}_{i=1}^N$, where $P_i$ is the extrinsic pose (rotation $R_i$ and translation $t_i$) and $f_i$ is the focal length.

**Data Structures:**
*   **NeRF Model ($F_\Theta$):** A multi-layer perceptron (MLP) mapping 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ to density $\sigma$ and color $\mathbf{c}$.
    *   *Layout:* Standard NeRF architecture. For efficiency, hidden layer dimension is often reduced to 128 [S3, unofficial].
*   **Camera Parameters ($\hat{\pi}_i$):**
    *   Extrinsic: Rotation $\hat{R}_i$ (derived from angle-axis $\hat{\phi}_i$) and translation $\hat{t}_i$.
    *   Intrinsic: Focal length $\hat{f}$.
    *   *Initialization:* All cameras initialized at the origin looking in the $-z$ direction, with focal length $\hat{f}$ equal to the image width [S3, unofficial]. NeRF weights initialized using Kaiming initialization [S3, unofficial].

**Numbered Steps:**

1.  **Ray Casting:** For each pixel $p$ with coordinates $(u, v)$ on image $I_i$, compute the ray origin $\hat{o}_i$ and direction $\hat{d}_{i,p}$ using current camera estimates $\hat{\pi}_i = (\hat{f}, \hat{\phi}_i, \hat{t}_i)$ [S3, unofficial]:
    $$ \hat{o}_i = \hat{t}_i $$
    $$ \hat{d}_{i,p} = \hat{R}_i \begin{pmatrix} (u - W/2)/\hat{f} \\ -(v - H/2)/\hat{f} \\ -1 \end{pmatrix} $$
    where $\hat{R}_i$ is computed from $\hat{\phi}_i$ using Rodrigues' formula [S3, unofficial].

2.  **Point Sampling:** Sample $K$ 3D points $\{x_j\}_{j=1}^K$ along the ray $\hat{r}_{i,p}(h) = \hat{o}_i + h\hat{d}_{i,p}$ [S3, unofficial]. Typically, $K=128$ points are sampled uniformly or via hierarchical sampling [S3, unofficial].

3.  **NeRF Evaluation:** Evaluate the NeRF model $F_\Theta$ at each sampled point $x_j$ to obtain density $\sigma_j$ and color $c_j$ [S3, unofficial].

4.  **Volume Rendering:** Aggregate the predicted radiance and densities along the ray to compute the rendered pixel color $\hat{C}(r)$ [S3, unofficial]:
    $$ \hat{C}(r) = \sum_{j=1}^K T_j \alpha_j c_j $$
    where $\alpha_j = 1 - \exp(-\sigma_j \delta_j)$ and $T_j = \exp(-\sum_{l=1}^{j-1} \sigma_l \delta_l)$ [G].

5.  **Loss Computation:** Randomly select $M$ pixels per image (typically $M=1024$) and minimize the reconstruction loss (e.g., Mean Squared Error) between rendered colors $\hat{C}$ and ground-truth colors $C$ [S3, unofficial]:
    $$ \mathcal{L} = \sum_{i=1}^N \sum_{p \in \text{sampled}} \| \hat{C}(r_{i,p}) - C(r_{i,p}) \|^2 $$
    The entire pipeline is fully differentiable, allowing gradients to flow back to both $\Theta$ and $\Pi$ [S3, unofficial].

6.  **Joint Optimization:** Update $\Theta$, $P_i$, and $f_i$ using separate optimizers [S3, unofficial].

**Parameters:**
*   **Pixels sampled per image ($M$):** 1024 [S3, unofficial].
*   **Points sampled per ray ($K$):** 128 [S3, unofficial].
*   **Hidden layer dimension:** 128 (reduced from 256 for efficiency) [S3, unofficial].
*   **Optimizers:** Three separate Adam optimizers for NeRF, camera poses, and focal lengths [S3, unofficial].
*   **Learning Rate:** Initial LR = 0.001 for all [S3, unofficial].
*   **LR Decay:** NeRF LR decays every 10 epochs by 0.9954; Pose/Focal LR decays every 100 epochs by 0.9 [S3, unofficial].
*   **Training Duration:** 10,000 epochs [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

def rodrigues_rotation(phi):
    """Compute rotation matrix from angle-axis vector phi."""
    # Implementation of Rodrigues' formula
    # phi is (3,) tensor
    theta = torch.norm(phi)
    k = phi / theta
    K = torch.tensor([[0, -k[2], k[1]],
                      [k[2], 0, -k[0]],
                      [-k[1], k[0], 0]])
    R = torch.eye(3) + torch.sin(theta) * K + (1 - torch.cos(theta)) * torch.bmm(K, K)
    return R

def render_ray(ray_o, ray_d, t_near, t_far, nerf_model, num_samples):
    """Render a single ray using volume rendering."""
    t_vals = torch.linspace(t_near, t_far, num_samples)
    deltas = t_vals[1:] - t_vals[:-1]
    
    # Sample points
    pts = ray_o.unsqueeze(1) + ray_d.unsqueeze(1) * t_vals.unsqueeze(0).unsqueeze(2)
    
    # Evaluate NeRF
    # pts shape: (num_samples, 3)
    # nerf_model expects (N, 3) for position and (N, 3) for direction
    # For simplicity, assume ray_d is constant for all samples on this ray
    sigma, color = nerf_model(pts, ray_d)
    
    # Compute transmittance and alpha
    alpha = 1.0 - torch.exp(-sigma * deltas)
    T = torch.cumprod(torch.exp(-sigma * deltas), dim=0)
    T = torch.cat([torch.ones_like(T[:, :1]), T], dim=1)
    
    # Composite color
    weights = alpha * T[:, :-1]
    color_out = torch.sum(weights.unsqueeze(1) * color, dim=0)
    return color_out

def train_nerf_unknown_cameras(images, num_epochs=10000, M=1024, K=128):
    """
    Jointly optimize NeRF and camera parameters.
    images: List of N RGB tensors of shape (H, W, 3)
    """
    N = len(images)
    H, W = images[0].shape[:2]
    
    # Initialize NeRF
    nerf_model = NeRFModel(hidden_dim=128) # [S3, unofficial]
    
    # Initialize Camera Parameters
    # All cameras at origin, looking -z, focal length = width
    poses = [] # List of (R, t)
    focal_lengths = []
    
    for i in range(N):
        # R initialized to identity (looking -z if we adjust ray direction logic)
        # Actually, standard pinhole: ray direction z=-1. 
        # If R=I, ray is (0,0,-1). 
        # t initialized to 0.
        R = torch.eye(3)
        t = torch.zeros(3)
        poses.append({'R': R, 't': t, 'phi': torch.zeros(3)}) # phi for optimization
        focal_lengths.append(torch.tensor(float(W)))
        
    # Optimizers
    opt_nerf = optim.Adam(nerf_model.parameters(), lr=0.001)
    opt_poses = optim.Adam([p['phi'] for p in poses], lr=0.001)
    opt_focal = optim.Adam(focal_lengths, lr=0.001)
    
    # LR Schedulers
    scheduler_nerf = optim.lr_scheduler.StepLR(opt_nerf, step_size=10, gamma=0.9954) # [S3, unofficial]
    scheduler_poses = optim.lr_scheduler.StepLR(opt_poses, step_size=100, gamma=0.9) # [S3, unofficial]
    scheduler_focal = optim.lr_scheduler.StepLR(opt_focal, step_size=100, gamma=0.9) # [S3, unofficial]
    
    for epoch in range(num_epochs):
        total_loss = 0.0
        
        for i in range(N):
            img = images[i]
            # Randomly sample M pixels
            u = torch.randint(0, W, (M,))
            v = torch.randint(0, H, (M,))
            
            # Get current camera params
            phi = poses[i]['phi']
            R = rodrigues_rotation(phi)
            t = poses[i]['t']
            f = focal_lengths[i]
            
            # Compute ray origins and directions
            # u, v are (M,)
            # Normalize to camera coordinates
            # (u - W/2)/f, -(v - H/2)/f, -1
            x_cam = (u.float() - W/2) / f
            y_cam = -(v.float() - H/2) / f
            z_cam = torch.ones(M) * -1
            
            ray_dirs_cam = torch.stack([x_cam, y_cam, z_cam], dim=1) # (M, 3)
            
            # Transform to world space
            ray_dirs = torch.bmm(R.unsqueeze(0), ray_dirs_cam.unsqueeze(2)).squeeze(2) # (M, 3)
            ray_origins = t.unsqueeze(0).expand(M, -1) # (M, 3)
            
            # Sample points along rays
            # Simple uniform sampling for now, typically [tn, tf]
            t_near = 0.0
            t_far = 5.0 # Example range, depends on scene scale
            
            # Render
            rendered_colors = []
            for j in range(M):
                c = render_ray(ray_origins[j], ray_dirs[j], t_near, t_far, nerf_model, K)
                rendered_colors.append(c)
            
            rendered_colors = torch.stack(rendered_colors, dim=0) # (M, 3)
            gt_colors = img[v, u] # (M, 3)
            
            # Loss
            loss = torch.mean((rendered_colors - gt_colors) ** 2)
            
            # Backprop
            opt_nerf.zero_grad()
            opt_poses.zero_grad()
            opt_focal.zero_grad()
            
            loss.backward()
            
            opt_nerf.step()
            opt_poses.step()
            opt_focal.step()
            
            total_loss += loss.item()
            
        scheduler_nerf.step()
        scheduler_poses.step()
        scheduler_focal.step()
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss/N}")
```

**Edge Cases and Pitfalls:**
*   **Local Minima:** Joint optimization may trap into local minima for certain scenes (e.g., Orchids, Room), resulting in inaccurate intrinsics and worse Novel View Synthesis (NVS) quality compared to baseline [S3, unofficial].
*   **Initialization Sensitivity:** Poor initialization of camera poses can lead to failure. Initializing all cameras at the origin looking at the -z direction is a common heuristic [S3, unofficial].
*   **Intrinsic/Extrinsic Coupling:** Errors in intrinsics can propagate to extrinsics and vice versa. Separate optimizers with different learning rates help stabilize this [S3, unofficial].

## Subtopics

### GNeRF Pose Parameterization
A variant that parameterizes camera-to-world rotation matrices $R_i$ using 6-dimensional embeddings to optimize poses in SO(3) [S4]. The camera location $t_i$ is derived from the rotation and a published 3D vector $T_i$ (origin in camera $i$'s reference frame) via $t_i = -R_i \times T_i$ [S4]. The pose is represented as a 3x4 matrix $(R_i, t_i)$ representing an element of SE(3) [S4]. This approach is useful when COLMAP fails due to insufficient correspondences [S4].

## Operating characteristics
*   **Time Complexity:** Training is significantly slower than standard NeRF due to the additional optimization of camera parameters for each image. The number of parameters increases by $7N$ (6 for pose, 1 for focal length) [S3, unofficial].
*   **Memory Complexity:** Similar to standard NeRF, plus storage for camera parameters [S3, unofficial].
*   **Performance:** Achieves comparable NVS quality to baseline NeRF (using COLMAP poses) with $\Delta$SSIM and $\Delta$LPIPS $\approx 0.05$, but requires no pre-estimated camera parameters [S3, unofficial].
*   **Strengths:** Robust to noisy or incomplete camera calibration; eliminates the need for pre-processing with SfM tools like COLMAP [S1, S3, unofficial].
*   **Limitations:** Susceptible to local minima; requires careful tuning of learning rates and initialization; may fail on scenes with high symmetry or lack of texture [S3, unofficial].
*   **When to Use:** When camera parameters are unknown, unreliable, or when SfM fails.
*   **When Not to Use:** When high-quality COLMAP poses are available and computational resources are limited, as standard NeRF is faster and more stable.

## Background
The method originated with **NeRF--** (NeRF without known camera parameters) [S3, unofficial], which demonstrated that joint optimization of camera parameters and radiance fields is possible on sparse forward-facing views. It builds on the differentiable rendering framework of NeRF [G]. Subsequent works like **BARF** [S1, unofficial] focused on extrinsics only, while **NoPe-NeRF** [S2] and **SC-NeRF** [S1, unofficial] incorporated depth priors. **GNeRF** [S4] introduced specific parameterizations for SO(3) optimization. The approach addresses the limitation of standard NeRF which relies on accurate camera poses estimated via Structure-from-Motion (SfM) or SLAM, which can accumulate drift and noise [S1, unofficial].

## Sources
[S1] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S2] TD-NeRF: Novel Truncated Depth Prior for Joint Camera Pose and Neural Radiance Field Optimization, https://doi.org/10.1109/iros58592.2024.10802634, fetched 2026-10-26
[S3] NeRF--: Neural Radiance Fields Without Known Camera Parameters, https://doi.org/10.48550/arxiv.2102.07064, fetched 2026-10-26 (unofficial)
[S4] MELON: NeRF with Unposed Images in SO(3), https://doi.org/10.1109/3dv62453.2024.00084, fetched 2026-10-30
