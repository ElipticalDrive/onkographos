# SplattingAvatar
## Overview
SplattingAvatar is a real-time human avatar rendering method that embeds 3D Gaussians directly onto a driving mesh (FLAME or NHA) in mesh tangent space [S2, unofficial]. It solves the problem of noisy deformation and ambiguous motion control found in nearest-triangle sampling methods by using trainable embeddings for motion control, enabling high-fidelity rendering of complex geometries like eyes and hair [S2, unofficial]. It differs from geometry-focused methods like FLARE by prioritizing photometric quality and rendering efficiency over accurate material reconstruction [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-angle video of a subject for training; pre-fitted driving mesh (FLAME or NHA) for pose and surface embedding [S2, unofficial].
*   **Outputs:** Animatable 3D Gaussian avatar; Unity-compatible render with >300 FPS [S2, unofficial].

**Data Structures:**
*   **Gaussian Attributes:** Position, scale, rotation, color, opacity, and trainable embeddings [S2, unofficial].
*   **Mesh Association:** Gaussians are initialized on the driving mesh surface in tangent space [S1, unofficial][S2, unofficial].
*   **Rendering Primitive:** One quad primitive per Gaussian [S2, unofficial].

**Training Optimization:**
1.  **Initialization:** Initialize Gaussians on the driving mesh surface in tangent space [S1, unofficial][S2, unofficial].
2.  **Iteration Loop:** Run for 30,000 iterations [S2, unofficial].
3.  **Densification/Pruning:** Starting from iteration 600, perform densify and prune every 100 iterations [S2, unofficial].
4.  **Opacity Reset:** Every 3000 iterations, reset the opacity of all Gaussians to zero to remove redundant Gaussians [S2, unofficial].
5.  **Walking on Triangle:** After densifying and pruning, perform the "walking on triangle" step to ensure Gaussians remain aligned with the mesh surface [S2, unofficial].
6.  **Termination:** Densify, prune, and opacity-reset processes stop at iteration 15,000 [S2, unofficial].

**Parameters:**
*   $\lambda_l$ (L1 loss weight) = 0.01 [S2, unofficial].
*   $\lambda_s$ (SSIM loss weight) = 1.0 [S2, unofficial].
*   $T_s$ (Scale threshold) = 10.0 [S2, unofficial].
*   $T_r$ (Rotation threshold) = 0.008 [S2, unofficial].

**Pitfalls:**
*   **Nearest-Triangle Sampling:** Using nearest-triangle sampling for deformation (as in INSTA) causes unstable sampling in canonical space and strong noise in complex geometries like the eye region [S2, unofficial].
*   **Disabling Walking on Triangle:** Disabling this mechanism and clipping UV values causes Gaussians to stick and pile up on mesh triangle boundaries, degrading PSNR, SSIM, and LPIPS [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_splatting_avatar(mesh, video_frames, total_iterations=30000):
    # Initialize Gaussians on the driving mesh surface in tangent space [S1, unofficial][S2, unofficial]
    gaussians = initialize_gaussians_on_mesh(mesh)

    for iteration in range(1, total_iterations + 1):
        pose = get_current_pose(video_frames, iteration)
        rendered_image = render_gaussians(gaussians, pose)
        ground_truth = video_frames[iteration]

        # Compute loss with λl=0.01, λs=1.0 [S2, unofficial]
        loss = 0.01 * l1_loss(rendered_image, ground_truth) + 1.0 * ssim_loss(rendered_image, ground_truth)

        # Backpropagate and update Gaussian parameters [G]
        backprop_and_update(gaussians, loss)

        # Densify, prune, and walking on triangle every 100 iterations from 600 to 15000 [S2, unofficial]
        if 600 <= iteration <= 15000 and iteration % 100 == 0:
            densify_and_prune(gaussians)
            walking_on_triangle(gaussians, mesh)

        # Opacity reset every 3000 iterations, stopping at 15000 [S2, unofficial]
        if iteration <= 15000 and iteration % 3000 == 0:
            for g in gaussians:
                g.opacity = 0.0

    return gaussians

def initialize_gaussians_on_mesh(mesh):
    # Create Gaussians on mesh vertices/triangles with tangent space orientation [S1, unofficial]
    return [Gaussian(pos=tri.center, rot=tri.tangent_basis, scale=1.0, color=[0.5,0.5,0.5], opacity=1.0) for tri in mesh.triangles]

def get_current_pose(video_frames, iteration):
    return video_frames[iteration].pose

def render_gaussians(gaussians, pose):
    # Project 3D Gaussians to 2D using camera pose, sort by depth, alpha-blend quad primitives [G]
    projected = [g.project(pose) for g in gaussians]
    projected.sort(key=lambda p: p.depth)
    return alpha_blend(projected)

def backprop_and_update(gaussians, loss):
    # Standard gradient descent step on Gaussian attributes [G]
    for g in gaussians:
        g.pos -= 0.001 * grad(loss, g.pos)
        g.opacity -= 0.001 * grad(loss, g.opacity)
        # ... other attributes

def densify_and_prune(gaussians):
    # Standard 3DGS clone/split/prune based on screen-space gradient and opacity thresholds [G]
    # Follows original 3DGS implementation [S2, unofficial]
    pass

def walking_on_triangle(gaussians, mesh):
    # Project Gaussians to mesh surface to maintain alignment [S2, unofficial]
    for g in gaussians:
        g.pos = mesh.project_to_surface(g.pos)

def l1_loss(a, b):
    return torch.mean(torch.abs(a - b))

def ssim_loss(a, b):
    return 1.0 - torch_ssim(a, b)
```

## Subtopics

### GauHuman
Redesigns densification primitives for full-body human dynamics [G]. Choose for full-body avatars requiring dynamic adaptation. [Link](9198-gauhuman.md)

### GaussianBody
Focuses on full-body avatar reconstruction [G]. Choose for body capture over head-only methods. [Link](9209-gaussianbody.md)

### WildGaussians
Handles dynamic scenes with wild Gaussians [G]. Choose for unstructured outdoor or highly dynamic environments. [Link](6064-wildgaussians.md)

## Operating characteristics
*   **Performance:** Over 300 FPS on NVIDIA RTX 3090 GPU [S2, unofficial].
*   **Quality:** On head avatar dataset, Ours+FLAME achieves PSNR 28.19, SSIM 0.931, LPIPS 0.063; Ours+NHA achieves PSNR 28.86, SSIM 0.931, LPIPS 0.060 [S2, unofficial].
*   **Comparison:** Outperforms FLARE in photometric quality and rendering efficiency, though FLARE focuses more on accurate geometry and materials [S2, unofficial].
*   **Limitations:** Does not focus on accurate geometry and materials reconstruction compared to mesh-based approaches like FLARE [S2, unofficial].

## Background
SplattingAvatar was introduced as a method for realistic real-time human avatars using mesh-embedded Gaussian Splatting [S2, unofficial]. It builds on the SMPL-X rig and embeds Gaussians in mesh tangent space [S1, unofficial]. It addresses issues in previous methods like INSTA by avoiding nearest-triangle sampling noise [S2, unofficial].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] SplattingAvatar, https://arxiv.org/abs/2403.05087, fetched 2026-10-27 (unofficial)
