# SemGauss-SLAM

Also called: SGS-SLAM, NEDS-SLAM

## Overview
SemGauss-SLAM is a simultaneous localization and mapping (SLAM) method that integrates semantic information into the 3D Gaussian Splatting pipeline [S1]. It addresses geometric ambiguity in SLAM by distilling 2D semantic information into the 3D Gaussian representation [S2, unofficial]. Unlike standard 3DGS which optimizes only for photometric consistency, SemGauss-SLAM incorporates semantic priors to guide the reconstruction process [S1]. It builds on [Semantic-aware mapping](12053-semantic-aware-mapping.md) by combining photometric and semantic losses to jointly optimize Gaussian parameters and camera poses.

## How it works
**Inputs:** A sequence of RGB-D frames and corresponding 2D semantic masks obtained from 2D segmentation methods or dataset annotations [S1].
**Outputs:** A set of 3D Gaussians with optimized parameters (position, scale, rotation, opacity, color, semantics) and camera poses [S2, unofficial].
**Data Structures:** Not given in the sources.
**Optimization Steps:**
1. **Initialization:** Not given in the sources.
2. **Rendering & Distillation:** Distill 2D semantic information from segmentation methods or dataset annotations into the 3D Gaussians [S1].
3. **Loss Calculation:** Compute the total loss $\mathcal{L} = \mathcal{L}_{rgb} + \lambda_{sem} \mathcal{L}_{sem}$, where $\mathcal{L}_{rgb}$ is the photometric reconstruction loss, $\lambda_{sem}$ is the semantic loss weight, and $\mathcal{L}_{sem}$ measures the discrepancy between rendered semantic features and 2D semantic masks [S2, unofficial].
4. **Backpropagation and Update:** Compute gradients of $\mathcal{L}$ with respect to all Gaussian parameters and camera poses, then update them [S2, unofficial].
5. **Adaptive Control:** Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sem_gauss_slam_step(gaussians, camera_pose, rgb_image, semantic_mask, lambda_sem):
    # 1. Render RGB and semantic features by splatting 3D Gaussians onto the 2D plane [G]
    H, W = rgb_image.shape[:2]
    rendered_rgb = zeros((H, W, 3))
    rendered_sem = zeros((H, W, C))
    for g in gaussians:
        uv = project_3d_to_2d(g.position, camera_pose)
        if uv is within image bounds:
            weight = g.opacity * exp(-0.5 * dot(uv - g.center, g.covariance_inv @ (uv - g.center)))
            rendered_rgb += weight * g.color
            rendered_sem += weight * g.semantics
    rendered_sem = rendered_sem / sum(rendered_sem, axis=-1, keepdims=True)
    
    # 2. Compute photometric reconstruction loss [G]
    loss_rgb = sum((rendered_rgb - rgb_image) ** 2) / (H * W * 3)
    
    # 3. Compute semantic loss [G]
    # Cross-entropy between rendered semantic probabilities and ground truth mask
    loss_sem = -sum(log(rendered_sem[range(H), range(W), semantic_mask])) / (H * W)
    
    # 4. Total loss: L = L_rgb + lambda_sem * L_sem [S2, unofficial]
    total_loss = loss_rgb + lambda_sem * loss_sem
    
    # 5. Backpropagate and update Gaussian parameters and camera poses [S2, unofficial]
    gradients = compute_gradients(total_loss)
    for param in gaussians.parameters() + camera_pose.parameters():
        param -= 0.001 * gradients[param]
        
    # 6. Adaptive control for Gaussian splitting and pruning [G]
    # Standard 3DGS adaptive control based on opacity and gradient magnitude
    gaussians = apply_adaptive_control(gaussians)
    
    return gaussians, camera_pose
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Improves reconstruction quality and enables downstream robotics tasks like relocalization, navigation, 6D pose estimation, multi-sensor calibration, and manipulation [S1].
- **Limitations:** Relies on the quality of 2D semantic segmentation; errors in 2D labels can propagate to 3D. Not given in the sources.

## Background
SemGauss-SLAM (also referred to as SGS-SLAM or NEDS-SLAM) is introduced in recent advances in 3D Gaussian Splatting for SLAM [S1]. It builds upon the foundation of 3DGS and integrates semantic information to address limitations in pure geometric reconstruction [S2, unofficial]. The method is part of a family of SLAM-based approaches that reconstruct maps for efficient robotic tasks [S1].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
