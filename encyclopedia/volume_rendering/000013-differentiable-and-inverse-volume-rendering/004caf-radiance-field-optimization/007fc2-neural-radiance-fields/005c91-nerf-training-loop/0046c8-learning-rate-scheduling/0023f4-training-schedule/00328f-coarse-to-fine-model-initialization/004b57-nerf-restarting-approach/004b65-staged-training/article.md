# Staged Training

Also called: Staged Pose-NeRF Refinement

## Overview
Staged Training is a two-phase optimization procedure for joint camera pose and radiance field estimation, designed to prevent the convergence to blurry geometries common in simultaneous optimization [S1]. It separates the refinement of camera poses from the detailed training of the fine radiance field, ensuring the fine network learns sharp geometry from registered poses and a pre-trained coarse network [S1].

## How it works
**Inputs:** Initial camera poses $P_i$ (potentially noisy) [G], corresponding input images $I_i$ [G], coarse network $F_{\theta_c}$ [S1], and fine network $F_{\theta_f}$ [S1].

**Data Structures:** Pose estimates $P_i$ for each view $i$ [G], neural network parameters $\theta_c$ and $\theta_f$ [S1].

**Steps:**
1. **Stage 1 (Pose Refinement):** Optimize camera poses $P_i$ while training only the coarse network $F_{\theta_c}$ [S1]. The fine network parameters $\theta_f$ are not trained or are ignored [S1]. This stage aligns the camera poses with the scene geometry approximated by the coarse network [S1].
2. **Stage 2 (Joint Refinement):** Freeze the camera poses $P_i$ obtained from Stage 1 [S1]. Train both the coarse network $F_{\theta_c}$ and the fine network $F_{\theta_f}$ jointly [S1]. The poses remain fixed during this phase [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Inputs: initial poses P, images I, coarse network F_c, fine network F_f
# Stage 1: Refine poses while training coarse network
for step in range(stage1_steps):  # Not given in the sources
    # Standard volume rendering using coarse network and current poses
    rendered = render(F_c, P, rays)  # Not given in the sources
    # Compute loss against input images
    loss = compute_loss(rendered, I)  # Not given in the sources
    # Gradient update for poses and coarse network parameters
    P = P - lr * grad(loss, P)
    theta_c = theta_c - lr * grad(loss, theta_c)

# Stage 2: Freeze poses, train coarse and fine networks jointly
for step in range(stage2_steps):  # Not given in the sources
    # Standard volume rendering combining coarse and fine outputs with frozen poses
    rendered = render_combined(F_c, F_f, P, rays)  # Not given in the sources
    # Compute loss against input images
    loss = compute_loss(rendered, I)  # Not given in the sources
    # Gradient update for network parameters only; poses remain fixed
    theta_c = theta_c - lr * grad(loss, theta_c)
    theta_f = theta_f - lr * grad(loss, theta_f)
```

**Parameters:** Number of steps for Stage 1 and Stage 2: Not given in the sources [S1]. Learning rate and loss function details: Not given in the sources [G].

**Edge Cases and Pitfalls:** Jointly training poses with both coarse and fine MLPs without staging leads to slightly blurry surfaces due to the exploration of the pose space [S1]. The method is effective even with noisy initial poses; on DTU with 3 views and 15% initial additive Gaussian noise, it achieves PSNR 17.58 (18.62 masked), SSIM 0.71 (0.82 masked), LPIPS 0.26 (0.13 masked), and DE 1.81 [S1].

## Subtopics

### [Two-stage Training for Deformable NeRF](21743-two-stage-training-for-deformable-nerf.md)
A training process designed to reduce GPU memory usage and enhance training speed by separating mesh initialization from refinement. It differs from single-stage training by first constructing a sparse, occupancy-aware coarse mesh and then refining it, whereas single-stage methods initialize with a dense, uniform grid regardless of scene occupancy.

## Operating characteristics
*   **Strengths:** Prevents blurry surfaces by allowing the fine network to learn sharp geometry from frozen, registered poses and a pre-trained coarse network [S1]. Improves PSNR and SSIM metrics compared to joint training of poses with both coarse and fine MLPs [S1].
*   **Limitations:** Requires two distinct phases of optimization [S1].
*   **Performance:** On DTU dataset with 3 views and noisy poses, achieves PSNR 17.58, SSIM 0.71, LPIPS 0.26, and DE 1.81 [S1].

## Background
Staged Training was introduced in the context of joint pose-NeRF training to address the issue of blurry surfaces when optimizing poses and radiance fields simultaneously [S1]. It is part of the SPARF method (Neural Radiance Fields from Sparse and Noisy Poses) [S1].

## Sources
[S1] SPARF: Neural Radiance Fields from Sparse and Noisy Poses, https://doi.org/10.1109/cvpr52729.2023.00408, fetched 2026-10-26
