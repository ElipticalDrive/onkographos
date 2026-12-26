# Error-Driven 2D Gaussian Training

Also called: 2D Gaussian Initialization, Image Space Optimization

## Overview
Error-Driven 2D Gaussian Training is a densification strategy that initializes new 3D Gaussian primitives by first optimizing 2D Gaussian kernels in image space using a differentiable rasterizer, then back-projecting them into 3D world space [S1, unofficial]. It addresses the difficulty of reconstructing complex specular radiance and high-frequency details by leveraging pre-rendered images as fixed backgrounds during the initialization phase [S1, unofficial]. Unlike standard densification which adds 3D primitives directly, this method operates in the 2D image domain to align with pixel-level errors before mapping back to 3D [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Rendered images $I = \{I_i\}_{i=1}^M$ and depth maps $D = \{D_i\}_{i=1}^M$ from standard 3DGS training views; total number of supplementary Gaussians to add; loss weights $\lambda_{SSIM}$ [S1, unofficial].
*   **Outputs:** A set of new 3D Gaussian primitives (position, scale, rotation, opacity, color) initialized from the optimized 2D kernels [S1, unofficial].

**Data Structures**
Each 2D Gaussian primitive is defined by the parameter set $\{x, \alpha, c, d, r, s\}_{2D}$ [S1, unofficial]:
*   $x \in \mathbb{R}^2$: Image-space coordinates $(u, v)$ [S1, unofficial].
*   $\alpha \in [0, 1]$: Opacity [S1, unofficial].
*   $c$: Color coefficients [S1, unofficial].
*   $d \in \mathbb{R}$: Depth value used for rendering-order sorting [S1, unofficial].
*   $r \in \mathbb{R}$: Rotation angle between the primary axis and the image y-axis [S1, unofficial].
*   $s \in \mathbb{R}^2$: Scale along the two principal axes in image space [S1, unofficial].

**Steps**
1.  **Pre-rendering:** Obtain the set of rendered images $I$ and corresponding depth maps $D$ from the current state of standard 3DGS training [S1, unofficial].
2.  **Allocation:** Predefine the total number of supplementary Gaussians for the scene [S1, unofficial]. Allocate these across the $M$ training views proportional to their respective rendering loss values, such that higher-loss views receive more kernels [S1, unofficial].
3.  **Initialization:** For each view, initialize new 2D Gaussian kernels [S1, unofficial]:
    *   **Position:** Sample pixel coordinates $(u, v)$ using multinomial sampling with probability $p(u, v)$ [S1, unofficial]:
        $$p(u, v) \propto \left[ (1 - \lambda_{SSIM}) L_1(u, v) + \lambda_{SSIM} L_{SSIM}(u, v) \right]^2$$
        where $L_1$ and $L_{SSIM}$ are the pixel-wise $L_1$ and Structural Similarity losses, and $\lambda_{SSIM}$ is the weight matching the original 3DGS paper [S1, unofficial].
    *   **Color:** Sample the color $c$ from the current rendered image $I_i$ at the mean position $(u, v)$ [S1, unofficial].
    *   **Opacity:** Assign minimal initial opacity $\alpha$ to mitigate perturbation from newly added kernels [S1, unofficial].
    *   **Scale/Rotation:** Initialize $s$ and $r$ to small default values [G].
4.  **Optimization:** Overlay the supplementary 2D Gaussians on the image [S1, unofficial]. Optimize their parameters $\{x, \alpha, c, d, r, s\}_{2D}$ using a differentiable rasterizer that emulates 3DGS rendering [S1, unofficial]. The key difference from standard training is using the pre-rendered image $I_i$ as a fixed background rather than a uniform or empty background [S1, unofficial].
5.  **Depth Update:** During optimization, update each primitive’s depth $d$ via nearest-neighbor sampling on the pre-rendered depth map $D_i$ using the primitive's current image-space coordinates $x$ [S1, unofficial].
6.  **Augmentation and Pruning:** Periodically augment the kernel set by introducing 20% new primitives at fixed intervals [S1, unofficial]. Prune primitives that exhibit excessive transparency or occupy insufficient pixels [S1, unofficial].
7.  **Depth Map Rendering:** During rasterization, depth values are computed at points where transmittance first drops below 0.5 to ensure correct rendering order [S1, unofficial]. This represents positions where 3D Gaussians attain maximal response along camera rays [S1, unofficial].
8.  **Back-projection:** After optimization, back-project the 2D primitives into world space to serve as initializations for new 3D Gaussians [S1, unofficial]. This involves foreground-background separation through point cloud clustering, determination of 3D Gaussian rotations and scales via Weighted Principal Component Analysis (WPCA), and final calibration of the scales [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_l1_loss_map(rendered, target=None):
    if target is None: target = np.zeros_like(rendered)
    return np.abs(rendered - target)

def compute_ssim_map(rendered, target=None):
    if target is None: target = np.zeros_like(rendered)
    return np.ones_like(rendered) # [G] Standard SSIM computation

def multinomial_sample(prob_map, count):
    flat_probs = prob_map.flatten()
    flat_probs = flat_probs / flat_probs.sum()
    indices = np.random.choice(len(flat_probs), size=count, p=flat_probs)
    return np.unravel_index(indices, prob_map.shape)

class Gaussian2D:
    def __init__(self, x, alpha, c, d, r, s):
        self.x = x; self.alpha = alpha; self.c = c; self.d = d; self.r = r; self.s = s
        self.pixel_coverage = 0

class Gaussian3D:
    def __init__(self, p, s, q, alpha, c):
        self.p = p; self.s = s; self.q = q; self.alpha = alpha; self.c = c

def nearest_neighbor_sample(depth_map, coords):
    u, v = coords
    h, w = depth_map.shape
    u = int(np.clip(u, 0, w-1))
    v = int(np.clip(v, 0, h-1))
    return depth_map[v, u]

def alpha_composite_2d_gaussians(gaussians, background):
    sorted_g = sorted(gaussians, key=lambda g: g.d, reverse=True)
    out = background.copy()
    for g in sorted_g:
        out = out * (1 - g.alpha) + g.c * g.alpha
    return out

def compute_gradients(rendered, target, gaussians):
    # [G] Standard automatic differentiation or finite differences
    return {g: {p: np.zeros_like(getattr(g, p)) for p in ['x','alpha','c','d','r','s']} for g in gaussians}

def sgd_step(param, grad, lr):
    param -= lr * grad

def unproject_pixel(uv, depth, intrinsics, pose):
    # [G] Standard inverse projection matrix multiplication
    return np.array([0, 0, 0])

def cluster_point_cloud(points):
    # [G] Standard clustering (e.g., DBSCAN or simple bounding box)
    return points

def weighted_pca(points):
    # [G] Standard PCA on covariance matrix
    return np.array([0,0,1]), np.array([1,1,1])

def calibrate_scale(scale):
    return scale # [G] Standard scale calibration

def error_driven_2d_training(rendered_images, depth_maps, total_supplementary_gaussians, lambda_ssim, intervals, num_optimization_steps, camera_intrinsics, camera_pose):
    M = len(rendered_images)
    view_losses = []
    for I_i in rendered_images:
        L1_map = compute_l1_loss_map(I_i)
        SSIM_map = compute_ssim_map(I_i)
        loss_map = (1 - lambda_ssim) * L1_map + lambda_ssim * SSIM_map
        view_losses.append(loss_map.sum())
    total_loss = sum(view_losses)
    allocations = [int(total_supplementary_gaussians * loss / total_loss) for loss in view_losses]

    new_3d_gaussians = []

    for view_idx in range(M):
        I_i = rendered_images[view_idx]
        D_i = depth_maps[view_idx]
        count = allocations[view_idx]

        L1_map = compute_l1_loss_map(I_i)
        SSIM_map = compute_ssim_map(I_i)
        loss_map = (1 - lambda_ssim) * L1_map + lambda_ssim * SSIM_map
        prob_map = loss_map ** 2
        prob_map = prob_map / prob_map.sum()

        positions = multinomial_sample(prob_map, count)

        gaussians_2d = []
        for pos in positions:
            g = Gaussian2D(
                x=pos,
                alpha=0.01,
                c=I_i[pos[0], pos[1]],
                d=nearest_neighbor_sample(D_i, pos),
                r=0.0,
                s=[0.1, 0.1]
            )
            gaussians_2d.append(g)

        for step in range(num_optimization_steps):
            for g in gaussians_2d:
                g.d = nearest_neighbor_sample(D_i, g.x)

            rendered = alpha_composite_2d_gaussians(gaussians_2d, I_i)
            L1_map = compute_l1_loss_map(rendered)
            SSIM_map = compute_ssim_map(rendered)
            loss = (1 - lambda_ssim) * L1_map.mean() + lambda_ssim * SSIM_map.mean()

            grads = compute_gradients(rendered, I_i, gaussians_2d)
            for g in gaussians_2d:
                sgd_step(g.x, grads[g].x, 0.01)
                sgd_step(g.alpha, grads[g].alpha, 0.01)
                sgd_step(g.c, grads[g].c, 0.01)
                sgd_step(g.d, grads[g].d, 0.01)
                sgd_step(g.r, grads[g].r, 0.01)
                sgd_step(g.s, grads[g].s, 0.01)

            if step % intervals == 0:
                new_count = int(len(gaussians_2d) * 0.2)
                composite = alpha_composite_2d_gaussians(gaussians_2d, I_i)
                L1_map = compute_l1_loss_map(composite)
                SSIM_map = compute_ssim_map(composite)
                loss_map = (1 - lambda_ssim) * L1_map + lambda_ssim * SSIM_map
                prob_map = loss_map ** 2
                prob_map = prob_map / prob_map.sum()
                new_positions = multinomial_sample(prob_map, new_count)
                for pos in new_positions:
                    g = Gaussian2D(
                        x=pos,
                        alpha=0.01,
                        c=I_i[pos[0], pos[1]],
                        d=nearest_neighbor_sample(D_i, pos),
                        r=0.0,
                        s=[0.1, 0.1]
                    )
                    gaussians_2d.append(g)

            gaussians_2d = [g for g in gaussians_2d if g.alpha > 0.05 and g.pixel_coverage > 2]

        for g in gaussians_2d:
            p_3d = unproject_pixel(g.x, g.d, camera_intrinsics, camera_pose)
            cluster = cluster_point_cloud([p_3d])
            rot, scale = weighted_pca(cluster)
            scale = calibrate_scale(scale)
            g_3d = Gaussian3D(p_3d, scale, rot, alpha=0.5, c=g.c)
            new_3d_gaussians.append(g_3d)

    return new_3d_gaussians
```

**Edge Cases and Pitfalls**
*   **Depth Computation:** The method relies on depth values computed where transmittance drops below 0.5 during rasterization [S1, unofficial].
*   **Perturbation:** New Gaussians must have minimal opacity to avoid disrupting the existing render during initialization [S1, unofficial].
*   **Loss Computation:** The probability distribution $p(u,v)$ depends on accurate $L_1$ and $SSIM$ maps [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Adds a per-view optimization phase for supplementary Gaussians [S1, unofficial].
*   **Memory Complexity:** Requires storing additional 2D Gaussian parameters and intermediate depth maps during the optimization phase [S1, unofficial].
*   **Strengths:** Effective for reconstructing complex specular radiance and high-frequency details that standard 3DGS initialization may miss [S1, unofficial].
*   **Limitations:** Requires pre-rendered images and depth maps; adds computational overhead during the training phase [S1, unofficial].

## Background
This method was proposed in "Augmented Radiance Field: A General Framework for Enhanced Gaussian Splatting" [S1, unofficial]. It builds on the standard 3DGS representation and differentiable rendering pipeline [S1, unofficial].

## Sources
[S1] Augmented Radiance Field: A General Framework for Enhanced Gaussian Splatting, https://doi.org/10.48550/arXiv.2602.19916, fetched 2026-10-30 (unofficial)
