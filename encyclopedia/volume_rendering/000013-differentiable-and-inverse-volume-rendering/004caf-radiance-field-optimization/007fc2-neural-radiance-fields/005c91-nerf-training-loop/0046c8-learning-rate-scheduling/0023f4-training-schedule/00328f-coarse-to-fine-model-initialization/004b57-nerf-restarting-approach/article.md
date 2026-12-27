# NeRF Restarting Approach

Also called: Joint Pose-NeRF Refinement with Restart, Pose-Constrained NeRF Restart

## Overview
The NeRF Restarting Approach is a training schedule for joint camera pose and radiance field optimization that re-initializes the coarse and fine MLPs from scratch after the camera poses have converged [S1]. Unlike [Staged Training](12984-staged-training.md), which freezes the poses but retains the learned network weights, this method discards the MLP weights to remove artifacts learned during the joint pose optimization phase [S1].

## How it works
**Inputs:** set of training images, initial camera poses (potentially noisy), coarse and fine multi-layer perceptrons (MLPs) [S1].
**Outputs:** optimized camera poses, trained coarse and fine MLPs [S1].
**Data structures:** Not given in the sources.
**Steps:**
1. **Joint Optimization Phase**: Train the coarse and fine MLPs jointly with the camera poses [S1]. The poses are updated to minimize the rendering loss [G]. This continues until the pose estimates converge [S1].
2. **Freezing and Re-initialization**: Once pose convergence is reached, freeze the optimized camera poses [S1]. Discard the current weights of both the coarse and fine MLPs [S1]. Re-initialize both MLPs from scratch [S1].
3. **Fine-Tuning Phase**: Train the re-initialized coarse and fine MLPs from scratch using the fixed, optimized poses [S1]. No pose updates occur in this phase [S1].
**Formulas:** Not given in the sources.
**Parameters:**
* Convergence Criterion: The threshold for determining when poses have converged is not explicitly defined in the sources [S1].
* Re-initialization: The specific initialization method for the MLP weights is not explicitly defined in the sources [S1].
**Edge cases and pitfalls:** Not given in the sources.
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nerf_restarting(images, initial_poses, coarse_mlp, fine_mlp, max_iter_joint, max_iter_fine, convergence_tol, lr):
    # Phase 1: Joint Optimization
    poses = initial_poses
    poses_prev = poses
    for i in range(max_iter_joint):
        rays = generate_rays_from_images_and_poses(images, poses) # Not given in the sources.
        coarse_color, coarse_depth = forward_pass_coarse(rays, poses, coarse_mlp) # Not given in the sources.
        fine_color, fine_depth = forward_pass_fine(rays, poses, fine_mlp) # Not given in the sources.
        loss = sum((c - t)**2 for c, t in zip(coarse_color, images)) / len(images)
        poses = poses - lr * compute_gradient(poses, loss) # Not given in the sources.
        coarse_mlp = coarse_mlp - lr * compute_gradient(coarse_mlp, loss) # Not given in the sources.
        fine_mlp = fine_mlp - lr * compute_gradient(fine_mlp, loss) # Not given in the sources.
        if norm(poses - poses_prev) < convergence_tol:
            break
        poses_prev = poses

    # Phase 2: Freezing and Re-initialization
    frozen_poses = poses
    coarse_mlp = initialize_weights(coarse_mlp) # Not given in the sources.
    fine_mlp = initialize_weights(fine_mlp)     # Not given in the sources.

    # Phase 3: Fine-Tuning with Fixed Poses
    for i in range(max_iter_fine):
        rays = generate_rays_from_images_and_poses(images, frozen_poses) # Not given in the sources.
        coarse_color, coarse_depth = forward_pass_coarse(rays, frozen_poses, coarse_mlp) # Not given in the sources.
        fine_color, fine_depth = forward_pass_fine(rays, frozen_poses, fine_mlp) # Not given in the sources.
        loss = sum((c - t)**2 for c, t in zip(coarse_color, images)) / len(images)
        coarse_mlp = coarse_mlp - lr * compute_gradient(coarse_mlp, loss) # Not given in the sources.
        fine_mlp = fine_mlp - lr * compute_gradient(fine_mlp, loss) # Not given in the sources.

    return frozen_poses, coarse_mlp, fine_mlp
```

## Subtopics

### [Staged Training](12984-staged-training.md)
Staged Training is a two-phase optimization procedure for joint camera pose and radiance field estimation, designed to prevent the convergence to blurry geometries common in simultaneous optimization. It separates the refinement of camera poses from the detailed training of the fine radiance field, ensuring the fine network learns sharp geometry from registered poses and a pre-trained coarse network.

## Operating characteristics
* Performance: On the DTU dataset with 3 views and 15% initial additive Gaussian noise, the restarting approach achieves a PSNR of 17.80 (19.07 masked), SSIM of 0.72 (0.83 masked), LPIPS of 0.25 (0.12 masked), and Depth Error (DE) of 1.84 [S1].
* Strengths: Removes artifacts learned during the pose optimization phase that might persist in staged training [S1]. It was found to be the best alternative in comparative studies [S1].
* Limitations: Not given in the sources.
* When to use: Not given in the sources.

## Background
The NeRF Restarting Approach is described in the context of optimizing Neural Radiance Fields from sparse and noisy poses [S1]. It is presented as an improvement over staged training to mitigate artifacts that persist when network weights are retained after pose convergence [S1]. The approach was also identified as the best alternative in prior work [S1].

## Sources
[S1] SPARF: Neural Radiance Fields from Sparse and Noisy Poses, https://doi.org/10.1109/cvpr52729.2023.00408, fetched 2026-10-26
