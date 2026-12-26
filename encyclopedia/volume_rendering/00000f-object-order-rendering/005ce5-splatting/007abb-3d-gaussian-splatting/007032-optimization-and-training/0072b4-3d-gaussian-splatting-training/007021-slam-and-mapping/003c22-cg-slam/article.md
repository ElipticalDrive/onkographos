# CG-SLAM
## Overview
CG-SLAM is a SLAM and mapping method for 3D Gaussian Splatting that introduces an uncertainty map into the training process based on the rendered depth to improve reconstruction quality [S1].
## How it works
Inputs: Not given in the sources [S1].
Outputs: Not given in the sources [S1].
Data Structures: Not given in the sources [S1].
Steps:
1. Render the current set of 3D Gaussians to generate a depth map and an RGB image for the current camera view [G].
2. Compute an uncertainty map from the rendered depth [S1].
3. Integrate the uncertainty map into the training process to modulate the optimization [S1].
4. Update the Gaussian parameters and camera poses via gradient descent [G].
5. Perform adaptive Gaussian management (splitting, cloning, pruning) based on opacity and position criteria to maintain representation fidelity [G].
The exact formulas for deriving the uncertainty map from the rendered depth, the specific loss weighting function, and the optimization hyperparameters are not given in the sources [S1].
Pseudocode:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def standard_3dgs_render(gaussians, camera_pose):
    # Standard 3DGS rasterization: project Gaussians, sort by depth, composite
    projected_depth = 0.0
    projected_rgb = [0.0, 0.0, 0.0]
    return projected_depth, projected_rgb

def compute_uncertainty_from_depth(depth_map):
    # Formula not specified in sources [S1]
    return depth_map  # Placeholder for actual uncertainty computation

def compute_rgb_loss(rendered_rgb, gt_rgb):
    # Standard 3DGS photometric loss
    return 0.8 * ssim(rendered_rgb, gt_rgb) + 0.2 * l1(rendered_rgb, gt_rgb)

def apply_uncertainty_weight(loss, uncertainty_map):
    # Exact weighting function not specified in sources [S1]
    return loss * uncertainty_map

def update_parameters(gaussians, camera_pose, loss):
    # Standard gradient descent step
    pass

def adaptive_gaussian_management(gaussians):
    # Standard 3DGS splitting/cloning/pruning based on opacity thresholds
    return gaussians

def cg_slam_step(gaussians, camera_pose, gt_image, gt_depth):
    rendered_depth, rendered_image = standard_3dgs_render(gaussians, camera_pose)
    uncertainty_map = compute_uncertainty_from_depth(rendered_depth)
    rgb_loss = compute_rgb_loss(rendered_image, gt_image)
    weighted_loss = apply_uncertainty_weight(rgb_loss, uncertainty_map)
    update_parameters(gaussians, camera_pose, weighted_loss)
    gaussians = adaptive_gaussian_management(gaussians)
    return gaussians, camera_pose
```
## Operating characteristics
Time and memory complexity: Not given in the sources [S1].
Measured performance: The method greatly improves the reconstruction quality [S1].
Strengths: The explicit geometry representation provided by 3DGS enables flexible reprojection to alleviate the misalignment between different viewpoints, leading to better reconstruction compared to NeRF-based methods [S1]. The real-time rendering feature of 3DGS makes neural-based SLAM methods more applicable [S1].
Limitations: Not given in the sources [S1].
When to use: Not given in the sources [S1].
When not: Not given in the sources [S1].
## Background
Origin: CG-SLAM is cited in the context of recent advances in 3D Gaussian Splatting [S1]. The specific authors and year are not provided in the text, only the citation number [189] [S1].
History: It is part of the evolution of neural-based SLAM methods, building on the real-time rendering and explicit geometry advantages of 3D Gaussian Splatting over NeRF-based methods [S1].
Usage: Based on the reconstructed map by SLAM-based methods, tasks in robotics like relocalization, navigation, 6D pose estimation, multi-sensor calibration, and manipulation can be performed efficiently [S1].
## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
