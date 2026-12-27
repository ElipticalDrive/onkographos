# GS-SLAM
## Overview
GS-SLAM is a Simultaneous Localization and Mapping (SLAM) method that reconstructs 3D scenes and estimates camera poses using 3D Gaussian Splatting [S1]. It distinguishes itself from sibling methods by employing an adaptive 3D Gaussian expanding strategy that dynamically adds new Gaussians and deletes unreliable ones based on captured depth and rendered opacity, rather than using fixed densification masks or view-independent colors [S1][S2, unofficial].
## How it works
**Inputs and Outputs:** Not specified in the sources.
**Data Structures:** The scene representation follows the family standard of $N$ 3D Gaussians [Parent](22161-slam-and-tracking.md).
**Numbered Steps:**
1. **Adaptive Expanding:** Add new 3D Gaussians to the training stage using an adaptive strategy [S1][S2, unofficial].
2. **Unreliable Deletion:** Delete unreliable Gaussians using captured depths and rendered opacity values [S1][S2, unofficial].
**Formulas:** Not specified in the sources.
**Parameters:** Not specified in the sources.
**Edge Cases and Pitfalls:** Not specified in the sources.
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gs_slam_loop(frames, initial_gaussians):
    gaussians = initial_gaussians
    for frame in frames:
        # 1. Project Gaussians to 2D and render via differentiable alpha blending [G]
        rendered_depth, rendered_opacity = project_and_rasterize(gaussians, frame.camera_pose)
        
        # 2. Compute loss combining photometric and geometric terms [G]
        loss = compute_loss(rendered_depth, rendered_opacity, frame)
        
        # 3. Optimize Gaussian parameters and camera pose via gradient descent [G]
        gaussians, frame.camera_pose = optimize(loss, gaussians, frame.camera_pose)
        
        # 4. Adaptive expanding: add new Gaussians to training stage [S1][S2, unofficial]
        # Source does not specify the exact adaptive criteria or expansion algorithm.
        
        # 5. Delete unreliable Gaussians using captured depths and rendered opacity [S1][S2, unofficial]
        # Source does not specify the exact filtering thresholds or deletion algorithm.
        
    return gaussians, frame.camera_pose

def project_and_rasterize(gaussians, pose):
    # Differentiable volume rendering (alpha blending) [G]
    return projected_depth, projected_opacity

def compute_loss(depth, opacity, frame):
    # Standard L1/LPIPS and depth error combination [G]
    return frame.rgb_diff + frame.depth_diff

def optimize(loss, params, pose):
    # Gradient descent update [G]
    return params, pose
```
## Operating characteristics
**Performance:** On the Replica dataset, GS-SLAM achieves a PSNR of 31.56, SSIM of 0.97, and LPIPS of 0.094 [S1]. This is competitive with other SLAM methods such as Co-SLAM (PSNR 30.24) but lower than SplaTAM (PSNR 34.11) and GaussianSplattingSLAM (PSNR 38.90) [S1].
**Complexity:** Not specified in the sources.
**Strengths and Limitations:** Adaptive expansion allows for dynamic scene reconstruction and efficient memory usage by removing unreliable Gaussians [S1][S2, unofficial]. Performance is lower than some sibling methods like GaussianSplattingSLAM [S1].
## Background
GS-SLAM is cited as reference [180] in the survey "Recent advances in 3D Gaussian splatting" [S1].
## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
