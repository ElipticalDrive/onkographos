# Test-time Pose Refinement

Also called: Camera Pose Delta Optimization

## Overview
Test-time pose refinement is a post-processing optimization step applied to a fixed 3D reconstruction to correct inaccuracies in the estimated camera poses of held-out views [S1, unofficial]. It addresses the problem where initial pose estimates are misaligned by a few pixels, causing rendering artifacts despite correct underlying geometry [S1, unofficial]. It differs from training-time pose optimization (e.g., [BARF](15954-barf.md)) by freezing the scene representation entirely, isolating the improvement in metrics to pose alignment rather than reconstruction quality [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A frozen 3D scene representation and a set of held-out target images with their initial coarse camera poses $P_i$ [G].
*   **Output:** Refined camera poses $P'_i$ for each held-out view [G].

**Data Structures:**
*   **Scene Representation:** Frozen parameters with no gradients flowing into this structure [G].
*   **Pose Delta:** A learnable parameter vector $\delta_i$ for each held-out camera $i$, representing the adjustment to the initial pose [G].

**Algorithm:**
For each held-out camera $i$:
1.  Initialize the learnable pose delta $\delta_i$ to zero [G].
2.  Define the refined pose $P'_i(\delta_i)$ by applying the delta to the initial pose $P_i$ [G].
3.  Render the image $I_{render}$ from $P'_i(\delta_i)$ using the frozen scene [G].
4.  Compute a loss $L$ between $I_{render}$ and the target image $I_{target}$ [G].
5.  Optimize $\delta_i$ using gradient descent to minimize $L$, keeping the scene parameters constant [G].
6.  Repeat for a fixed number of steps [S1, unofficial].

**Parameters:**
*   **Optimization Steps:** 400 steps per camera [S1, unofficial].
*   **Learning Rate:** Not given in the sources [G].
*   **Optimizer:** Not given in the sources [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def test_time_pose_refinement(scene, held_out_views, optimization_steps=400, lr=1e-3):
    refined_poses = []
    for view in held_out_views:
        target_image = view['target_image']
        initial_pose = view['initial_pose']
        pose_delta = [0.0] * 6  # [tx, ty, tz, rx, ry, rz]
        for step in range(optimization_steps):
            refined_pose = apply_pose_delta(initial_pose, pose_delta)
            rendered_image = render(scene, refined_pose)
            loss = compute_mse_loss(rendered_image, target_image)
            grad = compute_gradients(loss, pose_delta, scene, target_image, initial_pose)
            for k in range(6):
                pose_delta[k] -= lr * grad[k]
        refined_poses.append(apply_pose_delta(initial_pose, pose_delta))
    return refined_poses

def apply_pose_delta(initial_pose, delta):
    tx, ty, tz, rx, ry, rz = delta
    new_t = [initial_pose.t[0] + tx, initial_pose.t[1] + ty, initial_pose.t[2] + tz]
    theta = math.hypot(rx, math.hypot(ry, rz))
    if theta < 1e-6:
        new_R = initial_pose.R
    else:
        axis = [rx/theta, ry/theta, rz/theta]
        new_R = rodrigues_rotate(initial_pose.R, axis, theta)
    return Pose(new_t, new_R)

def rodrigues_rotate(R, axis, theta):
    ax, ay, az = axis
    c, s = math.cos(theta), math.sin(theta)
    t = 1 - c
    M = [[c + t*ax*ax, t*ax*ay - s*az, t*ax*az + s*ay],
         [t*ax*ay + s*az, c + t*ay*ay, t*ay*az - s*ax],
         [t*ax*az - s*ay, t*ay*az + s*ax, c + t*az*az]]
    return [[sum(R[i][k] * M[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

def render(scene, pose):
    # Differentiable rendering from frozen scene parameters [G]
    return [0.0] * 100

def compute_mse_loss(rendered, target):
    return sum((r - t)**2 for r, t in zip(rendered, target)) / len(rendered)

def compute_gradients(loss, params, scene, target_image, initial_pose, eps=1e-5):
    # Finite-difference gradient approximation for the 6D pose delta [G]
    grads = [0.0] * len(params)
    for i in range(len(params)):
        params[i] += eps
        grad_plus = compute_mse_loss(render(scene, apply_pose_delta(initial_pose, params)), target_image)
        params[i] -= 2 * eps
        grad_minus = compute_mse_loss(render(scene, apply_pose_delta(initial_pose, params)), target_image)
        params[i] += eps
        grads[i] = (grad_plus - grad_minus) / (2 * eps)
    return grads
```

**Edge Cases and Pitfalls:**
*   **Divergence on Weak Baselines:** Applying refinement to poor initial poses (e.g., from MVS-Texturing) can cause the optimizer to diverge away from the actual object, worsening the result [S1, unofficial]. Refinement is only reported for stable methods [S1, unofficial].
*   **Frozen Scene:** The scene must be strictly frozen to prevent overfitting to the held-out views, which would invalidate the metric comparison [S1, unofficial].

## Subtopics

### NeRF-
A specific pose refinement strategy used in S-NeRF that directly learns shifts to translation and rotation [S2, unofficial]. It is more straightforward than BARF or SCNeRF and achieves the best quality on self-driving datasets, as the shifts are easier to learn under depth supervision [S2, unofficial]. The method also benefits from small camera FOV overlap [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear in the number of held-out views and optimization steps, as each view is optimized independently [G].
*   **Memory Complexity:** Low, as the scene is frozen and only per-camera pose deltas are stored [G].
*   **Performance:** Isolates the contribution of pose alignment to overall metrics; the difference between scores with and without refinement reflects the portion attributable to pose alignment rather than reconstruction quality [S1, unofficial].
*   **Strengths:** Effectively corrects small pose errors of a few pixels [S1, unofficial].
*   **Limitations:** Diverges away from the actual object when applied to weak baselines with poor initial poses [S1, unofficial].

## Background
Test-time pose refinement was introduced in the context of evaluating 3D reconstruction quality, specifically in the CADSplat paper [S1, unofficial]. It was used to distinguish between errors in the reconstructed geometry and errors in the camera pose estimation [S1, unofficial]. The method reframes the evaluation question to whether the object renders accurately from a camera near its nominal pose [S1, unofficial]. It is also used in S-NeRF for self-driving datasets, where variants like NeRF- are preferred for their simplicity and effectiveness [S2, unofficial].

## Sources
[S1] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)
[S2] S-NeRF: Neural Radiance Fields for Street Views, https://doi.org/10.48550/arxiv.2303.00749, fetched 2026-10-29 (unofficial)
