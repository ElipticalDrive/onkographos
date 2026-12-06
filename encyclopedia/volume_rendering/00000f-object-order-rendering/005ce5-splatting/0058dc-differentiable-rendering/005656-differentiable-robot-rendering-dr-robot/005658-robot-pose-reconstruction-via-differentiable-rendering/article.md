# Robot Pose Reconstruction via Differentiable Rendering

Also called: Joint Angle Estimation, Monocular Robot Pose Optimization

## Overview
This method optimizes a robot's joint angles and camera pose from a single monocular RGB image by minimizing the pixel-wise difference between the input image and a differentially rendered image [S1, unofficial]. It builds on [Differentiable Robot Rendering (Dr. Robot)](15698-differentiable-robot-rendering-dr-robot.md) to provide accurate gradients for gradient-based control [S1, unofficial]. Unlike the neural network refiner Robopose, this approach performs direct optimization without a learned prior [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A single monocular RGB image $I$ [S1, unofficial].
*   **Output:** Estimated robot pose vector $\mathbf{p}$ (joint angles) and camera pose parameters $\theta_{\mathbf{p}}$ [S1, unofficial].

**Data Structures**
*   $\mathbf{p}$: Vector of robot joint angles [S1, unofficial].
*   $\theta_{\mathbf{p}}$: Vector of camera pose parameters (extrinsics/intrinsics as defined by the renderer $\pi$) [S1, unofficial].
*   $I$: Input image tensor [S1, unofficial].
*   $\mathbf{f}(\mathbf{p})$: The robot's geometric representation deformed by pose $\mathbf{p}$, as defined in the parent method [S1, unofficial].
*   $\pi$: The differentiable rasterizer/renderer function [S1, unofficial].

**Algorithm Steps**
1.  **Initialization:** For the first frame of a video sequence, initialize $\mathbf{p}$ and $\theta_{\mathbf{p}}$ from scratch (e.g., random or neutral pose) [S1, unofficial]. For subsequent frames, warm start the optimization by setting the initial $\mathbf{p}$ and $\theta_{\mathbf{p}}$ to the values estimated from the previous frame [S1, unofficial].
2.  **Objective Definition:** Define the reconstruction loss $\mathcal{L}_{\text{Rec}}$ as the L2 norm between the input image $I$ and the rendered image $\pi(\mathbf{f}(\mathbf{p}))$ [S1, unofficial].
3.  **Optimization:** Use gradient descent to minimize the objective function with respect to $\mathbf{p}$ and $\theta_{\mathbf{p}}$ [S1, unofficial].

**Formula**
The optimization problem is defined as [S1, unofficial]:

$$
\min_{\mathbf{p}, \theta_{\mathbf{p}}} \mathcal{L}_{\text{Rec}}(\mathbf{p}, I) = \|I - \pi(\mathbf{f}(\mathbf{p}))\|_2
$$

Where:
*   $\mathbf{p}$ is the robot pose vector (joint angles) [S1, unofficial].
*   $\theta_{\mathbf{p}}$ represents the camera pose parameters [S1, unofficial].
*   $I$ is the input monocular RGB image [S1, unofficial].
*   $\pi$ is the differentiable rasterizer/renderer function [S1, unofficial].
*   $\mathbf{f}(\mathbf{p})$ is the deformed robot geometry [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_robot_pose(I, p_init, theta_p_init, renderer, robot_model, num_iterations=100, lr=0.01):
    """
    Optimizes robot joint angles and camera pose to match input image I.
    """
    p = p_init.copy()
    theta_p = theta_p_init.copy()
    for _ in range(num_iterations):
        deformed_geometry = robot_model(p)
        rendered_image = renderer(deformed_geometry, theta_p)
        # Compute L2 loss and its gradients w.r.t. p and theta_p [S1, unofficial]
        loss = norm(I - rendered_image)
        grad_p = compute_gradient(loss, p)
        grad_theta_p = compute_gradient(loss, theta_p)
        p = p - lr * grad_p
        theta_p = theta_p - lr * grad_theta_p
    return p, theta_p

def get_neutral_pose():
    # [G] Returns a zero-vector or default joint angles for the robot
    return [0.0] * num_joints

def get_standard_camera_pose():
    # [G] Returns default extrinsics/intrinsics for the camera
    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

def process_video_sequence(video_frames, renderer, robot_model):
    prev_p = None
    prev_theta_p = None
    for i, frame in enumerate(video_frames):
        if i == 0:
            init_p = get_neutral_pose()
            init_theta_p = get_standard_camera_pose()
        else:
            init_p = prev_p
            init_theta_p = prev_theta_p
        p_opt, theta_p_opt = optimize_robot_pose(frame, init_p, init_theta_p, renderer, robot_model)
        prev_p = p_opt
        prev_theta_p = theta_p_opt
    return prev_p, prev_theta_p
```

**Edge Cases and Pitfalls**
*   **Local Minima:** Optimization from scratch on the first frame may converge to local minima if the initial pose is far from the ground truth [G]. Warm starting subsequent frames mitigates this for video sequences [S1, unofficial].
*   **Joint Pose Optimization:** Camera and robot poses are optimized jointly when both are unknown [S1, unofficial]. The method also supports reconstruction with known camera or robot parameters, or using multiple views at once [S1, unofficial].

## Subtopics

### Text to Robot Pose with CLIP
Uses CLIP similarity between rendered images and text prompts to optimize robot pose for open-world tasks. Sets itself apart by leveraging vision-language models for action planning rather than just reconstruction. Choose when text-guided robot manipulation is required. See [Text to Robot Pose with CLIP](15699-text-to-robot-pose-with-clip.md).

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** On the Panda-3cam dataset:
    *   Azure camera: 9.33 L1 error (std 2.65) vs Robopose 16.8 (std 3.38) [S1, unofficial].
    *   Kinect360 camera: 12.52 L1 error (std 3.58) vs Robopose 14.37 (std 3.69) [S1, unofficial].
    *   Realsense camera: 17.83 L1 error (std 5.5) vs Robopose 24.57 (std 3.71) [S1, unofficial].
*   **Scaling:** Performance is consistent across different camera platforms with varying fields of view and mounting positions [S1, unofficial].
*   **Strengths:** Outperforms the previous state-of-the-art method (Robopose) by 32.9% in joint angle estimation accuracy (L1 distance) [S1, unofficial]. Can reconstruct challenging parts like gripper poses when visible [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
The method was introduced in the paper "Differentiable Robot Rendering" [S1, unofficial]. It evaluates the quality of gradients produced by Dr. Robot on the practical task of robot joint angle estimation from a single in-the-wild image [S1, unofficial]. Evaluation uses the Panda-3CAM dataset, which consists of around 10K images with corresponding robot poses [S1, unofficial]. The method is compared against Robopose, a state-of-the-art method that uses a refiner neural network [S1, unofficial].

## Sources
[S1] Differentiable Robot Rendering, https://core.ac.uk/works/391740986, fetched 2026-11-05 (unofficial)
