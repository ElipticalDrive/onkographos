# Local 3DGS Optimization
Also called: Local 3DGS Pose Optimization
## Overview
Local 3DGS Optimization is an iterative method for estimating the relative camera pose (extrinsic parameters) between two nearby images by optimizing a local 3D Gaussian Splatting representation against photometric loss [S1]. It solves the problem of pose estimation without requiring pre-existing camera intrinsics or structure-from-motion pipelines, relying instead on monocular depth estimation to initialize a local scene representation [S1]. It differs from global optimization methods by freezing the Gaussian attributes (position, scale, rotation, opacity, and spherical harmonic coefficients) after initialization, optimizing only the pose parameters, which makes it suitable for handling dramatic camera motions between frames [S1].
## How it works
**Inputs:**
- Two nearby images: current view $I_t$ and target view $I_{t+1}$ [S1].
- Monocular Depth Estimation Model (e.g., DPT) [S1].

**Outputs:**
- Estimated relative pose $Q_t$ representing the transformation from the coordinate system of $I_t$ to $I_{t+1}$ [S1].

**Data Structures:**
- **Local 3DGS Representation ($G_t$):** A set of 3D Gaussians [S1]. Each Gaussian $i$ has attributes: position $\mu_i$, scale $s_i$, rotation $r_i$ (quaternion), opacity $\alpha_i$, and spherical harmonic coefficients $c_i$ [S1]. These attributes are initialized from $I_t$ and frozen during the pose optimization phase [S1].
- **Pose Parameter ($T_t$):** A learnable transformation matrix (or quaternion + translation vector) representing the camera pose relative to the local Gaussian frame [S1]. Initialized as Identity $I$ [S1].

**Algorithm Steps:**

1.  **Depth Estimation:** Compute the monocular depth map $D_t$ for the current image $I_t$ using the depth estimation model (e.g., DPT) [S1].
2.  **Local 3DGS Initialization:** Initialize the local Gaussian set $G_t$ from $I_t$ and $D_t$ using the `InitGauss` function [S1]. This involves generating a point cloud from the depth map, downsampling it to manage computational load, and fitting 3D Gaussians to this point cloud [S1].
3.  **Local 3DGS Refinement:** Optimize the attributes of $G_t$ (position, SH, opacity, scale, rotation) to minimize photometric loss between the rendered image and $I_t$ [S1]. This step runs for exactly 500 iterations [S1].
4.  **Pose Initialization:** Initialize the pose parameter $T_t$ as the Identity matrix $I$ [S1].
5.  **Pose Optimization Loop:**
    -   **Render:** Transform the frozen Gaussians $G_t$ by the current pose $T_t$ and rasterize them to produce the rendered image $\tilde{I}_{t+1}$ [S1].
    -   **Loss:** Compute the photometric loss $L$ between the target image $I_{t+1}$ and the rendered image $\tilde{I}_{t+1}$ [S1].
    -   **Update:** Update the pose parameter $T_t$ using the Adam optimizer based on the gradient of the loss $\nabla L$ [S1].
    -   **Convergence:** Repeat for exactly 300 steps [S1].
6.  **Pose Composition:** The final relative pose $Q_t$ is the product of transformations $T_i$ accumulated from $i=1$ to the current step [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def local_3dgs_optimization(I_t, I_t_plus_1, depth_model, fov_deg=79.0):
    # Step 1: Depth Estimation
    D_t = depth_model.predict(I_t)  # [S1]

    # Step 2: Local 3DGS Initialization
    # InitGauss: standard point-cloud-to-Gaussian initialization from depth [G]
    point_cloud = depth_to_point_cloud(I_t, D_t)
    point_cloud = downsample(point_cloud, factor=4)  # [S1]
    G_t = initialize_gaussians(point_cloud)  # [G]

    # Step 3: Refine Local 3DGS attributes (Fixed iterations)
    for _ in range(500):  # [S1]
        I_render = rasterize_gaussians(G_t)  # [G]
        L = mean_squared_error(I_render, I_t)  # [G]
        G_t = adam_step(G_t, L)  # [G]

    # Freeze G_t attributes for pose optimization [S1]
    G_t.freeze_attributes()

    # Step 4: Initialize Pose
    T_t = np.eye(4)  # [S1]

    # Step 5: Pose Optimization
    for _ in range(300):  # [S1]
        # Transform frozen Gaussians by current pose (quaternion + translation) [S1]
        G_transformed = apply_pose(G_t, T_t)  # [G]
        I_render = rasterize_gaussians(G_transformed)  # [G]
        L = mean_squared_error(I_render, I_t_plus_1)  # [G]
        T_t = adam_step(T_t, L)  # [G]

    # Step 6: Output Pose
    # In a sequence, Q_t is the cumulative product of T_i from i=1 to current step [S1]
    Q_t = T_t
    return Q_t
```

**Parameters:**
- **Local 3DGS Optimization Iterations:** 500 iterations for fitting the downsampled point cloud via photometric loss [S1].
- **Pose Learning Optimization Steps:** 300 steps [S1].
- **Monocular Depth Estimation Model:** DPT (Vision Transformers for Dense Prediction) [S1].
- **Camera Intrinsic Heuristic:** If intrinsic parameters are unknown, Field of View (FoV) is set to $79^\circ$ and principal points are set to the image center [S1].

**Edge Cases and Pitfalls:**
- **Unknown Intrinsics:** Using heuristic intrinsics (FoV $79^\circ$, center principal point) leads to slight degradation in novel view synthesis and camera pose estimation accuracy compared to optimized intrinsics [S1].
- **High-Resolution Inputs:** High-resolution images generate large point clouds [S1]. Downsampling is required before fitting 3D Gaussians to prevent excessive memory usage and computational cost [S1].
- **Dramatic Motion:** The method is designed to handle large relative rotations (up to $180^\circ$ in tested sequences), but initialization quality from monocular depth is critical [S1].

## Operating characteristics
- **Time Complexity:** Dominated by the rasterization and loss computation in the optimization loops [S1]. The local 3DGS refinement takes 500 iterations, and pose optimization takes 300 steps [S1].
- **Memory Complexity:** Depends on the number of Gaussians, which is determined by the input resolution and the downsampling factor [S1]. High-resolution inputs require significant memory for the Gaussian attributes [S1].
- **Strengths:** Does not require COLMAP or pre-existing camera poses/intrinsics [S1]. Handles dramatic camera motions effectively [S1].
- **Limitations:** Performance degrades if heuristic intrinsics are used instead of optimized ones [S1]. Relies on the accuracy of the monocular depth estimation model [S1].
- **When to use:** When camera poses and intrinsics are unknown or unreliable, and a quick relative pose estimate between nearby frames is needed [S1].
- **When not to use:** When high-precision absolute camera poses are required, or when computational resources are severely limited for the initial Gaussian fitting step [S1].

## Background
Local 3DGS Optimization was introduced in the context of "COLMAP-Free 3D Gaussian Splatting" to enable view synthesis and pose estimation without traditional structure-from-motion pipelines [S1]. It builds on the 3D Gaussian Splatting rendering technique [S1]. The method was evaluated on datasets such as CO3D-V2 and Tanks and Temples, demonstrating robustness to dramatic camera motions [S1].

## Sources
[S1] COLMAP-Free 3D Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.01965, fetched 2026-10-26
