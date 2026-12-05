# Local 3DGS Optimization
Also called: Local 3DGS Pose Optimization
## Overview
Local 3DGS Optimization is an iterative method for estimating the relative camera pose (extrinsic parameters) between two nearby images by optimizing a local 3D Gaussian Splatting representation against photometric loss. It solves the problem of pose estimation without requiring pre-existing camera intrinsics or structure-from-motion pipelines, relying instead on monocular depth estimation to initialize a local scene representation. It differs from global optimization methods by freezing the Gaussian attributes (position, scale, rotation, opacity, and spherical harmonic coefficients) after initialization, optimizing only the pose parameters, which makes it suitable for handling dramatic camera motions between frames [S1].
## How it works
**Inputs:**
- Two nearby images: current view $I_t$ and target view $I_{t+1}$ [S1].
- Monocular Depth Estimation Model (e.g., DPT) [S1].

**Outputs:**
- Estimated relative pose $Q_t$ representing the transformation from the coordinate system of $I_t$ to $I_{t+1}$ [S1].

**Data Structures:**
- **Local 3DGS Representation ($G_t$):** A set of 3D Gaussians. Each Gaussian $i$ has attributes: position $\mu_i$, scale $s_i$, rotation $r_i$ (quaternion), opacity $\alpha_i$, and spherical harmonic coefficients $c_i$. These attributes are initialized from $I_t$ and frozen during the pose optimization phase [S1].
- **Pose Parameter ($T_t$):** A learnable transformation matrix (or quaternion + translation vector) representing the camera pose relative to the local Gaussian frame. Initialized as Identity $I$ [S1].

**Algorithm Steps:**

1.  **Depth Estimation:** Compute the monocular depth map $D_t$ for the current image $I_t$ using the depth estimation model (e.g., DPT) [S1].
2.  **Local 3DGS Initialization:** Initialize the local Gaussian set $G_t$ from $I_t$ and $D_t$ using the `InitGauss` function. This typically involves generating a point cloud from the depth map, downsampling it to manage computational load, and fitting 3D Gaussians to this point cloud [S1].
3.  **Local 3DGS Refinement (Optional/Fixed):** Optimize the attributes of $G_t$ (position, SH, opacity, scale, rotation) to minimize photometric loss between the rendered image and $I_t$. This step runs for a fixed number of iterations (typically 500) [S1].
4.  **Pose Initialization:** Initialize the pose parameter $T_t$ as the Identity matrix $I$ [S1].
5.  **Pose Optimization Loop:**
    -   **Render:** Transform the frozen Gaussians $G_t$ by the current pose $T_t$ and rasterize them to produce the rendered image $\tilde{I}_{t+1}$ [S1].
    -   **Loss:** Compute the photometric loss $L$ between the target image $I_{t+1}$ and the rendered image $\tilde{I}_{t+1}$ [S1].
    -   **Update:** Update the pose parameter $T_t$ using the Adam optimizer based on the gradient of the loss $\nabla L$ [S1].
    -   **Convergence:** Repeat until convergence or a fixed number of steps (typically 300) [S1].
6.  **Pose Composition:** The final relative pose $Q_t$ is the product of transformations $T_i$ accumulated from the start of the sequence up to the current step [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def local_3dgs_optimization(I_t, I_t_plus_1, depth_model, fov_deg=79.0):
    """
    Estimates the relative pose between I_t and I_t_plus_1 using Local 3DGS.
    
    Args:
        I_t: Current view image.
        I_t_plus_1: Target view image.
        depth_model: Monocular depth estimation model (e.g., DPT).
        fov_deg: Field of view in degrees for heuristic intrinsic initialization.
        
    Returns:
        Q_t: Relative pose transformation matrix.
    """
    # Step 1: Depth Estimation
    D_t = depth_model.predict(I_t)
    
    # Step 2: Initialize Local 3DGS
    # InitGauss generates Gaussians from image and depth, downsampling if necessary
    G_t = InitGauss(I_t, D_t)
    
    # Step 3: Refine Local 3DGS attributes (Fixed iterations)
    # Attributes: position, SH, opacity, scale, rotation
    for _ in range(500):
        I_render = rasterize(G_t)
        L = photometric_loss(I_render, I_t)
        G_t = adam_update(G_t, L)
        
    # Freeze G_t attributes for pose optimization
    G_t.freeze_attributes()
    
    # Step 4: Initialize Pose
    T_t = IdentityMatrix()
    
    # Step 5: Pose Optimization
    # Learnable parameters: Quaternion and Translation vector
    for _ in range(300):
        # Transform frozen Gaussians by current pose
        G_transformed = transform(G_t, T_t)
        
        # Render transformed Gaussians
        I_render = rasterize(G_transformed)
        
        # Compute loss against target view
        L = photometric_loss(I_render, I_t_plus_1)
        
        # Update pose parameters
        T_t = adam_update(T_t, L)
        
    # Step 6: Output Pose
    # In a sequence, Q_t is the cumulative product of T_i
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
- **High-Resolution Inputs:** High-resolution images generate large point clouds. Downsampling is required before fitting 3D Gaussians to prevent excessive memory usage and computational cost [S1].
- **Dramatic Motion:** The method is designed to handle large relative rotations (up to $180^\circ$ in tested sequences), but initialization quality from monocular depth is critical [S1].

## Operating characteristics
- **Time Complexity:** Dominated by the rasterization and loss computation in the optimization loops. The local 3DGS refinement takes 500 iterations, and pose optimization takes 300 steps [S1].
- **Memory Complexity:** Depends on the number of Gaussians, which is determined by the input resolution and the downsampling factor. High-resolution inputs require significant memory for the Gaussian attributes [S1].
- **Strengths:** Does not require COLMAP or pre-existing camera poses/intrinsics. Handles dramatic camera motions effectively.
- **Limitations:** Performance degrades if heuristic intrinsics are used instead of optimized ones. Relies on the accuracy of the monocular depth estimation model [S1].
- **When to use:** When camera poses and intrinsics are unknown or unreliable, and a quick relative pose estimate between nearby frames is needed.
- **When not to use:** When high-precision absolute camera poses are required, or when computational resources are severely limited for the initial Gaussian fitting step.

## Background
Local 3DGS Optimization was introduced in the context of "COLMAP-Free 3D Gaussian Splatting" to enable view synthesis and pose estimation without traditional structure-from-motion pipelines. It builds on the 3D Gaussian Splatting rendering technique [S1]. The method was evaluated on datasets such as CO3D-V2 and Tanks and Temples, demonstrating robustness to dramatic camera motions [S1].

## Sources
[S1] COLMAP-Free 3D Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.01965, fetched 2026-10-26
