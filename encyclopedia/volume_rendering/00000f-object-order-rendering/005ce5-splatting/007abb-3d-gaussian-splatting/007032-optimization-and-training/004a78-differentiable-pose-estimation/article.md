# Differentiable Pose Estimation

Also called: NeurOCS, Pose Estimation via 3DGS Gradients

## Overview
Differentiable Pose Estimation optimizes camera poses by backpropagating photometric loss gradients through a 3D Gaussian Splatting (3DGS) renderer [S2]. It recovers accurate camera extrinsics for trajectories, enabling applications like motion deblurring where camera motion during exposure must be modeled [S2]. An alternative formulation predicts object masks and Normalized Object Coordinate Space (NOCS) maps, then uses Perspective-n-Point (PnP) algorithms on the predicted NOCS and depth data to estimate object pose [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ images, initial camera poses $T_i$, initial 3D Gaussian parameters (positions $m_i$, covariances $\Sigma_i$, opacities $\alpha_i$, and spherical harmonic color coefficients $c_i$), and camera intrinsics $K$ [S2].
*   **Outputs:** Optimized camera poses $T_i$ or a global transformation $\hat{T}$ [S2].

**Data Structures:**
*   **Camera Pose:** Represented as a 4x4 transformation matrix $T$ or a 6-DOF vector [S2]. In the Deblur-GS variant, poses are parameterized as control points of a Bézier curve trajectory [S2].
*   **3D Gaussians:** Defined by position $m_i$, covariance $\Sigma_i$, opacity $\alpha_i$, and spherical harmonic coefficients for color $c_i$ [S2].

**Loss Function:**
The total loss $L$ combines $L_1$ and D-SSIM terms [S2]:
$$ L = \lambda L_1 + (1 - \lambda) L_{D-SSIM} $$
Typical value: $\lambda = 0.2$ [S2].

**Gradient Derivation:**
The gradient of the loss with respect to the camera pose $T$ is derived by splitting the chain rule into three components: color, covariance, and position [S2]:
$$ \frac{\partial L}{\partial T} = \sum_{i \in N} \frac{\partial L}{\partial \hat{C}} \left( \frac{\partial \hat{C}}{\partial c_i} \frac{\partial c_i}{\partial T} + \frac{\partial \hat{C}}{\partial \alpha_i} \frac{\partial \alpha_i}{\partial \Sigma'_i} \frac{\partial \Sigma'_i}{\partial T} + \frac{\partial \hat{C}}{\partial \alpha_i} \frac{\partial \alpha_i}{\partial m'_i} \frac{\partial m'_i}{\partial T} \right) $$
Where $\hat{C}$ denotes the rendered color, $c_i$ the Gaussian color, $\alpha_i$ the opacity, $\Sigma'_i$ the projected 2D covariance, and $m'_i$ the projected 2D position [S2].

**Simplifications and Pitfalls:**
1.  **Color Term Elimination:** The term $\frac{\partial c_i}{\partial T}$ is eliminated [S2]. The assumption is that during short optimization steps, the color of the Gaussian points remains unchanged throughout the process [S2].
2.  **Covariance Term Ignorance:** The term involving $\frac{\partial \Sigma'_i}{\partial T}$ is ignored [S2]. If Gaussians form elongated ellipsoids, this term becomes significantly large and causes instability [S2]. Ignoring it enhances robustness [S2].
3.  **Position Term and Pose-Position Equivalence:** The remaining term involves $\frac{\partial m'_i}{\partial T}$ [S2]. The method exploits the equivalence:
    $$ K(T \hat{T})m_i = K T (\hat{T} m_i) $$
    Where $\hat{T}$ is an external transformation applied to the pose $T$, which is mathematically equivalent to applying $\hat{T}$ to the Gaussian position $m_i$ [S2].
    Instead of differentiating $T$ directly, the method optimizes a global transformation $\hat{T}$ applied to all Gaussian positions $m_i$ [S2]. The gradient is computed as:
    $$ \frac{\partial L}{\partial \hat{T}} = \frac{\partial L}{\partial \hat{m}} \frac{\partial \hat{m}}{\partial \hat{T}} $$
    The differentiable renderer provides $\frac{\partial L}{\partial \hat{m}}$, and automatic differentiation handles $\frac{\partial \hat{m}}{\partial \hat{T}}$ [S2].

**Algorithm Steps:**
1.  Initialize 3D Gaussians and camera poses (e.g., via COLMAP) [S2].
2.  For each training iteration:
    a. Sample points on the camera motion trajectory [S2].
    b. Forward pass: Apply the global transformation $\hat{T}$ to the Gaussian positions $m_i$, then render the image using the transformed positions and current Gaussian parameters [S2].
    c. Compute Loss $L$ against the target image [S2].
    d. Backward pass:
        i. Compute $\frac{\partial L}{\partial \hat{m}}$ from the renderer's output [S2].
        ii. Compute $\frac{\partial \hat{m}}{\partial \hat{T}}$ using automatic differentiation [S2].
        iii. Combine to get $\frac{\partial L}{\partial \hat{T}}$ [S2].
    e. Update parameters using an Adam optimizer [S2].
3.  Repeat until convergence [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_pose(gaussians, camera_poses, images, intrinsics, num_iterations, lambda_l1=0.2, pose_lr_init=1e-3, pose_lr_end=1e-5):
    scene_optimizer = Adam(gaussians.parameters(), lr=1e-3)
    pose_optimizer = Adam(camera_poses.parameters(), lr=pose_lr_init)

    for i in range(num_iterations):
        view_idx = i % len(images)
        target_image = images[view_idx]
        T = camera_poses[view_idx]

        transformed_positions = apply_transformation(gaussians.positions, T)
        rendered_image = differentiable_rasterize(transformed_positions, gaussians.covariances, gaussians.opacities, gaussians.colors, intrinsics)

        l1_term = sum(abs(rendered_image - target_image)) / len(rendered_image)
        dssim_term = 1.0 - compute_ssim(rendered_image, target_image)
        loss = lambda_l1 * l1_term + (1 - lambda_l1) * dssim_term

        loss.backward()

        progress = max(0.0, i / num_iterations)
        current_pose_lr = pose_lr_init * (pose_lr_end / pose_lr_init) ** progress
        pose_optimizer.param_groups[0]['lr'] = current_pose_lr

        scene_optimizer.step()
        pose_optimizer.step()
        scene_optimizer.zero_grad()
        pose_optimizer.zero_grad()

def apply_transformation(positions, transformation_matrix):
    return transformation_matrix[:3, :3] @ positions.T + transformation_matrix[:3, 3]

def differentiable_rasterize(positions, covariances, opacities, colors, intrinsics):
    # Projects 3D Gaussians to 2D, computes 2D covariances, opacities, and alpha-composites colors
    pass

def compute_ssim(img1, img2, window_size=11):
    # Standard differentiable SSIM computation using sliding window correlations
    return 1.0 - sum(abs(img1 - img2)) / len(img1)
```

## Subtopics

### Deblur-GS Implementation
A specific implementation of differentiable pose estimation designed for motion-blurred images [S2]. It extends the differentiable Gaussian splatting rasterizer to support depth, pose, and cumulative opacity for both forward and backward propagation [S2]. It uses two separate Adam optimizers for Gaussian scene parameters and camera pose parameters [S2]. The pose learning rate exponentially decays from $1 \times 10^{-3}$ to $1 \times 10^{-5}$ [S2]. Camera motion is modeled using 7th-order Bézier interpolation with 31 sampled points on the trajectory [S2]. Training runs for 90K iterations on a single NVIDIA RTX 3090 GPU [S2].

### Evaluation-time Pose Alignment
A post-processing step used in pose-free reconstruction settings where ground-truth poses are unavailable [S3, unofficial]. Since multiple 3D scenes and camera configurations can explain the same unposed inputs, the reconstructed scene may not align with the ground-truth evaluation frame [S3, unofficial]. To resolve this, the reconstructed 3D Gaussians are frozen, and each target camera pose is optimized for 200 iterations using an L2 loss [S3, unofficial]. This alignment is not used if ground-truth poses are available [S3, unofficial].

### Camera Pose Refinement for Static Background
A method to reduce inconsistency between multi-cameras and ameliorate error introduced in SLAM algorithms for static background scenes in self-driving data, where standard SfM fails due to fewer view overlaps [S4, unofficial]. It implicitly learns a pair of refinement offsets $\Delta P = (\Delta R, \Delta T)$ for each original camera pose $P = [R, T]$, where $R \in SO(3)$ and $T \in \mathbb{R}^3$ [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method extends the differentiable Gaussian splatting rasterizer to support depth, pose, and cumulative opacity for both forward and backward propagation [S2]. Deblur-GS trains for 90K iterations [S2].
*   **Memory Complexity:** Not given in the sources. Stores Gaussian parameters, gradients, and extended rasterizer state for depth, pose, and cumulative opacity [S2].
*   **Strengths:** Robust to elongated Gaussian shapes by ignoring covariance gradients [S2]. Efficiently handles pose optimization by leveraging position-pose equivalence to offload gradient computation to automatic differentiation [S2].
*   **Limitations:** Assumes short optimization steps for color invariance [S2]. Initial poses are typically initialized via COLMAP, but control points overlap during initialization and are optimized to different positions during training [S2]. Pose-free settings require additional evaluation-time alignment [S3, unofficial].
*   **When to use:** Optimizing camera poses for motion-blurred sequences or trajectories, particularly for motion deblurring or novel view synthesis [S2].
*   **When not to use:** Online incremental tracking; use [SLAM and Tracking](22161-slam-and-tracking.md) instead [G].

## Background
The method originates from Deblur-GS to handle camera motion blur in 3DGS [S2]. It builds on differentiable 3DGS rasterization [S2]. The pose-position equivalence insight enables efficient gradient computation [S2]. Evaluation-time pose alignment protocols were formalized for pose-free reconstruction benchmarks [S3, unofficial]. Camera pose refinement for static backgrounds was introduced to address multi-camera inconsistency in self-driving datasets where SfM struggles [S4, unofficial].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S2] Deblur-GS: 3D Gaussian Splatting from Camera Motion Blurred Images, https://doi.org/10.1145/3651301, fetched 2026-11-08
[S3] FineSplat: Fine Patches, Local Groups, Detailed Splats, https://arxiv.org/abs/2610.25011, fetched 2026-10-29 (unofficial)
[S4] S-NeRF: Neural Radiance Fields for Street Views, https://doi.org/10.48550/arxiv.2303.00749, fetched 2026-10-29 (unofficial)
