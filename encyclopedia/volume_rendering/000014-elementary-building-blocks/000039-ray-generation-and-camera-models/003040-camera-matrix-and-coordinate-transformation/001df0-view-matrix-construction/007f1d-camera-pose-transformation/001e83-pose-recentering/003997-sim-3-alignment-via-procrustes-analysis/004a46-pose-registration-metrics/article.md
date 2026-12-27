# Pose Registration Metrics

Also called: Localization Evaluation Metrics, Pose Error Metrics, Rotation Error, Terr, Translation Error

## Overview
Pose registration metrics quantify the discrepancy between estimated camera poses and ground-truth poses to evaluate the accuracy of localization or pose estimation systems [S2, unofficial][S3]. They primarily consist of translation error and rotation error, which measure the spatial and orientational deviations, respectively [S1][S2, unofficial]. Unlike sibling methods that focus on alignment or optimization, these metrics serve as the final evaluation step to assess the quality of the pose estimates [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ground-truth translation vector $t \in \mathbb{R}^3$, ground-truth rotation matrix $R \in SO(3)$, estimated translation vector $\hat{t} \in \mathbb{R}^3$, and estimated rotation matrix $\hat{R} \in SO(3)$ [S1][S3].
*   **Outputs:** Scalar translation error $\Delta t$ and scalar rotation error $\Delta R$ [S1][S3].

**Data Structures:**
*   $t, \hat{t}$: 3-element vectors [S1][S3].
*   $R, \hat{R}$: $3 \times 3$ orthogonal matrices with determinant +1 [S1][S3].

**Formulas:**
1.  **Translation Error ($\Delta t$):** The Euclidean distance between the estimated and ground-truth positions [S1][S3].
    $$ \Delta t = \| t - \hat{t} \|_2 $$
    where $\| \cdot \|_2$ denotes the $L_2$ norm (Euclidean norm) [S1][S3]. Note that if the positions are not in metric space, the error has no physical units [S3].

2.  **Rotation Error ($\Delta R$):** The geodesic distance on the rotation manifold, representing the angle of rotation required to align the estimated rotation with the ground-truth rotation [S2, unofficial][S3].
    $$ \Delta R = \arccos\left( \frac{\text{Tr}(R^\top \hat{R}) - 1}{2} \right) $$
    where $\text{Tr}(\cdot)$ is the matrix trace [S1][S3]. Alternatively, using the inverse:
    $$ \Delta R = \arccos\left( \frac{\text{Tr}(R^{-1} \hat{R}) - 1}{2} \right) $$
    Since $R$ is orthogonal, $R^{-1} = R^\top$ [S1][S3]. The result is typically expressed in radians or degrees [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_translation_error(t_gt, t_est):
    """
    Computes the Euclidean distance between ground-truth and estimated translations.
    
    Args:
        t_gt: numpy array of shape (3,), ground-truth translation vector.
        t_est: numpy array of shape (3,), estimated translation vector.
        
    Returns:
        float: Translation error (Euclidean distance).
    """
    return np.linalg.norm(t_gt - t_est)

def compute_rotation_error(R_gt, R_est):
    """
    Computes the geodesic rotation error between ground-truth and estimated rotation matrices.
    
    Args:
        R_gt: numpy array of shape (3, 3), ground-truth rotation matrix.
        R_est: numpy array of shape (3, 3), estimated rotation matrix.
        
    Returns:
        float: Rotation error in radians.
    """
    # Compute the trace of R_gt^T @ R_est
    # Note: R_gt is orthogonal, so R_gt^-1 = R_gt^T
    trace_val = np.trace(R_gt.T @ R_est)
    
    # Clamp the argument to arccos to [-1, 1] to handle numerical precision issues
    # The theoretical range is [-1, 1], but floating point errors may push it slightly outside.
    arg = (trace_val - 1.0) / 2.0
    arg = np.clip(arg, -1.0, 1.0)
    
    return np.arccos(arg)
```

**Parameters and Edge Cases:**
*   **Numerical Stability:** The argument to $\arccos$ must be clamped to $[-1, 1]$ due to floating-point precision errors when $R_{gt}$ and $\hat{R}$ are nearly identical or nearly opposite [G].
*   **Metric Space:** If the pose positions are not in metric space (e.g., normalized coordinates), the translation error is unitless [S3].
*   **Rotation Ambiguity:** The formula computes the shortest geodesic distance on the rotation manifold, which is always in the range $[0, \pi]$ [S2, unofficial][S3].

## Subtopics

### [Absolute Trajectory Error Computation](12727-absolute-trajectory-error-computation.md)
Computes the Root Mean Square Error (RMSE) of the translation component between a ground truth trajectory and an estimated trajectory after optimal alignment. It evaluates the global consistency of a SLAM or visual odometry system by measuring the integrated distance between pose estimates and ground truth.

### Viewpoint Accuracy Evaluation
An evaluation metric based on geodesic distance tolerance between estimated and ground-truth viewpoints [S4]. It models the probability distribution of viewpoint labels as a bivariate Gaussian $P_v(s) \sim \mathcal{N}(v_\mu, v_\sigma^2)$, where $v_\mu = \arg \max_{v \in V} P_v(s)$ [S4]. A prediction is considered correct if the geodesic distance between the estimated mean viewpoint $v_\mu$ and the ground-truth viewpoint $v_s$ is within a specified tolerance [S4]. Common tolerances are $2^\circ, 5^\circ, 8^\circ, 11^\circ,$ and $15^\circ$ [S4].

## Operating characteristics
*   **Complexity:** $O(1)$ per pose pair for both translation and rotation error calculations [G].
*   **Strengths:** Simple to compute, interpretable, and standard in the field for comparing pose estimation methods [S1][S2, unofficial].
*   **Limitations:** Not given in the sources. Translation error has no physical units when pose positions are not in metric space [S3].
*   **Usage:** Used to evaluate the accuracy of pose estimation modules in SLAM, visual localization, and novel view synthesis pipelines [S1][S2, unofficial][S3].

## Background
These metrics are standard in computer vision for evaluating camera pose estimation [S1][S2, unofficial]. The translation error formula is commonly cited in visual localization works [S1]. The rotation error formula using the trace of the rotation matrix product is a standard geodesic distance on $SO(3)$ [S2, unofficial][S3]. The viewpoint accuracy metric with tolerance thresholds was introduced in the context of CNN-based viewpoint estimation for volume visualization [S4].

## Sources
[S1] SplatLoc: 3D Gaussian Splatting-based Visual Localization for Augmented Reality., https://doi.org/10.1109/tvcg.2025.3549563, fetched 2026-10-26
[S2] VoxelTTO: Voxel-Aligned Feed-Forward 3D Gaussian Splatting with Test-Time Optimization, https://doi.org/10.48550/arxiv.2609.21498, fetched 2026-10-26 (unofficial)
[S3] SPARF: Neural Radiance Fields from Sparse and Noisy Poses, https://doi.org/10.1109/cvpr52729.2023.00408, fetched 2026-10-26
[S4] CNNs Based Viewpoint Estimation for Volume Visualization, https://doi.org/10.1145/3309993, fetched 2026-10-29
