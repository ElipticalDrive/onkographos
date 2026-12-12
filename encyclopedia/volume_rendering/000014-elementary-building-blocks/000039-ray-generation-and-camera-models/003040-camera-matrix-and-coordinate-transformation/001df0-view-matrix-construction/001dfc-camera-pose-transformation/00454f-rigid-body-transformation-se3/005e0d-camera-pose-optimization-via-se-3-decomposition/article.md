# Camera Pose Optimization via SE(3) Decomposition

Also called: Non-parametric SE(3) Optimization, SE(3) Decomposition for Optimization

## Overview
This method optimizes camera poses (elements of the Special Euclidean group $SE(3)$) during the training of generative radiance fields by decomposing the transformation matrix into manageable components, thereby avoiding manifold escape issues where the rotation matrix loses orthogonality ($R R^T \neq I$) [S1]. It differs from direct matrix optimization by parameterizing rotations via sine/cosine pairs of Euler angles, allowing gradients from adversarial losses to update pose variables directly while maintaining valid rigid body constraints [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of camera poses $T = \{T_1, \dots, T_{1000}\}$ where $T_i \in SE(3)$, and an adversarial loss computed from rendered images [S1].
*   **Output:** Optimized camera poses $T$ updated via backpropagation [S1].

**Data Structures:**
The transformation $T$ is decomposed into a rotation $R \in SO(3)$ and a translation $p \in \mathbb{R}^3$ [S1]:
$$
T = \begin{bmatrix} R & p \\ 0 & 1 \end{bmatrix}
$$
The rotation $R$ is decomposed into Z-Y-X Euler angle rotations: $R = R_z R_y R_x$ [S1]. Instead of optimizing angles $\theta_z, \theta_y, \theta_x$ directly (which suffer from discontinuities at $\theta = 0$), the method optimizes the cosine and sine components [S1].

The data structures carried for optimization are:
1.  $\mathcal{R}_z = [\cos \theta_z, \sin \theta_z]$ [S1]
2.  $\mathcal{R}_y = [\cos \theta_y, \sin \theta_y]$ [S1]
3.  $\mathcal{R}_x = [\cos \theta_x, \sin \theta_x]$ [S1]
4.  $p = [p_x, p_y, p_z]^T$ [S1]

The full state vector for optimization is $[\mathcal{R}_z, \mathcal{R}_y, \mathcal{R}_x, p]$ [S1].

**Steps:**
1.  **Initialization:** Construct initial rotation matrices $R_z, R_y, R_x$ from initial angles. Compute $\mathcal{R}_z, \mathcal{R}_y, \mathcal{R}_x$ and $p$ [G].
2.  **Sampling:** Randomly sample camera poses from the set $T$ for each training step [S1].
3.  **Rendering:** Render scenes from the current camera poses [S1].
4.  **Loss Evaluation:** Evaluate the adversarial loss on the rendered images [S1].
5.  **Backpropagation:** Backpropagate gradients from the adversarial loss to update the parameters in $[\mathcal{R}_z, \mathcal{R}_y, \mathcal{R}_x, p]$ [S1].
6.  **Normalization:** After each update to rotation parameters, normalize the cosine/sine vectors to ensure unit norm ($\|\mathcal{R}_{axis}\| = 1$) to maintain valid rotation matrices [S1].
7.  **Reconstruction:** Reconstruct $R$ from the updated $\mathcal{R}_z, \mathcal{R}_y, \mathcal{R}_x$ and combine with $p$ to form $T$ [S1].

**Formulas:**
The rotation matrix around the z-axis is defined as:
$$
R_z = \begin{bmatrix} \cos \theta_z & -\sin \theta_z & 0 \\ \sin \theta_z & \cos \theta_z & 0 \\ 0 & 0 & 1 \end{bmatrix}
$$
Similar definitions apply for $R_y$ and $R_x$ [S1].

**Parameters:**
*   **Optimization Scope:** In early training stages (when expected patch scale > 0.5), it is assumed cameras are at the same height and rotate along the vertical axis. Thus, only $p_x, p_z$ and $\mathcal{R}_y$ are optimized [S1].

**Pitfalls:**
*   **Manifold Escape:** Directly optimizing the $4 \times 4$ matrix or raw Euler angles can cause the rotation matrix to leave the $SO(3)$ manifold (e.g., $R R^T \neq I$) [S1].
*   **Discontinuity:** Direct optimization of Euler angles $\theta$ is difficult due to discontinuity at $\theta = 0$ [S1].
*   **Normalization:** Failure to normalize the sine/cosine vectors after updates results in invalid rotation matrices [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def normalize_pair(pair):
    """Normalize a [cos, sin] pair to unit norm."""
    norm = np.linalg.norm(pair)
    if norm == 0:
        return pair
    return pair / norm

def get_Rz(cos_sin_z):
    c, s = cos_sin_z
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])

def get_Ry(cos_sin_y):
    c, s = cos_sin_y
    return np.array([[c, 0, s],
                     [0, 1, 0],
                     [-s, 0, c]])

def get_Rx(cos_sin_x):
    c, s = cos_sin_x
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s,  c]])

def optimize_camera_pose_step(pose_params, loss_fn, render_fn, lr=0.01):
    """
    One step of optimization.
    pose_params: dict with keys 'Rz', 'Ry', 'Rx', 'p'
                 where Rz, Ry, Rx are [cos, sin] arrays.
    """
    # 1. Construct Rotation Matrices
    Rz = get_Rz(pose_params['Rz'])
    Ry = get_Ry(pose_params['Ry'])
    Rx = get_Rx(pose_params['Rx'])
    
    # 2. Compose Rotation R = Rz * Ry * Rx
    R = Rz @ Ry @ Rx
    
    # 3. Construct Transformation T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pose_params['p']
    
    # 4. Render and Compute Loss
    image = render_fn(T)
    loss = loss_fn(image)
    
    # 5. Backpropagate
    # Gradients are computed w.r.t. the parameters in pose_params
    # This step is handled by the autograd framework (e.g., PyTorch)
    # We assume 'loss.backward()' has been called and gradients are in .grad
    
    # 6. Update Parameters
    # Optimizer step to apply gradients to pose_params [G].
    for key in ['Rz', 'Ry', 'Rx', 'p']:
        if pose_params[key].grad is not None:
            pose_params[key] -= lr * pose_params[key].grad
    
    # 7. Normalize Rotation Parameters
    pose_params['Rz'] = normalize_pair(pose_params['Rz'])
    pose_params['Ry'] = normalize_pair(pose_params['Ry'])
    pose_params['Rx'] = normalize_pair(pose_params['Rx'])
    
    return pose_params
```

## Subtopics

### Camera Pose and Intrinsics Refinement
Refines initial camera pose $(R_k, t_k)$ and pinhole intrinsics $K$ estimates together with the object model to achieve sub-pixel precision [S2, unofficial]. It uses a 6D parametrization for rotation matrices $R_k$ to ensure they remain valid throughout gradient-based optimization [S2, unofficial]. To prevent strong deviations from initial estimates, it includes a pose regularization loss:
$$
L_{pose} = \sum_k (\lambda_R \|R_k - \hat{R}_k\|_2^2 + \lambda_t \|t_k - \hat{t}_k\|_2^2)
$$
where $\hat{R}_k, \hat{t}_k$ are initial poses and $\lambda_R, \lambda_t$ are weights [S2, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Measured performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Prevents the rotation matrix from escaping the $SE(3)$ manifold, ensuring valid rigid body transformations during optimization [S1]. Avoids discontinuities associated with direct Euler angle optimization [S1].
*   **Limitations:** Requires careful normalization after every update [S1]. The specific simplification (optimizing only $p_x, p_z, R_y$) is limited to early training stages or specific camera configurations (same height, vertical rotation) [S1].
*   **When to use:** When training generative radiance fields or similar models where camera poses are optimized end-to-end via adversarial losses and stability of the rotation manifold is critical [S1].
*   **When not:** When high-precision intrinsics refinement or full 6D pose optimization is required from the start, as the simplified scope restricts early-stage updates [S1].

## Background
This method was introduced in the context of SinGRAF (Learning a 3D Generative Radiance Field for a Single Scene) to non-parametrically optimize camera pose distributions during training [S1]. It addresses the difficulty of optimizing $SE(3)$ transformations directly due to the non-linear manifold constraints [S1]. It is used in single-scene 3D generative radiance field training pipelines [S1].

## Sources
[S1] SinGRAF: Learning a 3D Generative Radiance Field for a Single Scene, https://doi.org/10.1109/cvpr52729.2023.00822, fetched 2026-10-29
[S2] Neural Assets: Volumetric Object Capture and Rendering for Interactive Environments, https://core.ac.uk/download/552466290.pdf, fetched 2026-10-30 (unofficial)
