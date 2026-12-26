# Explicit Camera Jacobian Derivation

Also called: Analytical Jacobians for 3DGS, Camera Pose Jacobian Derivation (Lie Group), Lie Algebra Jacobian for 3DGS

## Overview
This method derives analytical Jacobians of the SE(3) camera pose with respect to 3D Gaussian Splatting (3DGS) primitives to enable efficient gradient-based camera pose optimization [S1, unofficial]. It solves the problem of high computational overhead associated with automatic differentiation in differentiable rendering pipelines, particularly for SLAM systems where tracking must be performed in real-time [S1, unofficial]. It sets itself apart from prior ray-intersection methods [S1, unofficial] by providing the first analytical Jacobian specifically tailored for EWA splatting and 3DGS, ensuring the Jacobian dimensionality matches the 6 degrees of freedom of the Lie algebra without redundant computations [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Camera pose $T_{CW} \in SE(3)$, Gaussian mean in camera coordinates $\mu_C \in \mathbb{R}^3$, Gaussian covariance matrix $\Sigma_C$, projection Jacobian $J$, and rotation matrix component $W$ of the camera pose [S1, unofficial].
*   **Output:** Jacobians $\frac{\partial \mu_I}{\partial T_{CW}}$ and $\frac{\partial \Sigma_I}{\partial T_{CW}}$ [S1, unofficial].

**Data Structures:**
*   $T_{CW} \in SE(3)$: Camera-to-world pose parameterized by Lie algebra [S1, unofficial].
*   $\mu_C \in \mathbb{R}^3$: Gaussian center in camera coordinates [S1, unofficial].
*   $W \in \mathbb{R}^{3 \times 3}$: Rotation matrix component of $T_{CW}$ [S1, unofficial].
*   $\tau \in se(3)$: Infinitesimal parameter in the Lie algebra, defined as $\tau = [\rho^\top, \theta^\top]^\top$ where $\theta$ is the rotation vector and $\rho$ is the translation vector [S1, unofficial].

**Numbered Steps:**
1.  Decompose the derivative of the projected Gaussian parameters with respect to the camera pose using the chain rule [S1, unofficial].
2.  Define the manifold derivative using the Lie group exponential and logarithmic maps to ensure minimal parameterization [S1, unofficial].
3.  Compute the specific manifold derivatives for the Gaussian mean $\mu_C$ and the rotation component $W$ [S1, unofficial].
4.  Assemble the full Jacobians for the mean and covariance using the precomputed chain-rule terms [S1, unofficial].

**Formulas:**
The chain rule is applied to decompose the derivatives [S1, unofficial]:
1.  **Mean Jacobian:**
    $$ \frac{\partial \mu_I}{\partial T_{CW}} = \frac{\partial \mu_I}{\partial \mu_C} \frac{\mathcal{D}\mu_C}{\mathcal{D}T_{CW}} \quad (3) $$
2.  **Covariance Jacobian:**
    $$ \frac{\partial \Sigma_I}{\partial T_{CW}} = \frac{\partial \Sigma_I}{\partial J} \frac{\partial J}{\partial \mu_C} \frac{\mathcal{D}\mu_C}{\mathcal{D}T_{CW}} + \frac{\partial \Sigma_I}{\partial W} \frac{\mathcal{D}W}{\mathcal{D}T_{CW}} \quad (4) $$
3.  **Manifold Derivative Definition:**
    $$ \frac{\mathcal{D}(f(\mathbf{T}))}{\mathcal{D}\mathbf{T}} \triangleq \lim_{\tau \rightarrow 0} \frac{\text{Log}(f(\text{Exp}(\tau) \circ \mathbf{T}) \circ f(\mathbf{T})^{-1})}{\tau} \quad (5) $$
4.  **Specific Manifold Derivatives:**
    $$ \frac{\mathcal{D}\mu_C}{\mathcal{D}T_{CW}} = [I \quad -\mu_C^\times] \quad (6a) $$
    $$ \frac{\mathcal{D}W}{\mathcal{D}T_{CW}} = \begin{bmatrix} 0 & -W_{:,1}^\times \\ 0 & -W_{:,2}^\times \\ 0 & -W_{:,3}^\times \end{bmatrix} \quad (6b) $$
    where $W_{:,i}$ is the $i$-th column of matrix $W$ and $\times$ denotes the skew-symmetric matrix operator [S1, unofficial].

**Parameters:**
*   Requires at least 50 iterations of gradient descent per frame for accurate tracking [S1, unofficial].

**Edge Cases:**
*   The method assumes the Gaussian representation is compatible with EWA splatting [S1, unofficial].
*   Precision issues may arise near singularities in the exponential map, though the Lie algebra formulation avoids redundant parameters [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def skew_symmetric(v):
    """Converts a 3D vector to its skew-symmetric matrix."""
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])

def compute_mean_jacobian(mu_C):
    """
    Computes D(mu_C) / D(T_CW) per Eq. (6a).
    mu_C: 3D vector, Gaussian mean in camera coordinates.
    Returns: 3x6 matrix [I | -mu_C^x].
    """
    I_3 = np.eye(3)
    mu_C_skew = skew_symmetric(mu_C)
    return np.hstack([I_3, -mu_C_skew])

def compute_rotation_jacobian(W):
    """
    Computes D(W) / D(T_CW) per Eq. (6b).
    W: 3x3 rotation matrix component of camera pose.
    Returns: 9x6 matrix. First 3 columns are zero (translation part).
             Last 3 columns are the vertical stack of -W_{:,i}^x.
    """
    W_col1 = W[:, 0]
    W_col2 = W[:, 1]
    W_col3 = W[:, 2]
    
    W1_skew = skew_symmetric(W_col1)
    W2_skew = skew_symmetric(W_col2)
    W3_skew = skew_symmetric(W_col3)
    
    theta_deriv = np.vstack([-W1_skew, -W2_skew, -W3_skew])
    zero_block = np.zeros((9, 3))
    
    return np.hstack([zero_block, theta_deriv])

def get_camera_pose_jacobians(mu_C, W):
    """
    Computes the explicit camera Jacobians for 3DGS.
    mu_C: 3D vector, Gaussian mean in camera coordinates.
    W: 3x3 rotation matrix.
    Returns: 
        d_mu_d_T: 3x6 Jacobian for mean
        d_W_d_T: 9x6 Jacobian for rotation component
    Note: Full covariance Jacobian requires chain rule terms 
    (d_Sigma_d_J, d_J_d_mu, d_Sigma_d_W) computed elsewhere [G].
    """
    d_mu_d_T = compute_mean_jacobian(mu_C)
    d_W_d_T = compute_rotation_jacobian(W)
    return d_mu_d_T, d_W_d_T
```

## Subtopics

### [Photometric and Geometric Tracking](10080-photometric-and-geometric-tracking.md)
Optimizes only the current camera pose without updating the map representation, minimizing photometric and/or geometric residuals to estimate motion. It sets itself apart from full SLAM or mapping methods by decoupling pose estimation from scene reconstruction, allowing for efficient real-time tracking using pre-existing Gaussian splats. Choose this variant when tracking motion over a fixed scene is required without rebuilding the Gaussian map.

## Operating characteristics
*   **Time Complexity:** Avoids automatic differentiation overhead due to explicit analytical derivatives [S1, unofficial]. The dimensionality matches the 6 DOF of SE(3), eliminating redundant computations [S1, unofficial].
*   **Memory Complexity:** Low, as it avoids storing intermediate computation graphs for the camera pose derivatives [G].
*   **Performance:** Enables real-time tracking (e.g., 3.2 FPS monocular, 2.5 FPS RGB-D on Replica dataset) when interleaved with mapping [S1, unofficial].
*   **Strengths:** Computationally efficient, minimal parameterization, applicable to large-scale 3DGS (unlike prior ray-intersection methods) [S1, unofficial].
*   **Limitations:** Requires careful implementation of the Lie group derivatives; assumes the Gaussian primitives are differentiable with respect to the pose [G].

## Background
The method was introduced in "Gaussian Splatting SLAM" [S1, unofficial] to address the need for efficient camera pose optimization in SLAM systems using 3D Gaussians. Prior methods [12] assumed a smaller number of Gaussians and relied on ray-intersection, making them unsuitable for 3DGS [S1, unofficial]. This work provides the first analytical Jacobian for SE(3) camera pose with respect to 3D Gaussians in EWA splatting, enabling applications like dynamic tracking and 4D scene representation [S1, unofficial].

## Sources
[S1] Gaussian Splatting SLAM, https://arxiv.org/abs/2312.06741, fetched 2026-10-27 (unofficial)
