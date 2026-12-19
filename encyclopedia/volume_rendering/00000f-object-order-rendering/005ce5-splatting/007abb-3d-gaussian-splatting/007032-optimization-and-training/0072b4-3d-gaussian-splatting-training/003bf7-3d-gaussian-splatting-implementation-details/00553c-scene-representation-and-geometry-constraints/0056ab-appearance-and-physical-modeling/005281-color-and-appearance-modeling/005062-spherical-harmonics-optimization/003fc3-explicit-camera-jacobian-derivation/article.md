# Explicit Camera Jacobian Derivation

Also called: Analytical Jacobians for 3DGS, Camera Pose Jacobian Derivation (Lie Group), Lie Algebra Jacobian for 3DGS

## Overview
This method derives analytical Jacobians of the SE(3) camera pose with respect to 3D Gaussian Splatting (3DGS) primitives to enable efficient gradient-based camera pose optimization [S1, unofficial]. It solves the problem of high computational overhead associated with automatic differentiation in differentiable rendering pipelines, particularly for SLAM systems where tracking must be performed in real-time [S1, unofficial]. It sets itself apart from prior ray-intersection methods [S1, unofficial] by providing the first analytical Jacobian specifically tailored for EWA splatting and 3DGS, ensuring the Jacobian dimensionality matches the 6 degrees of freedom of the Lie algebra without redundant computations [S1, unofficial].

## How it works
The method computes the derivatives of the projected Gaussian parameters (mean $\mu_I$ and covariance $\Sigma_I$) with respect to the camera pose $T_{CW} \in SE(3)$ [S1, unofficial]. It uses Lie algebra to derive minimal Jacobians, avoiding the overhead of automatic differentiation [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** Camera pose $T_{CW} \in SE(3)$, Gaussian mean in camera coordinates $\mu_C \in \mathbb{R}^3$, Gaussian covariance matrix $\Sigma_C$, projection Jacobian $J$, and rotation matrix component $W$ of the camera pose [S1, unofficial].
*   **Output:** Jacobians $\frac{\partial \mu_I}{\partial T_{CW}}$ and $\frac{\partial \Sigma_I}{\partial T_{CW}}$ [S1, unofficial].

**Data Structures:**
*   $T_{CW}$: $4 \times 4$ homogeneous transformation matrix representing camera-to-world pose [S1, unofficial].
*   $\mu_C$: $3 \times 1$ vector representing the Gaussian center in camera coordinates [S1, unofficial].
*   $W$: $3 \times 3$ rotation matrix component of $T_{CW}$ [S1, unofficial].
*   $\tau \in se(3)$: Infinitesimal parameter (Lie algebra element) [S1, unofficial].
*   $\theta$: Rotation vector component of $\tau$ [S1, unofficial].
*   $\rho$: Translation vector component of $\tau$ [S1, unofficial].

**Definitions:**
*   $\times$: Skew-symmetric matrix operator mapping a 3D vector $\mathbf{v} = [v_x, v_y, v_z]^\top$ to:
    $$ \mathbf{v}^\times = \begin{bmatrix} 0 & -v_z & v_y \\ v_z & 0 & -v_x \\ -v_y & v_x & 0 \end{bmatrix} $$
*   $\mathcal{D}$: Derivative on the manifold (Lie group) [S1, unofficial].
*   $\text{Exp}$: Exponential map from Lie algebra $se(3)$ to Lie group $SE(3)$ [S1, unofficial].
*   $\text{Log}$: Logarithmic map from Lie group $SE(3)$ to Lie algebra $se(3)$ [S1, unofficial].
*   $\circ$: Group composition [S1, unofficial].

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
    where $W_{:,i}$ is the $i$-th column of matrix $W$ [S1, unofficial].

**Derivation Details:**
The derivation of $\frac{\mathcal{D}\mu_C}{\mathcal{D}T_{CW}}$ proceeds as follows [S1, unofficial]:
$$ \frac{\mathcal{D}\mu_C}{\mathcal{D}T_{CW}} = \lim_{\tau \rightarrow 0} \frac{\text{Exp}(\tau) \cdot \mu_C - \mu_C}{\tau} $$
$$ = \lim_{\tau \rightarrow 0} \frac{(\mathbf{I} + \tau^\wedge) \cdot \boldsymbol{\mu}_C - \boldsymbol{\mu}_C}{\tau} $$
$$ = \lim_{\tau \rightarrow 0} \frac{\tau^\wedge \cdot \boldsymbol{\mu}_C}{\tau} $$
Let $\tau = [\rho^\top, \theta^\top]^\top$. Then $\tau^\wedge \cdot \boldsymbol{\mu}_C = \rho + \theta^\times \boldsymbol{\mu}_C = \rho - \mu_C^\times \theta$.
$$ = \lim_{\tau \rightarrow 0} \frac{\rho - \mu_C^\times \theta}{\tau} = \begin{bmatrix} I & -\mu_C^\times \end{bmatrix} $$

The derivation of $\frac{\mathcal{D}W}{\mathcal{D}T_{CW}}$ uses the property that the derivative of the rotation component with respect to the rotation vector $\theta$ is:
$$ \frac{\partial \mathbf{W}}{\partial \theta_x} = \mathbf{e}_1^\times \mathbf{W} = \begin{bmatrix} \mathbf{0}_{1 \times 3} \\ -\mathbf{W}_{3,:} \\ \mathbf{W}_{2,:} \end{bmatrix} $$
Generalizing for all three axes yields the block matrix in (6b) [S1, unofficial].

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

**Parameters:**
*   Requires at least 50 iterations of gradient descent per frame for accurate tracking [S1, unofficial].

**Edge Cases:**
*   The method assumes the Gaussian representation is compatible with EWA splatting [S1, unofficial].
*   Precision issues may arise near singularities in the exponential map, though the Lie algebra formulation avoids redundant parameters [G].

## Subtopics

### [Photometric and Geometric Tracking](10080-photometric-and-geometric-tracking.md)
Optimizes only the current camera pose without updating the map representation, minimizing photometric and/or geometric residuals to estimate motion. It sets itself apart from full SLAM or mapping methods by decoupling pose estimation from scene reconstruction, allowing for efficient real-time tracking using pre-existing Gaussian splats.

## Operating characteristics
*   **Time Complexity:** Significantly faster than automatic differentiation due to explicit analytical derivatives [S1, unofficial]. The dimensionality matches the 6 DOF of SE(3), eliminating redundant computations [S1, unofficial].
*   **Memory Complexity:** Low, as it avoids storing intermediate computation graphs for the camera pose derivatives [G].
*   **Performance:** Enables real-time tracking (e.g., 3.2 FPS monocular, 2.5 FPS RGB-D on Replica dataset) when interleaved with mapping [S1, unofficial].
*   **Strengths:** Computationally efficient, minimal parameterization, applicable to large-scale 3DGS (unlike prior ray-intersection methods) [S1, unofficial].
*   **Limitations:** Requires careful implementation of the Lie group derivatives; assumes the Gaussian primitives are differentiable with respect to the pose [G].

## Background
The method was introduced in "Gaussian Splatting SLAM" [S1, unofficial] to address the need for efficient camera pose optimization in SLAM systems using 3D Gaussians. Prior methods [12] assumed a smaller number of Gaussians and relied on ray-intersection, making them unsuitable for 3DGS [S1, unofficial]. This work provides the first analytical Jacobian for SE(3) camera pose with respect to 3D Gaussians in EWA splatting, enabling applications like dynamic tracking and 4D scene representation [S1, unofficial].

## Sources
[S1] Gaussian Splatting SLAM, https://arxiv.org/abs/2312.06741, fetched 2026-10-27 (unofficial)
