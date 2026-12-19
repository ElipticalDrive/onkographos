# Camera Pose Gradient Computation

Also called: Camera pose gradient derivation, Gradient computation for camera pose optimization, Jacobian of Gaussians w.r.t. Camera Poses

## Overview
This method computes the gradient of the rendering loss $\mathcal{L}$ with respect to virtual camera poses $\mathbf{T}_i$ to enable joint optimization of 3D Gaussian parameters and camera trajectories [S1]. It differs from standard differentiable rasterization by explicitly deriving the analytical Jacobian of the Gaussian mean transformation with respect to the camera pose, allowing gradients to flow from the image loss back to the pose parameters [S1]. This extends the backpropagation path of the parent method [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md) to include extrinsic camera parameters [S1].

## How it works
The method computes the gradient $\frac{\partial \mathcal{L}}{\partial \mathbf{T}_i}$ for a virtual camera pose $\mathbf{T}_i \in SE(3)$ associated with the $i$-th virtual sharp image $\mathbf{C}_i$ [S1]. The computation relies on the chain rule, decomposing the gradient into terms involving the loss, the rendered image, the Gaussian parameters, and the camera pose [S1].

### Inputs and Outputs
**Inputs:**
*   $\mathcal{L}$: The scalar rendering loss [S1].
*   $\mathbf{T}_i$: The virtual camera pose for the $i$-th view, represented as an element of $SE(3)$ [S1].
*   $\boldsymbol{\mu}$: The 3D mean position of a Gaussian in world coordinates [S1].
*   $\mathbf{R}, \mathbf{t}$: The rotation matrix and translation vector components of $\mathbf{T}_i$ [S1].
*   $\mathbf{C}_i$: The virtual sharp camera pose for the $i$-th view [S1].
*   $\mathbf{B}_k$: The blurred image pixels [S1].

**Outputs:**
*   $\frac{\partial \mathcal{L}}{\partial \mathbf{T}_i}$: The gradient of the loss with respect to the camera pose parameters [S1].

### Data Structures
*   **Pose $\mathbf{T}_i$**: Represented as an $SE(3)$ transformation, parameterized by control knots optimized in the Lie algebra $se(3)$ [S1].
*   **Gaussian Mean $\boldsymbol{\mu}$**: A 3D vector $\in \mathbb{R}^3$ [S1].
*   **Camera Coordinate Mean $\boldsymbol{\mu}_c$**: A 3D vector $\in \mathbb{R}^3$ [S1].

### Steps
1.  **Compute Loss Gradients**: Compute the gradient of the loss with respect to the blurred image pixels $\mathbf{B}_k$ and the sharp poses $\mathbf{C}_i$ using automatic differentiation [S1].
2.  **Decompose Gaussian Parameter Gradients**: The gradient with respect to the Gaussian parameters $\theta$ is defined as:
    $$ \frac{\partial \theta}{\partial \mathbf{T}_i} = \left[ \frac{\partial \boldsymbol{\mu}'}{\partial \mathbf{T}_i}, \frac{\partial \boldsymbol{\Sigma}'}{\partial \mathbf{T}_i}, \frac{\partial c}{\partial \mathbf{T}_i}, \frac{\partial \rho}{\partial \mathbf{T}_i} \right] $$
    where $\boldsymbol{\mu}'$ is the transformed mean, $\boldsymbol{\Sigma}'$ is the transformed covariance, $c$ is color, and $\rho$ is opacity [S1].
3.  **Apply Efficiency Approximations**: Color $c$ and opacity $\rho$ are independent of the virtual camera pose $\mathbf{T}_i$, so their gradients are zero [S1]. For efficiency, the gradient of the transformed covariance $\frac{\partial \boldsymbol{\Sigma}'}{\partial \mathbf{T}_i}$ is ignored [S1]. Consequently, only $\frac{\partial \boldsymbol{\mu}'}{\partial \mathbf{T}_i}$ needs to be computed analytically [S1].
4.  **Compute Mean Transformation Gradient**: Decompose $\frac{\partial \boldsymbol{\mu}'}{\partial \mathbf{T}_i}$ using the chain rule:
    $$ \frac{\partial \mathbf{C}_i}{\partial \boldsymbol{\mu}'} \frac{\partial \boldsymbol{\mu}'}{\partial \mathbf{T}_i} = \frac{\partial \mathbf{C}_i}{\partial \boldsymbol{\mu}'} \frac{\partial \boldsymbol{\mu}'}{\partial \boldsymbol{\mu}} \frac{\partial \boldsymbol{\mu}}{\partial \boldsymbol{\mu}_c} \frac{\partial \boldsymbol{\mu}_c}{\partial \mathbf{T}_i} $$
    where $\boldsymbol{\mu}_c = \mathbf{R}\boldsymbol{\mu} + \mathbf{t}$ is the mean transformed into the camera's coordinate space [S1].
5.  **Evaluate Chain Rule Terms**:
    *   **Rasterization Jacobian**: $\frac{\partial \mathbf{C}_i}{\partial \boldsymbol{\mu}'} \frac{\partial \boldsymbol{\mu}'}{\partial \boldsymbol{\mu}} = \frac{\partial \mathbf{C}_i}{\partial \boldsymbol{\mu}}$. This is the Jacobian of the rendered image with respect to the Gaussian mean in world coordinates, computed in the CUDA backend [S1].
    *   **Inverse Rotation**: $\frac{\partial \boldsymbol{\mu}}{\partial \boldsymbol{\mu}_c} = \frac{\partial \boldsymbol{\mu}}{\partial \mathbf{R} \boldsymbol{\mu} + \mathbf{t}} = \mathbf{R}^T$ [S1].
    *   **Pose Jacobian**: $\frac{\partial \boldsymbol{\mu}_c}{\partial \mathbf{T}_i} = \mathbf{I}_3 \otimes [\boldsymbol{\mu}^\top \mathbf{I}] \in \mathbb{R}^{3 \times 1}$, where $\otimes$ is the Kronecker operator and $\mathbf{I}_3$ is the $3 \times 3$ identity matrix [S1].
6.  **Pose Interpolation Jacobian**: The virtual camera pose $\mathbf{T}_i$ is interpolated from SE(3) control knots (e.g., $\mathbf{T}_{start}, \mathbf{T}_{end}$ for linear, or $\mathbf{T}_1, \mathbf{T}_2, \mathbf{T}_3, \mathbf{T}_4$ for cubic B-spline) [S1]. The Jacobian of $\mathbf{T}_i$ with respect to pose adjustments (e.g., $\varepsilon \in se(3)$) is computed using PyPose and PyTorch auto-differentiation [S1].

### Formulas
The complete gradient computation is given by:
$$ \frac{\partial \mathcal{L}}{\partial \mathbf{T}_i} := \left( \sum_{k=0}^{K-1} \frac{\partial \mathcal{L}}{\partial \mathbf{B}_k} \right) \cdot \frac{1}{n} \left( \sum_{i=0}^{n-1} \frac{\partial \mathbf{B}_k}{\partial \mathbf{C}_i} \right) \frac{\partial \mathbf{C}_i}{\partial \theta} \frac{\partial \theta}{\partial \mathbf{T}_i} $$
where:
*   $K$ is the number of pixels [S1].
*   $n$ is the number of virtual cameras [S1].
*   $\theta$ represents the Gaussian parameters [S1].

The specific term for the mean transformation is:
$$ \frac{\partial \mathbf{C}_i}{\partial \boldsymbol{\mu}'} \frac{\partial \boldsymbol{\mu}'}{\partial \mathbf{T}_i} = \frac{\partial \mathbf{C}_i}{\partial \boldsymbol{\mu}} \mathbf{R}^T \frac{\partial \boldsymbol{\mu}_c}{\partial \mathbf{T}_i} $$

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_camera_pose_gradient(
    grad_L_B: torch.Tensor,       # Sum of dL/dB_k over pixels, shape (num_cameras, H, W, C)
    grad_B_C: torch.Tensor,       # 1/n * Sum of dB_k/dC_i over cameras, shape (num_cameras, H, W, C)
    grad_C_mu: torch.Tensor,      # dC_i/d_mu from CUDA backend, shape (num_cameras, H, W, C, num_gaussians, 3)
    R: torch.Tensor,              # Rotation matrices, shape (num_cameras, 3, 3)
    pose_jacobian: torch.Tensor   # dT_i/d_epsilon from PyPose, shape (num_cameras, 6)
):
    # 1. Combine loss and blur gradients (auto-diff terms)
    grad_L_C = grad_L_B * grad_B_C

    # 2. Compute inverse rotation R^T
    R_T = R.transpose(1, 2)

    # 3. Apply inverse rotation to rasterization Jacobian
    # grad_C_mu[..., :3] corresponds to the 3D spatial gradient
    grad_C_mu_rotated = torch.matmul(grad_C_mu, R_T.unsqueeze(1).unsqueeze(1).unsqueeze(1))

    # 4. Contract with pose Jacobian d_mu_c / d_T_i
    # pose_jacobian is precomputed via PyPose/PyTorch auto-diff
    # The Jacobian maps the 3D gradient to the 6D pose adjustment space
    grad_per_gaussian = torch.einsum('niklm,ni->nkm', grad_C_mu_rotated, pose_jacobian)

    # 5. Scale by loss gradient and return
    grad_L_C_expanded = grad_L_C.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    return grad_L_C_expanded * grad_per_gaussian
```

### Edge Cases and Pitfalls
*   **Efficiency vs. Accuracy**: Ignoring $\frac{\partial \boldsymbol{\Sigma}'}{\partial \mathbf{T}_i}$ improves efficiency but omits its contribution to the gradient [S1].
*   **Pose Interpolation**: The method relies on PyPose for SE(3) interpolation. Incorrect implementation of the interpolation or its Jacobian can lead to incorrect gradients [S1].
*   **Dimensionality**: The source specifies $\frac{\partial \boldsymbol{\mu}_c}{\partial \mathbf{T}_i} \in \mathbb{R}^{3 \times 1}$, which implies a specific vectorization or flattening convention for the gradient with respect to the pose parameters [S1].

## Operating characteristics
*   **Strengths**: Enables joint optimization of 3D Gaussians and camera poses, which is crucial for tasks like Bundle Adjusted Deblur Gaussian Splatting [S1].
*   **Limitations**: The approximation of ignoring $\frac{\partial \boldsymbol{\Sigma}'}{\partial \mathbf{T}_i}$ simplifies computation but discards covariance-related pose gradients [S1].
*   **Time Complexity**: Not given in the sources [S1].
*   **Memory Complexity**: Not given in the sources [S1].

## Background
The method was introduced in the supplementary materials of "BAD-Gaussians: Bundle Adjusted Deblur Gaussian Splatting" [S1]. It builds upon the differentiable rasterization of 3D Gaussian Splatting and extends it to support camera pose optimization, similar to approaches in GS-SLAM [S1]. The analytical derivation of the Jacobian w.r.t. camera poses allows for efficient gradient computation without relying solely on numerical differentiation or full auto-diff through the projection matrix, although the implementation still uses auto-diff for the interpolation part [S1].

## Sources
[S1] BAD-Gaussians: Bundle Adjusted Deblur Gaussian Splatting, https://doi.org/10.1007/978-3-031-72698-9_14, fetched 2026-10-26
