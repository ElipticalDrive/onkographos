# Camera Preconditioning

Also called: CamP (Camera Preconditioning), Camera Preconditioning for Neural Radiance Fields

## Overview
Camera Preconditioning (CamP) normalizes and decorrelates camera parameters during Neural Radiance Field optimization by transforming the optimization problem from direct parameters $\boldsymbol{\phi}_i$ to latent preconditioned parameters $\tilde{\boldsymbol{\phi}}_i$ using a per-camera preconditioner matrix $P_i^{-1}$ derived from the covariance of projection derivatives [S1]. It solves ill-conditioning caused by correlated parameters and mixed units (e.g., world-space translation vs. pixel-space focal length) by explicitly scaling updates according to each parameter's sensitivity to the rendered image [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Initial camera parameters $\boldsymbol{\phi}_i^0$ for each camera $i$; a set of randomly sampled 3D points within each camera's frustum; dampening hyperparameters $\lambda$ and $\mu$ [S1].
*   **Outputs:** Preconditioned camera parameters $\boldsymbol{\phi}_i$ used in the NeRF forward pass; latent parameters $\tilde{\boldsymbol{\phi}}_i$ optimized by the gradient descent algorithm [S1].

**Data Structures:**
*   **Camera Parameters ($\boldsymbol{\phi}_i$):** A vector containing the specific parameterization for camera $i$ [S1]. Common parameterizations include:
    *   **SE3:** 6D screw-axis representation (rotation $\mathbf{r}$, translation $\mathbf{v}$) [S1].
    *   **SE3+Focal+Intrinsics:** SE3 augmented with focal length ($f$), principal point ($u_0, v_0$), and radial distortion ($k_1, k_2$) [S1]. Focal length residual is multiplicative: $f' = f \exp(\Delta f)$ [S1].
    *   **FocalPose+Intrinsics:** Joint pose and focal length parameterization, modified as a residual with respect to initial estimates, plus principal point and radial distortion [S1].
    *   **SCNeRF:** 6D rotation, residual 3D translation ($t_x, t_y, t_z$), focal lengths ($f_u, f_v$), principal point ($u_0, v_0$), and radial distortion ($k_1, k_2$) [S1].
*   **Preconditioner ($P_i^{-1}$):** A $k \times k$ matrix where $k$ is the dimension of the camera parameter vector [S1]. Computed as $P_i^{-1} = (\Sigma_{\Pi} + \lambda \text{diag}(\Sigma_{\Pi}) + \mu I)^{-1/2}$ [S1].
*   **Covariance Matrix ($\Sigma_{\Pi}$):** A $k \times k$ matrix representing the covariance of the derivatives of projected points with respect to camera parameters [S1].

**Numbered Steps:**
1.  **Point Sampling:** For each camera $i$, sample $m$ points within its view frustum [S1]. Sample pixel positions $\mathbf{p} = (u, v)$ uniformly [S1]. Sample normalized ray distances $d \in [0, 1]$ uniformly between normalized near and far planes $d \sim U(n, f)$ [S1]. Unnormalize sampled depths using the power ladder transform of Zip-NeRF, with a curve identical to its ray sampling distribution [S1].
2.  **Compute Jacobian:** Compute the Jacobian matrix $J_{\Pi} \in \mathbb{R}^{2m \times k}$ of the projection function $\Pi(\mathbf{x}; \boldsymbol{\phi})$ with respect to the camera parameters $\boldsymbol{\phi}$ at the *initial* parameter estimate $\boldsymbol{\phi}_i^0$ [S1]. The rows correspond to the 2D coordinates of the $m$ projected points [S1].
3.  **Compute Covariance:** Calculate the covariance matrix $\Sigma_{\Pi} = J_{\Pi}^\top J_{\Pi}$ [S1].
4.  **Compute Preconditioner:** Apply dampening to improve conditioning:
    $$ P_i^{-1} = (\Sigma_{\Pi} + \lambda \text{diag}(\Sigma_{\Pi}) + \mu I)^{-1/2} $$
    where $\lambda$ and $\mu$ are dampening hyperparameters, and $I$ is the identity matrix [S1].
5.  **Reformulate Optimization:** Define latent parameters $\tilde{\boldsymbol{\phi}}_i$ such that the actual camera parameters used in the NeRF are $\boldsymbol{\phi}_i = P_i^{-1} \tilde{\boldsymbol{\phi}}_i$ [S1]. This transforms the covariance of the projected points with respect to $\tilde{\boldsymbol{\phi}}_i$ to the identity matrix $I_k$ (ZCA whitening) [S1].
6.  **Optimization Loop:**
    *   For each iteration, compute the loss $\mathcal{L}$ using $\boldsymbol{\phi}_i = P_i^{-1} \tilde{\boldsymbol{\phi}}_i$ [S1].
    *   Update $\tilde{\boldsymbol{\phi}}_i$ using an optimizer (e.g., Adam) [S1].
    *   **Shared Intrinsics:** If intrinsic parameters are shared across cameras, add a variance loss term $\mathcal{L}_{\text{shared}}$ to minimize the variance of these shared parameters [S1].
7.  **Static Preconditioner:** The preconditioner $P_i^{-1}$ is computed once at initialization and kept static during optimization to avoid invalidating the running averages of gradient moments in optimizers like Adam [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_preconditioner(params_0, points_3d, lambda_val, mu_val):
    """Compute the per-camera preconditioner matrix P_inv at initialization."""
    k = len(params_0)
    m = len(points_3d)
    J = np.zeros((2 * m, k))
    # [G] Compute Jacobian of 2D projections w.r.t params_0 via automatic differentiation
    for j in range(k):
        params_plus = params_0.copy()
        params_plus[j] += 1e-5
        # [G] Differentiable pinhole projection with optional lens distortion
        proj_plus = project_points(params_plus, points_3d)
        proj_minus = project_points(params_0, points_3d)
        J[:, j] = (proj_plus - proj_minus) / 2e-5
    Sigma = J.T @ J
    Damped_Sigma = Sigma + lambda_val * np.diag(np.diag(Sigma)) + mu_val * np.eye(k)
    eigenvalues, eigenvectors = np.linalg.eigh(Damped_Sigma)
    eigenvalues = np.maximum(eigenvalues, 1e-10)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(eigenvalues))
    P_inv = eigenvectors @ D_inv_sqrt @ eigenvectors.T
    return P_inv

def project_points(params, points_3d):
    # [G] Standard differentiable projection implementation for the chosen parameterization
    pass

def optimize_cameras(cameras_data, points_3d, lambda_val, mu_val, lr_init, warmup_steps, total_steps):
    """Main optimization loop for Camera Preconditioning."""
    optimized_latent_params = []
    
    for cam in cameras_data:
        phi_0 = cam['params_0']
        cam_id = cam['id']
        
        # 1. Compute static preconditioner at initialization
        P_inv = compute_preconditioner(phi_0, points_3d[cam_id], lambda_val, mu_val)
        P = np.linalg.inv(P_inv)
        
        # 2. Initialize latent parameters: tilde_phi_0 = P @ phi_0
        tilde_phi = P @ phi_0
        grad = np.zeros_like(tilde_phi)
        
        # 3. Optimization loop
        for step in range(total_steps):
            # Map latent parameters to actual camera parameters
            phi = P_inv @ tilde_phi
            
            # 4. Compute loss and gradient via differentiable rendering
            # [G] Standard differentiable volume rendering forward/backward pass w.r.t phi
            loss, grad_phi = render_and_backprop(phi, points_3d[cam_id])
            
            # Transform gradient to latent space: dL/d(tilde_phi) = P_inv^T @ dL/d(phi)
            grad = P_inv.T @ grad_phi
            
            # 5. Apply learning rate schedule
            # Warmup: cosine decay from 1e-8 to 1 for first warmup_steps
            if step < warmup_steps:
                warmup = 0.5 * (1 - np.cos(np.pi * step / warmup_steps)) * (1 - 1e-8) + 1e-8
            else:
                warmup = 1.0
            # Logarithmic decay from 1e-3 to 1e-4 over total_steps
            lr = lr_init * (10**(-3 + (step / total_steps) * (-1))) * warmup
            
            # 6. Update latent parameters (e.g., Adam step)
            # [G] Standard optimizer update step using grad and lr
            tilde_phi -= lr * grad
            
            # 7. Handle shared intrinsic variance loss if applicable
            if cam.get('shared_intrinsics'):
                # [G] Compute variance loss and gradient for shared intrinsics
                pass
                
    return optimized_latent_params

def render_and_backprop(phi, points_3d):
    # [G] Standard differentiable volume rendering implementation
    pass
```

**Parameters:**
*   $\lambda$: Dampening parameter for the diagonal of the covariance matrix. Typical value: $10^{-1}$ [S1].
*   $\mu$: Dampening parameter for the identity matrix added to the covariance matrix. Typical value: $10^{-8}$ [S1].
*   Learning Rate for Camera Parameters: Logarithmically decays from $10^{-3}$ to $10^{-4}$ over training [S1].
*   Warmup Multiplier: Cosine-decayed from $10^{-8}$ to $1$ for the first 2500 iterations [S1].
*   Variance Loss Weights (Shared Intrinsics): Focal length $10^{-1}$, Principal Point $10^{-2}$, Radial Distortion $10^{-2}$ [S1].

**Edge Cases and Pitfalls:**
*   **Dynamic Re-parameterization:** Avoid updating the preconditioner during optimization. Dynamic updates render the running averages of gradient moments used in optimizers like Adam inaccurate [S1].
*   **Lens Distortion:** Lens distortion parameters can cause very small changes to dramatically affect point projection, making the covariance matrix ill-conditioned. Dampening parameters $\lambda$ and $\mu$ are especially important in this case [S1].
*   **Local Minima:** Preconditioning does not always prevent falling into local minima (e.g., white floaters in synthetic NeRF dataset due to bad camera poses) [S1].

## Operating characteristics
*   **Time Complexity:** The preconditioner computation involves eigendecomposition of a $k \times k$ matrix, where $k$ is the number of camera parameters (typically small, e.g., 10-20) [S1]. Training time is approximately 2 hours on 8 NVIDIA V100 GPUs for 25,000 steps [S1].
*   **Memory Complexity:** Requires storing the preconditioner matrix $P_i^{-1}$ for each camera ($O(k^2)$ per camera) and the sampled points [S1].
*   **Measured Performance:** On the perturbed 360 dataset, preconditioning improves PSNR between 4.3 and 6.8 dB for all camera parameterizations [S1]. On the perturbed synthetic dataset, FocalPose+Intrinsics with CamP achieves PSNR 28.29, SSIM 0.930, LPIPS 0.064, and camera metrics $R=0.420^\circ$, $p=0.186$, $f=54.3$ px [S1].
*   **Strengths:** Decorrelates parameter effects and normalizes their scale, leading to improved convergence and accuracy. Handles mixed units and correlated parameters better than per-parameter scaling or Adam [S1].
*   **Limitations:** Does not guarantee escape from local minima. The preconditioner is computed once at initialization based on the initial camera parameter estimate [S1].

## Background
Camera Preconditioning (CamP) was introduced by K. Park et al. in the paper "CamP: Camera Preconditioning for Neural Radiance Fields" (ACM Trans. Graph., Vol. 42, No. 6, Article 208, December 2023) [S1]. It builds on the observation that naive camera parameterizations in NeRF optimization are ill-conditioned due to differences in parameter magnitude (e.g., world units vs. pixels) and spurious correlations [S1]. The method draws inspiration from numerical methods, specifically the Zero Component Analysis (ZCA) whitening transform, to design a per-camera preconditioner [S1]. It is implemented on top of ZipNeRF and used on datasets like 360, Perturbed-360, Perturbed-Synthetic, and ARKit [S1].

## Sources

[S1] CamP: Camera Preconditioning for Neural Radiance Fields, https://doi.org/10.1145/3618321, fetched 2026-10-30
