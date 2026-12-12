# Joint Reconstruction and Motion Compensation via Differentiable Projector

Also called: Differentiable MBIR with Motion Compensation, Joint Cone-Beam CT Reconstruction and Rigid Motion Compensation Using A Differentiable Projector, Joint Image Reconstruction and Motion Estimation

## Overview
This method solves the problem of motion artifacts in Cone-Beam Computed Tomography (CBCT) by jointly estimating the attenuation volume and rigid motion parameters within a single optimization loop [S1]. Unlike sibling methods that rely on gradient-free stochastic optimization [S1] or computationally expensive volume warping via differentiable interpolation [S1], this approach uses a differentiable forward projector to compute analytical gradients for both the image and motion parameters [S1]. It sets itself apart by optimizing a projection-domain data fidelity objective directly, avoiding the need for image-based sharpness criteria or repeated large-volume transformations [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   Log-corrected projection data $p_n$ for $N$ projection frames [S1].
*   System geometry parameters (source-to-detector distance, detector pixel size, etc.) [S1].
*   Initial estimates for volume and motion parameters are not specified in the sources [G].

**Outputs:**
*   Reconstructed attenuation volume $\hat{\mu}$ [S1].
*   Estimated motion parameters $\hat{\theta}_n$ for each view $n$ [S1].

### Data Structures
*   **Image Volume ($\mu$):** A 3D grid of attenuation coefficients [S1].
    *   *Simulation Layout:* $160 \times 160 \times 128$ voxels with spacing $(1.444, 1.444, 1.172)$ mm [S1].
    *   *Physical Study Layout:* $256 \times 256 \times 290$ voxels with spacing $1$ mm [S1].
*   **Motion Parameters ($\theta_n$):** A vector of 6 Degrees of Freedom (DoF) for each view $n$ [S1].
    *   *Layout:* $\theta_n = [t_x, t_y, t_z, \gamma_x, \gamma_y, \gamma_z]$ [S1].
    *   $t_x, t_y, t_z$: Translations along the x, y, z axes [S1].
    *   $\gamma_x, \gamma_y, \gamma_z$: Rotations about the x, y, z axes [S1].
*   **Transformation Matrix ($M$):** A $4 \times 4$ homogeneous transformation matrix representing the rigid motion for a specific view [S1].
    *   *Layout:*
        $$
        M_{4\times4} = \begin{bmatrix} R_{3\times3} & t_{3\times1} \\ 0_{1\times3} & 1 \end{bmatrix}
        $$
        where $R_{3\times3}$ is the rotation matrix derived from $\gamma_x, \gamma_y, \gamma_z$, and $t_{3\times1} = [t_x, t_y, t_z]^T$ [S1].
*   **Projection Data ($p_n$):** 2D array of log-corrected projection data [S1].
    *   *Simulation Layout:* $384 \times 256$ pixels with $1.0$ mm isotropic spacing [S1].
    *   *Physical Study Layout:* Downsampled to $384 \times 384$ pixels with $1.114$ mm spacing [S1].

### Numbered Steps

1.  **Initialize:** Set initial volume $\mu^{(0)}$ and motion parameters $\theta^{(0)}_n$ for all $n=1 \dots N$ [G]. Initialize AdamW optimizer states for $\mu$ and $\theta$ [G].
2.  **Iterate** for $k = 0, 1, \dots$ until convergence [S1].
3.  **Compute Forward Projections:** For each view $n$, construct the motion matrix $M_n$ from $\theta^{(k)}_n$ [G]. Compute the forward projection $\mathcal{P}_{\theta_n}(\mu^{(k)})$ using the differentiable projector [S1].
4.  **Compute Data Loss:** Calculate the projection-domain data fidelity loss:
    $$
    \mathcal{L}_{data}(\mu^{(k)}, \theta^{(k)}) = \sum_{n=1}^{N} \| p_n - \mathcal{P}_{\theta_n}(\mu^{(k)}) \|_2^2
    $$
    where $p_n$ is the measured log-corrected projection and $\mathcal{P}_{\theta_n}(\mu^{(k)})$ is the estimated projection [S1].
5.  **Compute Gradient w.r.t. Image ($\nabla_\mu \mathcal{L}$):**
    $$
    \nabla_\mu \mathcal{L}_{data} = -2 \sum_{n=1}^{N} \mathcal{P}^T_{\theta_n} (p_n - \mathcal{P}_{\theta_n}(\mu^{(k)}))
    $$
    where $\mathcal{P}^T_{\theta_n}$ is the backprojection operator corresponding to the motion state $\theta_n$ [S1].
6.  **Compute Gradient w.r.t. Motion ($\nabla_\theta \mathcal{L}$):**
    Apply the chain rule:
    $$
    \nabla_\theta \mathcal{L}_{data} = \nabla_\mathcal{P} \mathcal{L}_{data} \cdot \nabla_M \mathcal{P} \cdot \nabla_\theta M
    $$
    *   $\nabla_\mathcal{P} \mathcal{L}_{data}$ is derived from the loss function [S1].
    *   $\nabla_\theta M$ is the closed-form gradient of the transformation matrix with respect to the 6 DoF parameters [S1].
    *   $\nabla_M \mathcal{P}$ is the gradient of the projector with respect to the motion matrix $M$, computed using the authors' PyTorch-compatible tools [S1].
7.  **Update Image:**
    $$
    \mu^{(k+1)} = \mu^{(k)} - \text{AdamW}(\nabla_\mu \mathcal{L}_{data}(\mu^{(k)}, \theta^{(k)}))
    $$
    [S1]
8.  **Update Motion:**
    $$
    \theta^{(k+1)}_n = \theta^{(k)}_n - \text{AdamW}(\nabla_\theta \mathcal{L}_{data}(\mu^{(k)}, \theta^{(k)}))
    $$
    for each view $n$ [S1].

### Formulas and Definitions

*   **Point Transformation:** A point $x'$ in the object frame transforms to $x$ in the detector frame via:
    $$
    x_1 = M_{4\times4} x'_1
    $$
    where $x_1$ and $x'_1$ are homogeneous coordinates [S1].
*   **Objective Function:**
    $$
    \hat{\mu}, \hat{\theta} = \arg\min_{\mu, \theta} \mathcal{L}_{data}(\mu, \theta)
    $$
    [S1]
*   **Gradient w.r.t. Image:**
    $$
    \nabla_\mu \mathcal{L}_{data} = -2 \sum_{n=1}^{N} \mathcal{P}^T_{\theta_n} (p_n - \mathcal{P}_{\theta_n}(\mu))
    $$
    [S1]
*   **Gradient w.r.t. Motion:**
    $$
    \nabla_\theta \mathcal{L}_{data} = \nabla_\mathcal{P} \mathcal{L}_{data} \cdot \nabla_M \mathcal{P} \cdot \nabla_\theta M
    $$
    [S1]

### Parameters
*   **Optimizer:** AdamW [S1]. Two separate applications are used: one for $\mu$ and one for $\theta$ [S1].
*   **Motion Range (Simulation):** Jerk motion with amplitudes from 1 mm to 10 mm (translation) and 0.02 rad to 0.2 rad (rotation) [S1].
*   **Motion Range (Physical):** Jerk motion of 5 mm translation and 0.1 rad rotation [S1].

### Edge Cases and Pitfalls
*   **Numerical Instability:** Unlike finite-difference approximations, this method avoids sensitivity to perturbation size [S1].
*   **Memory Constraints:** Unlike methods that warp large volumes repeatedly using differentiable interpolation, this method computes gradients analytically through the projector, reducing memory intensity [S1].
*   **Convergence:** Gradient-based optimization offers improved convergence rates compared to gradient-free methods like CMA-ES, which require evaluating multiple candidate solutions per iteration [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_motion_matrix(theta):
    """
    Constructs the 4x4 homogeneous transformation matrix M from 6 DoF parameters.
    theta: [tx, ty, tz, gx, gy, gz]
    Returns: Tensor of shape (4, 4).
    """
    tx, ty, tz, gx, gy, gz = theta
    # Standard ZYX Euler angle rotation matrix [G]
    cx, sx = torch.cos(gx), torch.sin(gx)
    cy, sy = torch.cos(gy), torch.sin(gy)
    cz, sz = torch.cos(gz), torch.sin(gz)
    R = torch.tensor([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx]
    ], device=theta.device)
    M = torch.eye(4, device=theta.device)
    M[:3, :3] = R
    M[:3, 3] = torch.tensor([tx, ty, tz], device=theta.device)
    return M

def compute_dM_dtheta(theta):
    """
    Computes the closed-form gradient of the 4x4 motion matrix M
    with respect to the 6 DoF parameters theta.
    Returns: Tensor of shape (6, 4, 4).
    """
    tx, ty, tz, gx, gy, gz = theta
    cx, sx = torch.cos(gx), torch.sin(gx)
    cy, sy = torch.cos(gy), torch.sin(gy)
    cz, sz = torch.cos(gz), torch.sin(gz)
    # Derivatives of R w.r.t. Euler angles (ZYX order) [G]
    dR_dgx = torch.tensor([
        [0, -cz*sy, -cz*sy*cx + sz*sx],
        [0, -sz*sy, -sz*sy*cx - cz*sx],
        [0, 0, 0]
    ], device=theta.device)
    dR_dgy = torch.tensor([
        [-sz*cy, -sz*cy*sx, -sz*cy*cx],
        [cz*cy, cz*cy*sx, cz*cy*cx],
        [-cy, -cy*sx, -cy*cx]
    ], device=theta.device)
    dR_dgz = torch.tensor([
        [-sy, -sy*sx, -sy*cx],
        [0, 0, 0],
        [0, 0, 0]
    ], device=theta.device)
    dM_dtheta = torch.zeros(6, 4, 4, device=theta.device)
    dM_dtheta[0, :3, 3] = 1.0  # dM/dtx
    dM_dtheta[1, :3, 3] = 1.0  # dM/dty
    dM_dtheta[2, :3, 3] = 1.0  # dM/dtz
    dM_dtheta[3, :3, :3] = dR_dgx
    dM_dtheta[4, :3, :3] = dR_dgy
    dM_dtheta[5, :3, :3] = dR_dgz
    return dM_dtheta

def joint_reconstruction_motion_compensation(projections, initial_mu, initial_theta, num_iterations, lr=1e-3):
    """
    Jointly reconstructs volume and estimates motion using differentiable projector.
    """
    N = len(projections)
    device = initial_mu.device
    
    mu = initial_mu.clone().requires_grad_(True)
    theta = [t.clone().requires_grad_(True) for t in initial_theta]
    
    optimizer_mu = torch.optim.AdamW([mu], lr=lr)
    optimizer_theta = [torch.optim.AdamW([theta[n]], lr=lr) for n in range(N)]
    
    for k in range(num_iterations):
        optimizer_mu.zero_grad()
        for n in range(N):
            optimizer_theta[n].zero_grad()
            
        projected_views = []
        
        # 1. Forward Projection
        for n in range(N):
            M = compute_motion_matrix(theta[n])
            # Forward projection of mu under motion M
            proj = forward_projector(mu, M)
            projected_views.append(proj)
            
        # Compute data fidelity loss
        loss = sum(torch.sum((projections[n] - projected_views[n]) ** 2) for n in range(N))
            
        # 2. Gradient w.r.t. Image Volume (mu)
        # Eq 5: grad_mu = -2 * sum_n ( P^T_theta_n (p_n - P_theta_n(mu)) )
        grad_mu = torch.zeros_like(mu)
        for n in range(N):
            diff = projections[n] - projected_views[n]
            # Backprojection operator corresponding to motion state theta_n
            backproj = backprojector(diff, theta[n])
            grad_mu -= 2.0 * backproj
            
        # 3. Gradient w.r.t. Motion Parameters (theta)
        # Chain rule: dL/dtheta = dL/dP * dP/dM * dM/dtheta [S1]
        for n in range(N):
            diff = projections[n] - projected_views[n]
            dL_dP = 2.0 * diff
            
            # Gradient of projector w.r.t motion matrix M
            # Computed using authors' PyTorch-compatible tools [S1]
            dP_dM = get_gradient_projector_wrt_motion_matrix(projected_views[n], theta[n])
            
            # Gradient of motion matrix w.r.t theta
            dM_dtheta_list = compute_dM_dtheta(theta[n])
            
            grad_theta_n = torch.zeros(6, device=device)
            for i in range(6):
                # Contract dL/dP, dP/dM, and dM/dtheta_i
                grad_theta_n[i] = torch.sum(dL_dP * dP_dM * dM_dtheta_list[i])
                
            theta[n].grad = grad_theta_n
            optimizer_theta[n].step()
            
        mu.grad = grad_mu
        optimizer_mu.step()
        
    return mu, theta

def forward_projector(volume, M):
    """Standard differentiable forward projection (Siddon ray-tracing) [G]."""
    pass

def backprojector(residual, theta):
    """Standard differentiable backprojection [G]."""
    pass

def get_gradient_projector_wrt_motion_matrix(proj_output, theta):
    """
    Computes dP/dM using the authors' framework [S1].
    Not given in the sources. [G]
    """
    pass
```

## Operating characteristics

*   **Time Complexity:** The method uses gradient-based optimization (AdamW), which converges faster than gradient-free methods like CMA-ES that require multiple candidate evaluations per iteration [S1]. It avoids the computational cost of finite-difference approximations [S1].
*   **Memory Complexity:** It is more memory-efficient than methods that use differentiable interpolation operators to warp large volumes repeatedly, as it computes gradients analytically through the projector framework without repeated warping [S1].
*   **Performance:**
    *   *Simulation:* SSIM improved by 18%, 37%, and 48% for motion amplitudes of (3 mm, 0.06 rad), (6 mm, 0.12 rad), and (9 mm, 0.18 rad) respectively, relative to motion-free ground truth [S1].
    *   *Physical:* Qualitative evaluation showed restored sharpness and anatomical continuity in coronal and sagittal planes under 5 mm translation and 0.1 rad rotation [S1].
*   **Strengths:**
    *   Analytical gradients provide numerical stability compared to finite differences [S1].
    *   Joint optimization avoids the need for separate motion estimation steps or image-based sharpness criteria [S1].
    *   Scalable to high-resolution reconstructions due to lower memory footprint compared to warping-based methods [S1].
*   **Limitations:**
    *   Requires implementation of the specific gradient tools for the projector w.r.t. the motion matrix [S1].
    *   Assumes rigid motion; non-rigid motion is not addressed [S1].
*   **When to Use:** When motion artifacts are present in CBCT data and computational resources allow for GPU-accelerated differentiable projection [G]. It is preferred over CMA-ES for speed and over warping-based methods for memory efficiency [S1].

## Background

*   **Origin:** The method was proposed in the paper "Joint Cone-Beam CT Reconstruction and Rigid Motion Compensation Using A Differentiable Projector" [S1].
*   **History:** It addresses limitations of previous methods: CMA-ES (high computational cost) [S1], finite differences (numerical instability) [S1], L-BFGS (expensive for large-scale problems) [S1], and differentiable interpolation (memory-intensive warping) [S1].
*   **Usage:** Validated in simulation studies using the CQ500 dataset [S1] and physical phantom studies on a CBCT test bench with a flat-panel detector and hexapod robot [S1].

## Sources

[S1] Joint Cone-Beam CT Reconstruction and Rigid Motion Compensation Using A Differentiable Projector., https://doi.org/10.1117/12.3087735, fetched 2026-10-26
