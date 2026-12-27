# Dynamic Tomographic Reconstruction with Motion Identification (DynTomo)

Also called: DynART, DynTomo, Dynamic ART-P-DVC, Dynamic Tomographic Reconstruction with Displacement Field Identification, Dynamic Tomography, Dynamic reconstruction algorithm, PDVC

## Overview
DynTomo is a staggered iterative algorithm that simultaneously reconstructs a deforming 3D volume and identifies its full 2D space-time displacement field from a series of 2D projections [S1]. It solves the problem of tomographic reconstruction when the object undergoes significant deformation during the scan, a scenario where standard static reconstruction methods produce blurry, split, or artifact-ridden results [S1]. It sets itself apart by coupling an Algebraic Reconstruction Technique (DynART) for volume updates with a Projection-based Digital Volume Correlation (PDVC) step for motion identification, using a multiscale Gaussian filtering strategy to handle large displacements [S1].

## How it works

### Inputs and Outputs
*   **Inputs:**
    *   $p(r, \theta)$: A set of $N_\theta$ recorded 2D projections at angles $\theta \in [0, 2\pi)$ [S1].
    *   $N_\theta$: Number of projections [S1].
    *   $N_{scale}$: Number of scales in the multiscale approach (typically starting from a large $\lambda$ down to 0) [S1].
    *   $\epsilon$: Convergence threshold for inner loops [S1].
    *   $N_{DynART}$: Number of inner ART iterations per scale/motion update cycle [S1].
    *   Basis functions: $N_\tau$ time functions $\phi_i(t)$ and $N_s$ spatial shape functions $\Phi_j(x)$ [S1].
*   **Outputs:**
    *   $f(x)$: The reconstructed 3D volume in the reference configuration [S1].
    *   $u(x, t)$: The 2D space-time displacement field mapping reference coordinates $x$ to deformed coordinates at time/angle $t$ [S1].

### Data Structures

**Displacement Field Parametrization**
The displacement field $u(x, t)$ is not stored as a dense grid but is parametrized by a reduced basis to ensure smoothness and reduce degrees of freedom [S1]:
$$ u(x, t) = \sum_{i=1}^{N_\tau} \sum_{j=1}^{N_s} \alpha_{ij} \phi_i(t) \Phi_j(x) $$
*   $\alpha_{ij}$: Scalar amplitude coefficients (the unknowns solved for in the motion identification step) [S1].
*   $\phi_i(t)$: Temporal basis functions. Constraint: $\phi_i(0) = 0$ so that $u(x, 0) = 0$ (reference state) [S1].
*   $\Phi_j(x)$: Spatial basis functions. In the source implementation, these are composed of $C^4$ mesh elements (4-node square elements with bilinear interpolation) [S1].
*   $N_s$: Number of spatial degrees of freedom (e.g., 18 in the source tests) [S1].
*   $N_\tau$: Number of temporal degrees of freedom (e.g., 2 in the checkerboard test) [S1].

**Sensitivity Fields**
During motion identification, sensitivity fields $S_{ij}(r, t)$ are computed:
$$ S_{ij}(r, t) = \phi_i(t) R_\theta(t) [\Phi_j(x) \nabla \tilde{f}(x, t)] $$
where $R_\theta(t)$ is the projection operator at angle $\theta$ (associated with time $t$) and $\nabla \tilde{f}$ is the gradient of the warped volume [S1].

### Pseudocode
The complete procedure is a multiscale, staggered loop [S1]. The operators $R_\theta$ (projection) and $B_\theta$ (backprojection) are standard tomographic transforms.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def DynTomo(p, N_theta, N_scale, epsilon, N_DynART, N_tau, N_s, phi, Phi):
    # Initialization
    u = zeros_like(reference_grid, shape=(N_tau, N_s))  # Displacement amplitudes
    f = zeros_like(volume_grid)                         # Reconstructed volume
    
    for i in range(N_scale, -1, -1):
        lam = 2**i
        # Multiscale Gaussian filtering
        G_lam = lambda r: (1/(2*pi*lam**2)) * exp(-norm(r)**2 / (2*lam**2))
        p_lam = convolve(p, G_lam, axis=(0, 1))  # Convolve projections with Gaussian
        
        rho = p_lam.copy()
        Residual = 1.0 + epsilon  # Force first iteration
        
        while Residual > epsilon:
            # Step A: Volume Reconstruction (DynART)
            f = DynART(p_lam, u, f, N_DynART, N_theta, phi, Phi)
            
            # Step B: Motion Identification (PDVC)
            u = PDVC(f, p_lam, u, N_theta, N_tau, N_s, phi, Phi)
            
            # Step C: Update Residual
            rho_old = rho
            rho = ComputeProjectedResidual(f, u, p_lam, N_theta)
            Residual = norm(rho - rho_old)
            
    return f, u

def DynART(p_lam, u, f, N_DynART, N_theta, phi, Phi):
    n = 1
    f_curr = f.copy()
    permutation = random_permutation(N_theta)
    
    for _ in range(N_DynART):
        for t_idx in permutation:
            tau = t_idx
            # Warp
            f_tilde = advect_volume(f_curr, u, tau)
            # Project
            proj_warped = project(f_tilde, tau)
            # Residual
            rho = p_lam[:, tau] - proj_warped
            # Backproject
            delta_f_tilde = backproject(rho, tau)
            # Unwarp
            delta_f = advect_volume(delta_f_tilde, -u, tau)
            # Update
            f_curr = f_curr + delta_f
        # Apply constraints (e.g., positivity)
        f_curr = clip(f_curr, min=0.0)
        n += 1
    return f_curr

def PDVC(f, p_lam, u, N_theta, N_tau, N_s, phi, Phi):
    u_curr = u.copy()
    rho_old = ComputeProjectedResidual(f, u_curr, p_lam, N_theta)
    Progress = 1.0 + epsilon
    
    while Progress > epsilon:
        # Warp Volume
        f_tilde = advect_volume(f, u_curr, t=None)  # Advect for all t
        # Project Warped Volume
        proj_warped = project(f_tilde, t=None)
        # Compute Residual
        rho = p_lam - proj_warped
        # Check Progress
        Progress = norm(rho - rho_old)
        
        # Compute Sensitivities
        H = zeros((N_tau*N_s, N_tau*N_s))
        b = zeros(N_tau*N_s)
        
        for i in range(1, N_tau + 1):
            for j in range(1, N_s + 1):
                # Gradient of warped volume
                grad_f = compute_gradient(f_tilde)
                # Project gradient weighted by spatial basis
                chi_j = project(Phi[j] * grad_f, t=None)
                # Sensitivity
                S_ij = phi[i] * chi_j
                # Accumulate Hessian and vector
                idx_ij = (i-1)*N_s + (j-1)
                H[:, idx_ij] = S_ij
                b[idx_ij] = dot(rho, S_ij)
        
        # Solve linear system [H] delta_alpha = b
        delta_alpha = solve(H, b)
        
        # Update Displacement
        for i in range(1, N_tau + 1):
            for j in range(1, N_s + 1):
                idx_ij = (i-1)*N_s + (j-1)
                u_curr[i, j] += delta_alpha[idx_ij]
                
        rho_old = rho.copy()
        
    return u_curr
```

### Parameters
*   **$\lambda$ (Gaussian width):** Starts large (e.g., $2^{N_{scale}}$) and halves at each scale step. This captures large displacements first [S1].
*   **$\epsilon$ (Convergence threshold):** Small positive value to stop inner loops when residual or progress drops below this value [S1].
*   **$N_{DynART}$:** Number of ART iterations per motion update. The source uses 60 complete iterations per reconstruction cycle (where a cycle includes both DynART and PDVC steps) [S1].
*   **Basis Functions:** $N_s$ spatial and $N_\tau$ temporal degrees of freedom. The source uses $N_s=18$ (4-node bilinear elements) and $N_\tau=2$ (e.g., linear drift + pulsating mode) [S1].

### Edge Cases and Pitfalls
*   **Motion Regularization:** The method assumes constant optical flow; gray level variations are not modeled in the base implementation [S1]. If gray levels change due to absorption or other effects, errors may occur [S1].
*   **Conditioning:** Rapid spatial or temporal variations in the displacement field can lead to ill-conditioning. The source suggests "weak regularization" (penalizing variations) or "strong regularization" (using smooth basis functions) to improve conditioning [S1].
*   **Reference State:** The parametrization assumes $u(x, 0) = 0$. If the reference state is not at $t=0$, the basis functions $\phi_i(t)$ must be adjusted accordingly [S1].
*   **Noise:** The method is tested with white Gaussian noise (1% of dynamic). Performance degrades with higher noise if regularization is insufficient [S1].

## Operating characteristics

*   **Time Complexity:** The bottleneck is the computation of sensitivity fields, which requires deforming (advection) the volume over the entire time range for every basis function combination [S1].
*   **Memory Complexity:** Requires storing the 3D volume $f(x)$, the displacement field parameters $\alpha_{ij}$, and intermediate sensitivity fields $S_{ij}(r, t)$ for all $r, t, i, j$ [S1]. The sensitivity computation is memory-intensive as it involves projecting the gradient of the warped volume [S1].
*   **Measured Performance:**
    *   **Shepp-Logan Test:** 512x512 pixels, 300 projections, max displacement 37 pixels, 27% strain. Displacement error standard deviation: 3.10 pixels after 60 iterations [S1].
    *   **Checkerboard Test:** 8x8 squares of 35x35 pixels. Max strain ~25%. Displacement error standard deviation < 1.2 pixel after 60 iterations [S1].
    *   **Runtime:** Approximately 1 hour for 60 iterations on 512x512 pixel images (unoptimized code) [S1].
*   **Strengths:**
    *   Handles large displacements and strains (up to 27%) effectively [S1].
    *   Produces sharp edges and correct gray levels compared to standard ART, which produces blurry reconstructions with split parts under large motion [S1].
    *   Multiscale approach ensures convergence even for large initial displacements [S1].
*   **Limitations:**
    *   Computationally expensive due to sensitivity computation [S1].
    *   Assumes constant optical flow; not robust to gray-level variations without extension [S1].
    *   Requires careful selection of basis functions and regularization parameters [S1].
*   **When to Use:** In situ mechanical tests, synchrotron beam-line experiments, and data assimilation where objects deform significantly during scanning [S1].
*   **When Not to Use:** Static objects (standard ART is faster), or scenarios with significant gray-level changes unrelated to geometry (without modification) [S1].

## Background

*   **Origin:** DynTomo was introduced in a 2018 paper by the authors of [S1]. It is derived from Algebraic Reconstruction Techniques (ART) coupled with Projection-based Digital Volume Correlation (P-DVC) [S1].
*   **History:** The method addresses the limitations of standard tomographic reconstruction when applied to dynamic processes [S1]. Previous methods struggled with large displacements, leading to artifacts [S1]. DynTomo was validated on numerical phantoms (Shepp-Logan, checkerboard) with pulsating and drifting motions [S1].
*   **Usage:** Applicable to in situ mechanical tests, synchrotron beam-lines, and data assimilation [S1]. It allows for combined analysis with Digital Volume Correlation (DVC) between well-reconstructed volumes or image segmentation for diagnosis [S1].

## Sources

[S1] Dynamic Tomographic Reconstruction of Deforming Volumes, https://doi.org/10.3390/ma11081395, fetched 2026-10-26
