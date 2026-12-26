# Explicit Radiance Fields

Also called: Explicit Radiance Fields Reconstruction via Gauss-Newton, Non-linear least-squares volumetric reconstruction, PERF (Performant Explicit Radiance Fields), PERF reconstruction, Volumetric reconstruction with explicit voxels

## Overview
Explicit Radiance Fields solve the problem of image-based 3D reconstruction by formulating volumetric reconstruction as a non-linear least-squares optimization problem solved directly on a discrete voxel grid, bypassing neural networks [S2]. Unlike implicit neural representations or methods relying on stochastic gradient descent, this approach uses a Gauss-Newton solver with Preconditioned Conjugate Gradient (PCG) to achieve convergence rates 2–3 orders of magnitude faster than NeRF, while maintaining comparable reconstruction quality [S2]. It distinguishes itself by combining an explicit voxel grid for the foreground with a hierarchical envelope of environment maps to handle 360° scenes and transparent boundaries [S2].

## How it works
**Inputs:** A set of calibrated images of a scene [S2].
**Outputs:** A 3D voxel grid storing color and opacity values, and a set of hierarchical environment maps storing color and opacity [S2].

### Data Structures
1.  **Voxel Grid:** A 3D array where each cell stores:
    *   Color: 3 floating-point values ($C = \{c_r, c_g, c_b\}$).
    *   Differential Opacity: 1 floating-point value ($\sigma$) [S2].
    *   Storage: Stored in a CUDA 3D surface for hardware trilinear interpolation [S2]. Backing storage is copied to regular memory for kernels requiring atomics [S2].
2.  **Environment Maps:** A hierarchical set of cubemaps surrounding the scene [S2].
    *   Structure: Each cubemap face stores color and opacity per texel [S2].
    *   Hierarchy: Distance between maps increases with the square of the distance to the voxel grid [S2].
    *   Storage: Stored in CUDA cube maps [S2].

### Formulas
The method minimizes the sum of squared differences between accumulated ray colors and actual pixel colors [S2].

**Discrete Volume Rendering Equation (Accumulated Color $\hat{H}$):**
$$ \hat{H} = \sum_{t=t_n}^{t_f} \hat{T}(t)(1 - e^{-\sigma(t)\delta(t)})c(t) $$
where $\hat{T}(t) = e^{-\sum_{s=t}^{t_f} \sigma(s)\delta(s)}$ is the accumulated transmittance [S2].

**Objective Function (Non-linear Least-Squares):**
$$ S(x) = 0.5 \sum_{i=1}^{m} r_i(x)^2 $$
where $r_i$ are residuals. For volumetric reconstruction, the specific objective function is:
$$ F[c(t), \sigma(t)] = 0.5 \sum_{t=t_n}^{t_f} \sum_{i=1}^{3} (\hat{H}_i[c_i(t), \sigma(t)] - C_i)^2 $$
where $\hat{H}_i$ is the accumulated color for channel $i$, and $C_i$ is the actual pixel color [S2].

**Gauss-Newton Update:**
$$ x_{i+1} = x_i - (J_r^T J_r)^{-1} J_r^T r(x_i) = x_i + \Delta $$
where $J_r$ is the Jacobian of the residuals, and $\Delta$ is the update step [S2].

**Auxiliary Opacity Penalty ($L$):**
To mitigate view-dependent highlight artifacts (smoke-like artifacts), an auxiliary term penalizes accumulated opacity $\hat{T}$ if it deviates from 0 (transparent) or 1 (opaque):
$$ L = \lambda [-4(\hat{T} - 0.5)^2 + 1] $$
where $\lambda = 0.1$ [S2].

### Parameters
*   **Hierarchical Levels:** 4–5 levels. Resolution doubles per level [S2].
*   **Initial Resolution:** $32^3$ for voxel grid, $32 \times 32$ for cubemaps [S2].
*   **Final Grid Resolution:** Typically $256^3$ or $512^3$ [S2].
*   **Iterations per Level:** $N=30$ [S2].
*   **PCG Iterations:** Typically 1–3 iterations. Exit early if convergence rate is low ($R/R_{prev} > 0.85$) [S2].
*   **Geometrical Decimation Factor ($\alpha$):** 0.7 [S2].
*   **Opacity Threshold:** During rendering of converged scene, if $(1.0 - \hat{T}) < 0.7$, volume is considered fully transparent [S2].
*   **Image Resolution:** Synthetic scenes at half resolution; 360° scenes at quarter resolution [S2].
*   **Environment Maps:** 10 maps surrounding 360° scenes. Resolution $256^2$ or $512^2$ per face [S2].

### Algorithm Steps

1.  **Initialization:**
    *   Initialize voxel grid with random colors and low opacity [S2].
2.  **Hierarchical Optimization Loop:**
    *   For each hierarchical level (from lowest to highest resolution):
        *   For $k = 1$ to $N$ (iterations):
            1.  **Ray Casting & Jittering:**
                *   For each pixel, choose ray origin using two uniformly distributed floats [S2].
                *   Ray-march through the voxel grid. Step length equals the shortest side of a voxel cell [S2].
                *   Jitter sample positions within half a raymarch step before and after uniform steps [S2].
                *   Compute accumulated color $\hat{H}$ using the discrete volume rendering equation [S2].
            2.  **Environment Map Integration:**
                *   Upon exiting the voxel grid, perform intersection tests with environment maps from inner to outer [S2].
                *   Accumulate contribution similarly to the voxel grid [S2].
            3.  **Residual Calculation:**
                *   Compute residuals $r_i = \hat{H}_i - C_i$ for each color channel [S2].
                *   Compute auxiliary penalty $L$ per ray [S2].
            4.  **Jacobian Computation (Analytical Derivatives):**
                *   Compute partial derivatives $\frac{\partial \hat{H}}{\partial c_i}$ and $\frac{\partial \hat{H}}{\partial \sigma_i}$ using the iterative backward algorithm (see Pseudocode below) [S2].
            5.  **Gauss-Newton Step via PCG:**
                *   Solve $A \Delta = b$ where $A = J_r^T J_r$ and $b = -J_r^T r$ using Preconditioned Conjugate Gradient (PCG) [S2].
                *   Compute $Ap$ using the identity $Ap = \sum_i \nabla r_i (\nabla r_i^T p)$ to avoid explicit matrix formation [S2].
                *   Use diagonal Jacobi preconditioner $M = \text{diag}(J_r^T J_r)$ [S2].
                *   Apply line search with backtracking (Algorithm 3) to determine step size $\gamma$ [S2].
                *   Update voxel grid and environment map values: $x_{new} = x_{old} + \gamma \Delta$ [S2].
        *   **Level Up:**
            *   Store result temporarily.
            *   Reallocate buffers for the next higher resolution level [S2].
            *   Populate new buffers with old data via linear interpolation [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def compute_derivatives(sigma, delta, c):
    """Algorithm 1: Iterative algorithm for computation of partial derivatives."""
    N = len(sigma)
    dH_dc = [0.0] * N
    dH_dsigma = [0.0] * N
    V = -sum(sigma[i] * delta[i] for i in range(N))
    G = 0.0
    for i in range(N - 1, -1, -1):
        V -= sigma[i] * delta[i]
        T = math.exp(V)
        abs_term = 1.0 - math.exp(-sigma[i] * delta[i])
        dH_dc[i] = T * abs_term
        dH_dsigma[i] = G + T * abs_term * c[i]
        G = T * delta[i] * math.exp(-sigma[i] * delta[i]) * c[i] - delta[i] * G
    return dH_dc, dH_dsigma

def pcg_solve(A_p, b, x0, M_inv, max_iter=3, eps=1e-6):
    """Algorithm 2: Preconditioned Conjugate Gradient solver."""
    x = list(x0)
    r = [b[i] - A_p(x)[i] for i in range(len(b))]
    R_prev = sum(r[i] * r[i] for i in range(len(r)))
    z = M_inv(r)
    p = list(z)
    k = 0
    while True:
        Ap = A_p(p)
        alpha = sum(r[i] * z[i] for i in range(len(r))) / sum(p[i] * Ap[i] for i in range(len(p)))
        x_new = [x[i] + alpha * p[i] for i in range(len(x))]
        r_new = [r[i] - alpha * Ap[i] for i in range(len(r))]
        R = sum(r_new[i] * r_new[i] for i in range(len(r_new)))
        if R < eps or R / R_prev > 0.85:
            return x_new
        R_prev = R
        z_new = M_inv(r_new)
        beta = sum(r_new[i] * z_new[i] for i in range(len(r_new))) / sum(r[i] * z[i] for i in range(len(r)))
        p = [z_new[i] + beta * p[i] for i in range(len(z_new))]
        r = r_new
        x = x_new
        k += 1

def line_search(initial_gamma, alpha_dec, objective_fn):
    """Algorithm 3: Backtracking line search."""
    gamma = initial_gamma
    mu_prev = float('inf')
    while True:
        mu = objective_fn(gamma)
        if mu > mu_prev:
            return gamma / alpha_dec
        gamma = alpha_dec * gamma
        mu_prev = mu

def optimize_level(grid, env_maps, images, iterations=30):
    """Optimizes a single hierarchical level using Gauss-Newton with PCG."""
    N_params = len(grid)
    for _ in range(iterations):
        ray_gradients = []
        for img in images:
            for pixel in img:
                # Ray casting & jittering
                ray_origin = [pixel.x + random.uniform(-0.5, 0.5), pixel.y + random.uniform(-0.5, 0.5)]
                samples = ray_march(grid, ray_origin)
                samples += intersect_env_maps(env_maps, ray_origin)
                
                # Volume rendering equation
                H_hat = 0.0
                T_acc = 1.0
                for s in samples:
                    sigma_delta = s.sigma * s.delta
                    T_acc *= math.exp(-sigma_delta)
                    H_hat += T_acc * (1.0 - math.exp(-sigma_delta)) * s.color
                
                # Residuals
                r = [H_hat[i] - pixel.color[i] for i in range(3)]
                
                # Derivatives
                dH_dc, dH_dsigma = compute_derivatives(
                    [s.sigma for s in samples],
                    [s.delta for s in samples],
                    [s.color for s in samples]
                )
                ray_gradients.append((r, dH_dc, dH_dsigma, samples))
                
        # Define A_p(p) = sum_i ∇r_i (∇r_i^T p)
        def A_p(p):
            Ap = [0.0] * N_params
            for r_vec, dH_dc, dH_dsigma, samples in ray_gradients:
                dot = 0.0
                for idx, sample in enumerate(samples):
                    voxel_idx = sample.voxel_id
                    dot += dH_dc[idx] * p[voxel_idx]
                for idx, sample in enumerate(samples):
                    voxel_idx = sample.voxel_id
                    Ap[voxel_idx] += dH_dc[idx] * dot
            return Ap
            
        # Preconditioner M_inv (Jacobi)
        diag_A = [0.0] * N_params
        for r_vec, dH_dc, dH_dsigma, samples in ray_gradients:
            for idx, sample in enumerate(samples):
                voxel_idx = sample.voxel_id
                diag_A[voxel_idx] += sum(dH_dc[idx]**2 for _ in range(3))
        def M_inv(r_vec):
            return [r_vec[i] / diag_A[i] if diag_A[i] > 0 else 0.0 for i in range(N_params)]
            
        # b = -J_r^T r
        b_vector = [0.0] * N_params
        for r_vec, dH_dc, dH_dsigma, samples in ray_gradients:
            for idx, sample in enumerate(samples):
                voxel_idx = sample.voxel_id
                b_vector[voxel_idx] -= sum(dH_dc[idx] * r_vec[j] for j in range(3))
                
        delta = pcg_solve(A_p, b_vector, [0.0]*N_params, M_inv)
        
        # Line search
        def obj_fn(gamma):
            return compute_objective(grid, env_maps, images, gamma * delta)
        gamma = line_search(1.0, 0.7, obj_fn)
        
        for i in range(N_params):
            grid[i] += gamma * delta[i]
    return grid
```

### Edge Cases and Pitfalls
*   **Matrix Size:** The matrix $J_r^T J_r$ is too large to form explicitly (e.g., 4TB for a $32^3$ grid) [S2].
*   **View-Dependence:** The method does not consider view-dependent effects [S2].
*   **Sparsity:** $J_r$ is very sparse. Only voxels/texels hit by a ray contribute to the gradient [S2].
*   **Convergence:** PCG may converge slowly. The algorithm exits PCG early if $R/R_{prev} > 0.85$ and proceeds to the next Gauss-Newton iteration [S2].
*   **Transparent Boundaries:** Without environment maps, transparent voxels at the boundary can cause artifacts [S2].

## Operating characteristics
*   **Time Complexity:** 2–3 orders of magnitude faster than NeRF [S2].
*   **Memory Complexity:** High memory usage due to explicit voxel storage [S2].
*   **Quality:** PSNR scores on NERF synthetic holdout views are comparable to NeRF without view-dependence. Lego: 31.08 (Ours) vs 30.48 (NeRF no view-dep); Ficus: 27.54 (Ours) vs 26.89 (NeRF no view-dep) [S2].
*   **Strengths:** Fast convergence, real-time rendering during optimization, explicit representation allows direct inspection [S2].
*   **Limitations:** No view-dependent effects, high memory usage, potentially lower resolution compared to implicit methods for the same memory budget [S1, S2].
*   **When to use:** When fast reconstruction of 360° scenes is required and view-dependent effects are not critical [S2].
*   **When not to use:** When high-resolution view-dependent effects are needed, or memory is severely constrained [S1].

## Background
Explicit Radiance Fields, specifically the PERF method, were introduced by Sverker Rasmuson, Erik Sintorn, and Ulf Assarsson from Chalmers University of Technology in 2022 [S2]. The work formulates volumetric reconstruction as a non-linear least-squares problem, leveraging the Gauss-Newton solver for faster convergence than the stochastic gradient descent used in NeRF [S2]. It builds on the concept of explicit voxel grids, similar to Plenoxels, but adds a hierarchical environment map structure for 360° scenes [S1, S2].

## Sources
[S1] A Survey on 3D Gaussian Splatting, https://doi.org/10.1145/3807511, fetched 2026-10-27
[S2] PERF: Performant, Explicit Radiance Fields, https://doi.org/10.3389/fcomp.2022.871808, fetched 2026-10-26
