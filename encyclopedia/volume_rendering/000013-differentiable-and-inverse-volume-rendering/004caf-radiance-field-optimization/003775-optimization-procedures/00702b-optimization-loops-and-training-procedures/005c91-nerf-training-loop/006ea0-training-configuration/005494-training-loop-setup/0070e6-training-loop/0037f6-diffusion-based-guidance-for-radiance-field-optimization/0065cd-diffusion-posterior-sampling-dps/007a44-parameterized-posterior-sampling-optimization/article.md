# Parameterized Posterior Sampling Optimization

Also called: Adapted DPS, PDPS Optimization, Parameterized Diffusion Posterior Sampling, Parameterized Posterior Sampling

## Overview
Parameterized Posterior Sampling Optimization is an adaptation of Diffusion Posterior Sampling (DPS) designed to jointly reconstruct physical parameters (such as environment maps) and density distributions (such as 3D cloud fields) from a single view [S1]. It differs from standard DPS by treating the physical parameters $\phi$ as learnable variables optimized via Stochastic Gradient Descent (SGD) alongside the diffusion process for the latent $\theta$ [S1]. It builds on [Diffusion Posterior Sampling (DPS)](19471-diffusion-posterior-sampling-dps.md) by introducing a parameterized posterior objective and specific training loop strategies to handle the computational cost of repeated sampling [S1].

## How it works
**Inputs:**
- Observation $y$ (e.g., a target image).
- Measurement function $\mathcal{A}$ or rendering pipeline $\mathcal{R}(\mathcal{D}(\cdot), \phi)$, where $\mathcal{D}$ is the decoder/diffusion model and $\mathcal{R}$ is the renderer [S1].
- Pre-trained unconditional diffusion model $\epsilon_{\Phi}$ [S1].
- Initial physical parameters $\phi$ [S1].
- Number of passes $P$ [S1].

**Outputs:**
- Optimized physical parameters $\hat{\phi}$ [S1].
- Reconstructed latent/density field $\hat{\theta}_0$ [S1].

**Data Structures:**
- $\theta_t$: Latent variable at diffusion time step $t$.
- $\phi$: Vector or tensor of physical parameters.
- $\zeta$: Scalar hyperparameter for DPS guidance strength [S1].
- $\alpha_t, \sigma_t$: Diffusion schedule parameters [S1].

**Parameters:**
- $P$: Number of optimization passes. Typical value: Not given in the sources.
- Time steps: Sample only 100 time steps with a stride of 10 (i.e., $t \in \{100, 90, \dots, 10\}$) rather than all steps [S1].
- $\zeta$: Hyperparameter in range $[0.1, 1.0]$ [S1]. Higher values improve observation alignment but deviate from the prior; lower values preserve the prior but weaken alignment [S1].

**Algorithm Steps:**
1. **Initialization:** Initialize $\phi$ and start the diffusion process from an intermediate noisy point $\theta_k$ (a noisy version of $\theta$ retaining some information) rather than pure noise, to accelerate convergence and avoid local minima [S1].
2. **Outer Loop (Passes):** For $s = 1$ to $P$:
    a. **Gradient Estimation:** Estimate the gradient of the objective function $\mathcal{L}(\phi) = \mathbb{E}_{p(\theta|y; \phi)} [\|y - \mathcal{A}(\theta; \phi)\|_2^2]$ using a single sample $\theta$ obtained from the diffusion process [S1].
    b. **SGD Update:** Update $\phi$ using Stochastic Gradient Descent (SGD) on $\nabla_\phi \|y - \mathcal{A}(\theta; \phi)\|_2^2$ [S1].
    c. **Prior Enforcement:** During initial stages, gradually scale the DPS hyperparameter $\zeta$ from 0.1 to 1 to enforce the prior [S1].
    d. **Refinement (Optional):** Apply an optional refinement step around the middle of the process. Directly optimize the latent $\theta$ without prior supervision to enforce data consistency, avoiding early local minima and end artifacts [S1].
3. **Diffusion Sampling (Inner Loop):** For each pass, run the adapted DPS loop from $t = k$ down to 1 (using the stride of 10) [S1].

**Formulas:**
- **Objective Function:**
  $$ \hat{\phi} = \arg \min_\phi \mathbb{E}_{p(\theta|y; \phi)} [\|y - \mathcal{A}(\theta; \phi)\|_2^2] $$
  where the expectation is taken over the posterior distribution $p(\theta|y; \phi)$ [S1].

- **Gradient Update for $\phi$:**
  $$ \nabla_\phi \|y - \mathcal{A}(\theta; \phi)\|_2^2 $$
  Estimated with a single sample $\theta$ using SGD [S1].

- **DPS Scaling Factor $\zeta_t$:**
  $$ \zeta_t = \frac{\zeta}{\|y - \mathcal{A}(\hat{x}_0(x_t))\|} $$
  where $\zeta$ is the hyperparameter, $y$ is the observation, $\mathcal{A}$ is the measurement function, and $\hat{x}_0(x_t)$ is the estimated clean sample at step $t$ [S1]. Note: In the context of the algorithm, $\mathcal{A}(\hat{x}_0(x_t))$ corresponds to $\mathcal{R}(\mathcal{D}(\hat{\theta}_0), \phi)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parameterized_dps_optimization(y, R, D, epsilon_Phi, phi, P, k, zeta):
    """
    y: Target observation
    R: Renderer
    D: Decoder (part of diffusion model)
    epsilon_Phi: Pre-trained noise prediction model
    phi: Initial physical parameters
    P: Number of passes
    k: Starting time step (e.g., 100)
    zeta: Base DPS hyperparameter
    """
    # Initialize theta from an intermediate noisy point
    theta_t = get_noisy_version_of_theta(k) 
    
    for s in range(1, P + 1):
        # Gradually scale zeta from 0.1 to 1 in initial stages
        current_zeta = scale_zeta(s, P, start=0.1, end=1.0)
        
        # Optional refinement step around the middle of the process
        if s == P // 2:
            theta_t = refine_latent_consistency(theta_t, y, R, phi)
            
        # Run adapted DPS loop
        for t in range(k, 0, -10): # Stride of 10
            # 1. Predict noise
            epsilon = epsilon_Phi(theta_t, t)
            
            # 2. Estimate clean sample x0
            alpha_t = get_alpha(t)
            sqrt_alpha_t = sqrt(alpha_t)
            sqrt_one_minus_alpha_t = sqrt(1 - alpha_t)
            theta_hat_0 = (theta_t - sqrt_one_minus_alpha_t * epsilon) / sqrt_alpha_t
            
            # 3. Compute DPS gradient
            # A(theta; phi) corresponds to R(D(theta_hat_0), phi)
            rendered = R(D(theta_hat_0), phi)
            residual = y - rendered
            norm_residual = norm(residual)
            
            # Avoid division by zero
            if norm_residual < 1e-8:
                norm_residual = 1e-8
                
            # Calculate scaling factor zeta_t
            zeta_t = current_zeta / norm_residual
            
            # Gradient of data fidelity term w.r.t theta_t
            # Note: In practice, this requires backprop through R and D
            grad_theta = compute_gradient_norm_squared(residual, theta_t, R, D, phi)
            
            # 4. DDIM step (standard diffusion update)
            alpha_t_minus_1 = get_alpha(t - 1)
            sigma_t = get_sigma(t)
            sqrt_alpha_t_minus_1 = sqrt(alpha_t_minus_1)
            sqrt_one_minus_alpha_t_minus_1 = sqrt(1 - alpha_t_minus_1)
            
            z = sample_normal()
            theta_prime_t_minus_1 = (sqrt_alpha_t_minus_1 * theta_hat_0 + 
                                      sqrt_one_minus_alpha_t_minus_1 * sigma_t * epsilon + 
                                      sigma_t * z)
            
            # 5. DPS correction step
            theta_t_minus_1 = theta_prime_t_minus_1 - zeta_t * grad_theta
            
            # Update theta for next step
            theta_t = theta_t_minus_1
            
        # 6. Update phi using SGD on a single sample theta_t
        # Reuse theta_t for multiple steps to reduce computational cost [S1]
        rendered_final = R(D(theta_hat_0), phi)
        loss = norm(y - rendered_final)**2
        grad_phi = compute_gradient(loss, phi)
        phi = phi - learning_rate * grad_phi
        
    return phi, theta_hat_0
```

**Edge Cases and Pitfalls:**
- **Computational Cost:** Naive SGD is impractical because evaluating $p(\theta|y; \phi)$ requires thousands of samples [S1]. Strategy: Reuse the same sample $\theta$ for multiple steps in a pass to reduce repeated sampling [S1].
- **Local Minima:** Starting from complete noise can lead to local minima. Starting from an intermediate noisy point helps capture global features early [S1].
- **Hyperparameter Sensitivity:** $\zeta$ must be tuned. Values outside $[0.1, 1.0]$ may lead to poor prior adherence or weak observation alignment [S1].

## Operating characteristics
- **Time Complexity:** High, due to the nested loop of diffusion sampling and parameter optimization. The stride of 10 reduces diffusion steps by 10x, but the outer loop of $P$ passes and SGD updates on $\phi$ adds significant cost [S1].
- **Memory Complexity:** Depends on the latent representation size and the diffusion model size. The monoplanar latent representation is used to compress the cloud database [S1].
- **Strengths:** Jointly optimizes physical parameters and density, allowing for realistic reconstruction of scenes with complex lighting and material properties [S1]. The stride and reuse strategies make it computationally feasible [S1].
- **Limitations:** Sensitive to the choice of $\zeta$ and the initial noisy point. May require careful tuning of the refinement step [S1].
- **When to use:** When reconstructing volumetric scenes (like clouds) where physical parameters (lighting, material) are unknown and need to be inferred alongside the geometry [S1].
- **When not to use:** When only the density field is needed and physical parameters are known or fixed.

## Background
- **Origin:** Proposed in "Light Transport-aware Diffusion Posterior Sampling for Single-View Reconstruction of 3D Volumes" [S1].
- **History:** Developed as an extension of Diffusion Posterior Sampling (DPS) to handle parameterized inverse problems in volumetric rendering, specifically for cloud reconstruction [S1].
- **Applications:** Single-view reconstruction of 3D volumes, particularly clouds, with joint estimation of environment maps and density distributions [S1].

## Sources
[S1] Light Transport-aware Diffusion Posterior Sampling for Single-View Reconstruction of 3D Volumes, https://arxiv.org/abs/2501.05226v3, fetched 2026-10-26
