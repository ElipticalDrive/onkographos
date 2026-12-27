# Parameterized Posterior Sampling Optimization

Also called: Adapted DPS, PDPS Optimization, Parameterized Diffusion Posterior Sampling, Parameterized Posterior Sampling

## Overview
Parameterized Posterior Sampling Optimization is an adaptation of Diffusion Posterior Sampling (DPS) that jointly reconstructs physical parameters (such as environment maps) and density distributions (such as 3D cloud fields) from a single view [S1]. It differs from standard DPS by treating the physical parameters $\phi$ as learnable variables optimized via Stochastic Gradient Descent (SGD) alongside the diffusion process for the latent $\theta$ [S1]. It builds on [Diffusion Posterior Sampling (DPS)](19471-diffusion-posterior-sampling-dps.md) by introducing a parameterized posterior objective and specific training loop strategies to handle the computational cost of repeated sampling [S1].

## How it works
**Inputs:**
- Observation $y$ (e.g., a target image) [S1].
- Rendering pipeline $\mathcal{R}(\mathcal{D}(\cdot), \phi)$, where $\mathcal{D}$ is the decoder/diffusion model and $\mathcal{R}$ is the renderer [S1].
- Pre-trained unconditional diffusion noise prediction model $\epsilon_{\Phi}$ [S1].
- Initial physical parameters $\phi$ [S1].
- Starting noisy latent $\theta_k$ (an intermediate noisy version of $\theta$ retaining some information) [S1].
- Number of passes $P$ [S1].

**Outputs:**
- Optimized physical parameters $\hat{\phi}$ [S1].
- Reconstructed latent/density field $\hat{\theta}_0$ [S1].

**Data Structures:**
- $\theta_t$: Latent variable at diffusion time step $t$ [S1].
- $\phi$: Vector or tensor of physical parameters [S1].
- $\zeta$: Scalar hyperparameter for DPS guidance strength [S1].
- $\alpha_t, \sigma_t$: Diffusion schedule parameters [S1].

**Parameters:**
- $P$: Number of optimization passes. Typical value: Not given in the sources.
- Time steps: Sample only 100 time steps with a stride of 10 (i.e., $t \in \{k, k-10, \dots, 10\}$) rather than sampling all steps [S1].
- $\zeta$: Hyperparameter in range $[0.1, 1.0]$ [S1]. Higher values improve observation alignment but deviate from the prior; lower values preserve the prior but weaken alignment [S1].

**Algorithm Steps:**
1. **Initialization:** Initialize $\phi$ and start the diffusion process from an intermediate noisy point $\theta_k$ rather than pure noise to accelerate convergence and avoid local minima [S1].
2. **Outer Loop (Passes):** For $s = 1$ to $P$:
    a. **Prior Enforcement:** Gradually scale the DPS hyperparameter $\zeta$ from 0.1 to 1 during the initial stages to enforce the prior [S1].
    b. **Refinement (Optional):** Apply an optional refinement step around the middle of the process to enforce data consistency by directly optimizing the latent without prior supervision, avoiding early local minima and end artifacts [S1].
    c. **Diffusion Sampling:** Run the adapted DPS loop from $t = k$ down to 1 with a stride of 10 [S1].
    d. **Parameter Update:** Optimize $\phi$ using SGD on the objective function using the current sample $\theta$ [S1].
3. **Sampling Strategy:** Reuse the same sample $\theta$ for multiple steps in a pass to reduce repeated sampling and lower computational cost [S1].

**Formulas:**
- **Objective Function:**
  $$ \hat{\phi} = \arg \min_\phi \mathbb{E}_{p(\theta|y; \phi)} [\|y - \mathcal{A}(\theta; \phi)\|_2^2] $$
  where the expectation is taken over the posterior distribution $p(\theta|y; \phi)$ and $\mathcal{A} \equiv \mathcal{R}(\mathcal{D}(\cdot), \phi)$ [S1].

- **Gradient Update for $\phi$:**
  $$ \nabla_\phi \|y - \mathcal{A}(\theta; \phi)\|_2^2 $$
  Estimated with a single sample $\theta$ using Stochastic Gradient Descent (SGD) [S1].

- **DPS Scaling Factor $\zeta_t$:**
  $$ \zeta_t = \frac{\zeta}{\|y - \mathcal{A}(\hat{x}_0(x_t))\|} $$
  where $\zeta$ is the hyperparameter, $y$ is the observation, $\mathcal{A}$ is the measurement function, and $\hat{x}_0(x_t)$ is the estimated clean sample at step $t$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parameterized_dps_optimization(y, R, D, epsilon_Phi, phi, P, k, zeta, lr_phi, lr_refine, alpha_schedule, sigma_schedule):
    theta_t = theta_k  # Intermediate noisy starting point [S1]

    for s in range(1, P + 1):
        # Gradually scale zeta from 0.1 to 1 during initial stages [S1]
        current_zeta = 0.1 + 0.9 * min(1.0, s / P)

        # Optional refinement step around the middle to enforce data consistency [S1]
        if s == P // 2:
            for _ in range(10):
                # Directly optimize the latent without prior supervision [S1]
                rendered = R(D(theta_t), phi)
                loss_refine = sum((y - rendered) ** 2)
                grad_refine = compute_gradient(loss_refine, theta_t)  # Standard automatic differentiation [G]
                theta_t = theta_t - lr_refine * grad_refine

        # Inner diffusion loop with stride of 10 [S1]
        for t in range(k, 0, -10):
            epsilon = epsilon_Phi(theta_t, t)
            alpha_t = alpha_schedule[t]
            theta_hat_0 = (theta_t - sqrt(1 - alpha_t) * epsilon) / sqrt(alpha_t)

            rendered = R(D(theta_hat_0), phi)
            residual = y - rendered
            norm_residual = sqrt(sum(residual ** 2))
            if norm_residual < 1e-8:
                norm_residual = 1e-8
            # Proportionally amplified due to stride of 10 [S1]
            zeta_t = current_zeta / norm_residual

            # Gradient of data fidelity term w.r.t theta_t [S1]
            grad_theta = compute_gradient(sum((y - R(D(theta_hat_0), phi)) ** 2), theta_t)

            alpha_t_minus_1 = alpha_schedule[t - 1]
            sigma_t = sigma_schedule[t]
            z = sample_normal_like(theta_t)
            theta_prime_t_minus_1 = (sqrt(alpha_t_minus_1) * theta_hat_0 +
                                      sqrt(1 - alpha_t_minus_1) * sigma_t ** 2 * epsilon +
                                      sigma_t * z)
            theta_t_minus_1 = theta_prime_t_minus_1 - zeta_t * grad_theta
            theta_t = theta_t_minus_1

        # Optimize phi using SGD on the objective function using the current sample theta [S1]
        # Reuse the same sample theta for multiple steps in a pass to reduce computational cost [S1]
        loss_phi = sum((y - R(D(theta_hat_0), phi)) ** 2)
        grad_phi = compute_gradient(loss_phi, phi)  # Standard automatic differentiation [G]
        phi = phi - lr_phi * grad_phi

    return phi, theta_hat_0

def compute_gradient(loss, x):
    # Standard automatic differentiation routine [G]
    return loss.gradient(x)

def sample_normal_like(x):
    # Sample from standard normal distribution with same shape as x [G]
    return standard_normal_distribution(shape=x.shape)
```

**Edge Cases and Pitfalls:**
- **Computational Cost:** Naive SGD is impractical because evaluating $p(\theta|y; \phi)$ requires thousands of samples [S1]. Strategy: Reuse the same sample $\theta$ for multiple steps in a pass to reduce repeated sampling [S1].
- **Local Minima:** Starting from complete noise is avoided; instead, sampling begins from an intermediate noisy point to accelerate convergence and prevent premature convergence to local minima [S1].
- **Hyperparameter Sensitivity:** $\zeta$ must be tuned [S1]. Values outside $[0.1, 1.0]$ may lead to poor prior adherence or weak observation alignment [S1].

## Operating characteristics
- **Time Complexity:** High, due to the nested loop of diffusion sampling and parameter optimization [S1]. The stride of 10 reduces diffusion steps, and reusing the same sample $\theta$ for multiple steps in a pass reduces repeated sampling [S1].
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Jointly optimizes physical parameters and density, allowing for realistic reconstruction of scenes with complex lighting and material properties [S1]. The stride and reuse strategies make it computationally feasible [S1].
- **Limitations:** Sensitive to the choice of $\zeta$ and the initial noisy point [S1]. May require careful tuning of the refinement step [S1].
- **When to use:** When reconstructing volumetric scenes (like clouds) where physical parameters (lighting, material) are unknown and need to be inferred alongside the geometry [S1].

## Background
- **Origin:** Proposed in "Light Transport-aware Diffusion Posterior Sampling for Single-View Reconstruction of 3D Volumes" [S1].
- **History:** Developed as an extension of Diffusion Posterior Sampling (DPS) to handle parameterized inverse problems in volumetric rendering, specifically for cloud reconstruction [S1].
- **Applications:** Single-view reconstruction of 3D volumes, particularly clouds, with joint estimation of environment maps and density distributions [S1].

## Sources
[S1] Light Transport-aware Diffusion Posterior Sampling for Single-View Reconstruction of 3D Volumes, https://arxiv.org/abs/2501.05226v3, fetched 2026-10-26
