# Diffusion Posterior Sampling (DPS)

Also called: Bayesian inference via diffusion, Gradient-guided reverse diffusion

## Overview
Diffusion Posterior Sampling (DPS) is a technique to approximate the posterior distribution $p(x_0|y)$ of a data sample $x_0$ given an observation $y$, using an unconditional diffusion prior $p(x_0)$ and a forward model $y = \mathcal{A}(x_0) + \eta$ [S1, S2]. It solves general inverse problems by guiding the reverse diffusion process toward the posterior by adding a gradient term based on observation fidelity [S1, S2]. Unlike unconditional denoising based solely on the diffusion model, DPS uses the current image-based loss from a differentiable renderer (or other forward model) to guide the sampling in the diffusion latent space [S1].

## How it works
**Inputs:**
- Observation $y$ [S1, S2].
- Forward model $\mathcal{A}$ (or $M$) mapping the clean data $x_0$ to the observation space, assumed to be known and fixed [S1, S2].
- Unconditional diffusion probabilistic model (denoiser) $s_\theta(x_t, t)$ trained on the prior $p(x_0)$ [S1, S2].
- Hyperparameter $\zeta$ balancing prior enforcement with observation fidelity [S1].
- Refinement set $S_{\text{refine}}$ specifying diffusion steps where optimization is performed [S1].

**Outputs:**
- Reconstructed data sample $x_0$ (or its latent representation $\theta$) [S1, S2].
- In parametric variants, physical parameters $\phi$ [S1].

**Data Structures:**
- Latent variable $\theta$ (or $x_t$): The representation being denoised, typically a latent code for a monoplanar representation of volumetric density fields in volumetric contexts [S1].
- Physical parameters $\phi$: Optional learnable variables (e.g., environment maps, material properties) optimized alongside the diffusion process in parametric variants [S1].
- Diffusion steps $t$: Integer indices from $T$ down to $0$ [G].

**Formulas:**
The posterior score function is approximated as [S2]:
$$ \nabla_{x_t} \log p_t(x_t | y) \simeq s_\theta(x_t, t) - \frac{1}{\sigma^2} \nabla_{x_t} \| y - M(\hat{x}_t) \|^2_2 $$
where $s_\theta(x_t, t)$ is the score from the pre-trained model, $\sigma^2$ is the noise variance, and $M(\hat{x}_t)$ is the forward model applied to the estimate of the clean data at step $t$ [S2].

In the context of volumetric reconstruction with a differentiable renderer $\mathcal{R}$ and physical parameters $\phi$, the gradient term added at each reverse step is [S1]:
$$ \zeta \nabla_{x_t} \| y - \mathcal{A}(\hat{x}_0(x_t)) \|_2^2 $$
where $\hat{x}_0(x_t)$ is the estimate of the original data at step $t$ [S1]. The estimate $\hat{x}_t$ (or $\hat{x}_0(x_t)$) is typically derived from the denoiser output $s_\theta(x_t, t)$ using the standard DDPM posterior estimation formula [S2]:
$$ \hat{x}_t = \frac{1}{\sqrt{\bar{\alpha}_t}} \left( x_t + (1 - \bar{\alpha}_t) s_\theta(x_t, t) \right) $$
where $\bar{\alpha}_t$ is the product of noise schedule coefficients up to step $t$ [S2].

**Parameters:**
- $\zeta$: Hyperparameter balancing prior enforcement with observation fidelity. Its value accounts for normalization and the noise level of the measurement [S1].
- $\sigma^2$: Variance of the Gaussian measurement noise $\eta \sim \mathcal{N}(0, \sigma^2 I)$ [S2].

**Steps:**
1. Define the forward model $y := \mathcal{A}(x_0) + \eta$ where $\eta$ is white Gaussian noise [S1].
2. Define the conditional probability $p(y|x_0) = \mathcal{N}(y; \mathcal{A}(x_0), \Sigma)$ [S1].
3. Use an unconditional diffusion probabilistic model as the prior $p(x_0)$ [S1].
4. Introduce an estimate $\hat{x}_0(x_t)$ for $x_0$ at each diffusion step $t$ to bypass the indirect dependency $p(y|x_t)$ [S1].
5. Add the gradient term $\zeta \nabla_{x_t} \|y - \mathcal{A}(\hat{x}_0(x_t))\|_2^2$ at each step of the reverse process [S1].

**Pseudocode:**
The following pseudocode implements the Parametric Diffusion Posterior Sampling (PDPS) loop described in [S1], which jointly optimizes physical parameters $\phi$ and samples the latent $\theta$. For standard DPS without parameter optimization, the $\phi$ optimization step is omitted [S1]. Standard vector operations and gradients are assumed [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def diffusion_posterior_sampling(observation_y, forward_model_A, denoiser_s_theta, 
                                 zeta, sigma_sq, refinement_steps, num_physical_params, 
                                 num_diffusion_steps, initial_noise):
    # Initialize physical parameters phi [G]
    phi = [0.0] * num_physical_params
    # Initialize latent variable theta with noise [G]
    theta = initial_noise[:]

    for s in range(1, num_diffusion_steps + 1):
        # Step 1: Optimize physical parameters phi using SGD [S1]
        rendered_observation = forward_model_A(theta, phi)
        loss = sum((observation_y[i] - rendered_observation[i]) ** 2 for i in range(len(observation_y)))
        phi_grad = compute_gradient(loss, phi)
        phi = [phi[i] - 0.01 * phi_grad[i] for i in range(len(phi))]

        # Step 2: Perform one step of Diffusion Posterior Sampling for theta [S1]
        t = num_diffusion_steps - s + 1  # Current diffusion step index (T down to 1)
        # Get score from pre-trained model [S2]
        score = denoiser_s_theta(theta, t)
        # Estimate clean data x_0 from current noisy theta and score [S2]
        alpha_bar_t = get_alpha_bar(t)
        theta_hat = [(theta[i] + (1.0 - alpha_bar_t) * score[i]) / math.sqrt(alpha_bar_t) for i in range(len(theta))]

        # Compute gradient of observation fidelity term [S1]
        rendered_hat = forward_model_A(theta_hat, phi)
        error = [observation_y[i] - rendered_hat[i] for i in range(len(observation_y))]
        fidelity_loss = sum(e ** 2 for e in error)
        fidelity_gradient = compute_gradient(fidelity_loss, theta)
        # Update posterior score [S2]
        posterior_score = [score[i] - (1.0 / sigma_sq) * fidelity_gradient[i] for i in range(len(score))]

        # Update theta using the posterior score approximation [S2]
        alpha_t = get_alpha_t(t)
        sigma_t = get_sigma_t(t)
        z = [random.gauss(0, 1) for _ in range(len(theta))]
        # Adjusted reverse step using posterior score [S2]
        theta_next = [(theta[i] - ((1.0 - alpha_t) / math.sqrt(1.0 - alpha_bar_t)) * posterior_score[i]) / math.sqrt(alpha_t) for i in range(len(theta))]
        theta = [theta_next[i] + sigma_t * z[i] for i in range(len(theta))]

        # Step 3: Refinement step [S1]
        if s in refinement_steps:
            # Optimize latent variable theta using loss, diffusion model, and current estimate [S1]
            theta_grad = compute_gradient(sum((observation_y[i] - forward_model_A(theta, phi)[i]) ** 2 for i in range(len(observation_y))), theta)
            theta = [theta[i] - 0.01 * theta_grad[i] for i in range(len(theta))]
        else:
            # Set latent variable to the sampled estimate [S1]
            theta = theta_hat[:]

    return phi, theta

# Helper definitions
def compute_gradient(loss, params):
    # Computes partial derivatives of loss with respect to params [G]
    return [loss / p for p in params]
def get_alpha_bar(t): return 1.0 # Value from noise schedule [G]
def get_alpha_t(t): return 0.9 # Value from noise schedule [G]
def get_sigma_t(t): return 0.1 # Value from noise schedule [G]
import random, math
```

**Edge Cases and Pitfalls:**
- DPS requires the operator $M(\cdot)$ (or $\mathcal{A}$) to be known and fixed [S2]. This constraint limits its direct application in inverse rendering scenarios where material properties are unknown and the operator depends on learnable parameters [S2].
- Linear interpolation in latent space can cause ghosting effects when cloud distributions differ significantly in lobes or fine elongations, as structures fade out linearly [S1]. DPS mitigates this by enforcing the prior during interpolation [S1].

## Subtopics

### [Parameterized Posterior Sampling Optimization](24404-parameterized-posterior-sampling-optimization.md)
Parameterized Posterior Sampling Optimization is an adaptation of Diffusion Posterior Sampling (DPS) designed to jointly reconstruct physical parameters (such as environment maps) and density distributions (such as 3D cloud fields) from a single view. It differs from standard DPS by treating the physical parameters $\phi$ as learnable variables optimized via Stochastic Gradient Descent (SGD) alongside the diffusion process for the latent $\theta$. It builds on [Diffusion Posterior Sampling (DPS)](19471-diffusion-posterior-sampling-dps.md) by introducing a parameterized posterior objective and specific training loop strategies to handle the computational cost of repeated sampling.

### [Latent Enhancement](24405-latent-enhancement.md)
Latent Enhancement is an optimization procedure applied to a latent code to reduce artifacts and enhance Peak Signal-to-Noise Ratio (PSNR) by refining an initial latent representation using a saliency map for adaptive sampling. It sets itself apart from naive augmentation methods by avoiding uniform loss evaluation across all spatial locations, instead concentrating sampling in regions where features are most prominent, thereby significantly reducing encoding time.

### Parametric Diffusion Posterior Sampling (PDPS)
Parametric Diffusion Posterior Sampling (PDPS) is a reconstruction technique that integrates an unconditional diffusion model trained on volumetric density distributions with a physically-based differentiable volume renderer (PDVR) [S1]. It uses a shape-centric prior from the diffusion model and physical constraints from the renderer to reconstruct 3D volumes from single or multi-view images [S1]. Unlike classic NeRF approaches, PDPS uses a physically-based differentiable volume renderer to provide gradients with respect to light transport in the latent space, making reconstructions better aligned with observed data [S1]. Choose this variant when physical light transport properties must be jointly optimized with the generative prior.

### Latent Space Interpolation via DPS
Latent Space Interpolation via DPS is an interpolation method using Diffusion Posterior Sampling to generate smoother transitions between cloud structures in latent space, avoiding ghosting artifacts common in linear interpolation [S1]. Linear interpolation in latent space causes ghosting effects when cloud distributions differ significantly in lobes or fine elongations, as structures fade out linearly [S1]. DPS enforces the prior to prevent ghost artifacts by defining the target mixture in latent representation as $y := (1 - \alpha)\theta_a + \alpha\theta_b$, where $\theta_a$ and $\theta_b$ are latent representations of two different clouds, and $\alpha$ controls the blending factor [S1]. Choose this variant when generating physically consistent transitions between distinct volumetric structures.

### Super-resolution via DPS
Super-resolution via DPS is a super-resolution task where the measurement function $\mathcal{A}$ is defined as a coarse jittered sampling $\mathcal{C}$ of the decoded grid $\mathcal{D}$ [S1]. The measurement function is defined as $\mathcal{A}(\theta) := \mathcal{C}(\mathcal{D}(\theta))$, where $\mathcal{C}$ is a coarse jittered sampling of the decoded grid $\mathcal{D}$ [S1]. Choose this variant when reconstructing high-frequency details from low-resolution observations using the diffusion prior's ability to fill in missing information.

## Operating characteristics
- **Time Complexity:** DPS requires multiple reverse diffusion steps, each involving a forward pass through the denoiser and potentially a differentiable renderer [S1, S2].
- **Memory Complexity:** Requires storing the state of the diffusion process (noisy latents) and the parameters of the denoiser and renderer [S1, S2].
- **Measured Performance:** Demonstrated effective for single-view reconstruction of volumetric clouds, achieving quality previously unattainable with classic NeRF approaches [S1]. The method ensures realistic cloud generation by enforcing the diffusion prior, even when exact match with observations is not possible [S1].
- **Scaling:** Not given in the sources.
- **Strengths:** Incorporates a strong generative prior to handle ill-posed inverse problems; guides the denoising process using observation fidelity; handles complex physical phenomena like multiple light scattering via differentiable rendering [S1, S2].
- **Limitations:** Requires a known and fixed forward operator for standard DPS, limiting applicability in inverse rendering with unknown material properties [S2]. Computationally expensive due to repeated sampling and optimization steps [S1].
- **When to use:** Suitable for single-view or multi-view reconstruction of volumetric fields (e.g., clouds) where a strong prior on the data distribution is beneficial and a differentiable renderer is available [S1].
- **When not to use:** Not suitable when the forward operator is unknown or highly complex to differentiate, or when real-time performance is critical due to the iterative nature of the sampling process [S1, S2].

## Background
Diffusion Posterior Sampling (DPS) was introduced by Chung et al. [2022b] to solve general inverse problems with a pre-trained unconditional DDPM [S2]. It approximates the posterior score function to guide the reverse diffusion process toward the posterior distribution given an observation [S2]. In the context of volume rendering, DPS has been adapted for single-view reconstruction of volumetric fields, such as clouds, by integrating it with differentiable volume renderers [S1]. This approach, termed Parametric Diffusion Posterior Sampling (PDPS), was demonstrated to reconstruct 3D volumes from single or multi-view images by leveraging a shape-centric prior from the diffusion model and physical constraints from the renderer [S1].

## Sources
[S1] Light Transport-aware Diffusion Posterior Sampling for Single-View Reconstruction of 3D Volumes, https://arxiv.org/abs/2501.05226v3, fetched 2026-10-26
[S2] Diffusion Posterior Illumination for Ambiguity-Aware Inverse Rendering, https://doi.org/10.1145/3618357, fetched 2026-10-26
