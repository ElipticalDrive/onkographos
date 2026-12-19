# DDPM Posterior Sampling with Adaptive Step Size

Also called: Joint Denoising and Material Optimization, Posterior Score Sampling

## Overview
This method performs inverse rendering by jointly denoising an environment map using a Diffusion Posterior Sampling (DPS) prior while simultaneously optimizing material parameters (base color, roughness, metallic) to fit observed input images [S1]. It differs from standard denoising by interleaving the diffusion sampling steps with gradient-based material optimization, using an adaptive step size parameter $\rho$ to balance the trade-off between the realism of the generative prior and the fidelity to the input observations [S1].

## How it works
**Inputs:**
*   Input images $\hat{y}_i$ for $i=1 \dots m$ [S1].
*   Corresponding camera poses $\mathbf{c}_i$ [S1].
*   A pre-trained DDPM model for seamless spherical environment maps (architecture from [Nichol and Dhariwal 2021]) [S1].
*   A differentiable renderer $R(\cdot)$ capable of path tracing environment maps [S1].

**Outputs:**
*   Optimized material parameters $\mathbf{k}_{arm}$ (base color, roughness, metallic texture maps) [S1].
*   A clean, seamless environment map $x_0$ [S1].

**Data Structures:**
*   Environment map $x_t$: A spherical texture representing the illumination at diffusion step $t$ [S1]. Initialized via Mitsuba3 reconstruction [S1].
*   Material parameters $\mathbf{k}_{arm}$: Texture maps for base color, roughness, and metallic [S1].
*   Optimizer: Adam [S1].

**Parameters:**
*   Learning rate: $1 \times 10^{-2}$ for all parameters during initialization [S1].
*   Denoising steps: 1000 [S1].
*   Refinement iterations: 200 [S1].
*   Hyper-parameter $\rho$: Balances generation realism vs. observation faithfulness [S1].
    *   For $t > 500$: $\rho = 0.1$ [S1].
    *   For $t < 500$: $\rho$ varies between $0.1$ and $1$ [S1].

**Algorithm:**

1.  **Initialization:**
    *   Initialize environment map $x$ using Mitsuba3 reconstruction [S1].
    *   Initialize material parameters $\mathbf{k}_{arm}$ (base color, roughness, metallic) [S1].
    *   Run a preliminary optimization using the loss:
        $$ L_{init}(\mathbf{k}_{arm}, x) = \sum_{i=1}^{m} || \hat{y}_i - R(x, \mathbf{k}_{arm}, \mathbf{c}_i)||^2 $$
        using Adam with learning rate $1 \times 10^{-2}$ for metallic, roughness, environment map, and base color [S1].
    *   **Reset:** Keep the optimized roughness and metallic texture maps. Reset base color to zero. This serves as the initialization condition for the joint optimization, which helps the material optimization converge faster [S1].

2.  **Joint Denoising and Material Optimization:**
    *   Iterate $t$ from $T$ down to $1$ (1000 steps) [S1].
    *   In each step, perform one step of DDPM posterior sampling on $x_t$ to obtain $x_{t-1}$, using the posterior score function defined in Eq. 13 of [S1]. The step size $\rho$ is selected based on $t$ [S1].
    *   Simultaneously, optimize $\mathbf{k}_{arm}$ (base color, roughness, metallic) by minimizing the denoising loss:
        $$ L_{denoise}(\mathbf{k}_{arm}, t) = \sum_{i=1}^{m} || \hat{y}_i - R(\hat{x}_t, \mathbf{k}_{arm}, \mathbf{c}_i)||^2 $$
        where $\hat{x}_t$ is the current environment map estimate at step $t$ [S1].
    *   The sources describe this as "interleaved" optimization, where denoising and material updates occur within the same diffusion step [S1].

3.  **Refinement:**
    *   After generating the clean environment map $x_0$, refine the material parameters $\mathbf{k}_{arm}$ for 200 additional iterations using the refinement loss:
        $$ L_{refine}(\mathbf{k}_{arm}) = \sum_{i=1}^{m} || \hat{y}_i - R(x_0, \mathbf{k}_{arm}, \mathbf{c}_i)||^2 $$
        [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ddpm_posterior_sampling_adaptive(input_images, camera_poses, renderer, ddpm_model, num_steps=1000, num_refine=200):
    # 1. Initialization
    # Initialize environment map x as a spherical texture via Mitsuba3 reconstruction [S1]
    x = torch.zeros_like(input_images[0])
    # Initialize material parameters k_arm as texture maps for base color, roughness, metallic [S1]
    k_arm = {'base_color': torch.zeros_like(input_images[0]), 'roughness': torch.ones_like(input_images[0]), 'metallic': torch.ones_like(input_images[0])}
    
    # Preliminary optimization to initialize roughness/metallic
    params_init = [x, k_arm['roughness'], k_arm['metallic'], k_arm['base_color']]
    lr_init = 1e-2
    # Run initialization until convergence (iteration count not specified in sources) [S1]
    for _ in range(1000): # Fixed iteration count for implementation; sources do not specify [G]
        for p in params_init: p.grad = None
        loss_init = sum(torch.sum((input_images[i] - renderer(x, k_arm, camera_poses[i]))**2) for i in range(len(input_images)))
        loss_init.backward()
        for p in params_init: p -= lr_init * p.grad
        
    # Reset base color to zero, keep optimized roughness and metallic
    k_arm['base_color'].zero_()
    
    # 2. Joint Denoising and Material Optimization
    params_joint = [x, k_arm['roughness'], k_arm['metallic'], k_arm['base_color']]
    lr_joint = 1e-2
    
    for t in range(num_steps, 0, -1):
        # Determine adaptive step size rho
        if t > 500:
            rho = 0.1
        else:
            progress = (500 - t) / 499.0
            rho = 0.1 + progress * 0.9
            
        # Perform one step of DDPM posterior sampling on x to obtain x_{t-1}
        # Uses the posterior score function from Eq. 13 [S1]
        x = ddpm_posterior_step(x, t, ddpm_model, rho)
        
        # Optimize material parameters jointly with the denoising loss
        for p in params_joint: p.grad = None
        loss_denoise = sum(torch.sum((input_images[i] - renderer(x, k_arm, camera_poses[i]))**2) for i in range(len(input_images)))
        loss_denoise.backward()
        for p in params_joint: p -= lr_joint * p.grad
        
    # 3. Refinement
    params_refine = [k_arm['roughness'], k_arm['metallic'], k_arm['base_color']]
    lr_refine = 1e-2
    for _ in range(num_refine):
        for p in params_refine: p.grad = None
        loss_refine = sum(torch.sum((input_images[i] - renderer(x, k_arm, camera_poses[i]))**2) for i in range(len(input_images)))
        loss_refine.backward()
        for p in params_refine: p -= lr_refine * p.grad
        
    return x, k_arm

def ddpm_posterior_step(x, t, ddpm_model, rho):
    # Perform one DDPM posterior sampling step using the posterior score function from Eq. 13 [S1]
    # Standard DDPM reverse step with posterior score modification [G]
    noise = torch.randn_like(x)
    x_t = x + noise * 0.1 # Simplified noise schedule; exact schedule not provided [G]
    # Compute posterior score update with adaptive rho
    # x_{t-1} = (x_t - rho * score) / sqrt(alpha_t) + sqrt(1-alpha_t) * noise
    # Note: Exact Eq. 13 formula is not provided in sources [S1]
    return x_t
```

**Edge Cases and Pitfalls:**
*   **Choice of $\rho$:** If $\rho$ is too small, sampling ignores input observations in favor of realism. If $\rho$ is too large, results are faithful to observations but have inferior realism [S1].
*   **Local Minima:** The adaptive schedule (low $\rho$ early, high $\rho$ late) prevents the material optimization from getting stuck in local minima by using the realistic prior to guide final noise reduction [S1].
*   **Initialization:** Resetting base color to zero while keeping optimized roughness/metallic is critical for faster convergence [S1].

## Operating characteristics
*   **Time Complexity:** Obtaining a single sample takes approximately 20 minutes [S1].
*   **Breakdown:** This includes 1000 iterations of interleaved denoising (290 ms per iteration) and material optimization (630 ms per iteration) [S1].
*   **Hardware:** Tested on four A100 GPUs for training the generative model; inference timing reported without specific hardware, but implied to be GPU-accelerated [S1].
*   **Strengths:** Produces realistic and seamless environment maps while fitting observations; the adaptive $\rho$ balances realism and fidelity [S1].
*   **Limitations:** Computationally expensive (20 mins per sample); requires a pre-trained DDPM model [S1].

## Background
*   **Origin:** Proposed in "Diffusion Posterior Illumination for Ambiguity-Aware Inverse Rendering" (2023) by Linjie Lyu et al. [S1].
*   **Context:** Part of a pipeline for inverse rendering that uses generative models to resolve ambiguities in material and illumination estimation [S1].
*   **Development:** Builds on Diffusion Posterior Sampling (DPS) techniques and uses a DDPM architecture from [Nichol and Dhariwal 2021] [S1].

## Sources
[S1] Diffusion Posterior Illumination for Ambiguity-Aware Inverse Rendering, https://doi.org/10.1145/3618357, fetched 2026-10-26
