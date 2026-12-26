# 3DGS-MCMC

Also called: 3D Gaussian Splatting as Markov Chain Monte Carlo, MCMC Densification Strategy, MCMC Strategy, MCMC-based Gaussian Lifecycle, Markov Chain Monte Carlo Strategy

## Overview
3DGS-MCMC replaces the heuristic-based densification of standard 3D Gaussian Splatting with a probabilistic Markov Chain Monte Carlo (MCMC) framework [S1, unofficial][S4]. It treats the Gaussian cloud as samples from an underlying probability distribution, using Metropolis–Hastings sampling to guide the spawning and pruning of primitives [S1, unofficial]. This approach allows for precise control over the number of Gaussians, reduces reliance on high-quality initialization, and yields more efficient, artifact-free reconstructions by exploring regions with unknown gradients [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Current Gaussian parameters (means $\boldsymbol{\mu}$, scales $\mathbf{s}$, quaternions $\mathbf{q}$, opacities $\alpha$), optimizer states, rendering error $\mathcal{L}$, and hyperparameters (`cap_max`, `min_opacity`, `noise_lr`, `refine_start_iter`, `refine_stop_iter`, `refine_every`) [S3, unofficial].
*   **Outputs:** Updated Gaussian parameters and optimizer states after densification/refinement steps [S3, unofficial].

**Data Structures:**
*   `binoms`: A 51x51 integer table storing binomial coefficients $\binom{n}{k}$ for $n \in [0, 50], k \in [0, n]$ [S3, unofficial].
*   `params`: Dictionary containing tensors for `means` [N, 3], `scales` [N, 3], `quats` [N, 4], and `opacities` [N] (stored as logits) [S3, unofficial].
*   `optimizers`: Optimizer state dictionaries for each parameter group [S3, unofficial].

**Parameters:**
*   `cap_max`: Maximum number of Gaussians allowed. Default: 1,000,000 [S3, unofficial].
*   `min_opacity`: Threshold below which Gaussians are considered for pruning or relocation. Default: 0.005 [S3, unofficial].
*   `noise_lr`: MCMC sampling noise learning rate. Default: 5e-5 [S3, unofficial].
*   `refine_start_iter`: Iteration number after which Gaussian refinement begins. Default: 500 [S3, unofficial].
*   `refine_stop_iter`: Iteration number after which Gaussian refinement stops. Default: 25,000 [S3, unofficial].
*   `refine_every`: Frequency of refinement steps in iterations. Default: 100 [S3, unofficial].

**Algorithm Steps:**
The strategy executes periodically every `refine_every` iterations, provided the current iteration is within `[refine_start_iter, refine_stop_iter]` [S3, unofficial].

1.  **Initialization:** Compute `binoms` table [S3, unofficial]. Ensure sanity checks pass: parameters and optimizers share keys, each optimizer has one param_group, and params contain `means`, `scales`, `quats`, `opacities` [S3, unofficial].
2.  **Identify Dead/Alive Gaussians:** Compute current opacity $\alpha = \sigma(\text{params['opacities']})$ [S3, unofficial]. Define mask: `mask = $\alpha < \text{min\_opacity}$` [S3, unofficial]. `dead_indices` are indices where `mask` is True, and `alive_indices` are where `mask` is False [S3, unofficial].
3.  **Relocation (Metropolis–Hastings Step):** Sample `n_sample` source indices from `alive_indices` using a multinomial distribution weighted by $\sigma(\text{params['opacities']})$ [S3, unofficial]. Compute ratios: $r_i = \text{bincount}(\text{sampled\_indices}) + 1$ [S3, unofficial]. Compute new opacities and scales using `compute_relocation(sampled_opacities, \exp(\text{scales}), \text{ratios}, \text{binoms})` [S3, unofficial]. Clamp new opacities to $[\text{min\_opacity}, 1-\epsilon]$ [S3, unofficial]. Update parameters: set `params['opacities'][sampled_indices]` to $\text{logit}(\text{new\_opacities})$ and `params['scales'][sampled_indices]` to $\log(\text{new\_scales})$ [S3, unofficial]. Copy these updated values to `dead_indices` [S3, unofficial]. Reset optimizer states at `sampled_indices` and `dead_indices` to zero [S3, unofficial].
4.  **Sample Add (Spawn):** If `len(dead_indices) > 0` or to maintain population, sample `n_new` Gaussians from the existing population weighted by $\sigma(\text{params['opacities']})$ [S3, unofficial]. Compute new opacities and scales using `compute_relocation` [S3, unofficial]. Clamp new opacities to $[\text{min\_opacity}, 1-\epsilon]$ [S3, unofficial]. Append copies of the sampled Gaussians (with updated opacities, scales, means, and quats) to the parameter arrays [S3, unofficial]. Initialize new optimizer states to zero [S3, unofficial].
5.  **Inject Noise (Perturbation):** Compute scales $\mathbf{s} = \exp(\text{params['scales']})$ [S3, unofficial]. Compute covariance matrices $\mathbf{C}$ from `quats` and `scales` [S3, unofficial]. Define sigmoid function $\sigma_{\text{noise}}(x) = \frac{1}{1 + \exp(-k(x - x_0))}$ with $k=100, x_0=0.995$ [S3, unofficial]. Generate noise $\mathbf{n} = \mathcal{N}(0, 1) \cdot \sigma_{\text{noise}}(1 - \alpha) \cdot \text{noise\_lr}$ [S3, unofficial]. Transform noise $\mathbf{n}' = \mathbf{C} \mathbf{n}$ [S3, unofficial]. Update means: $\text{params['means']} \leftarrow \text{params['means']} + \mathbf{n}'$ [S3, unofficial].

**Formula for Spawn Probability:**
The theoretical basis for spawning a new Gaussian at $\boldsymbol{\mu}_{\text{new}}$ is given by the Metropolis–Hastings acceptance probability [S1, unofficial]:

$$
\alpha_{\text{spawn}} = \min \left( 1, \frac{\mathcal{L}(\boldsymbol{\mu}_{\text{new}})}{\mathcal{L}(\boldsymbol{\mu}_{\text{old}})} \cdot \frac{q(\boldsymbol{\mu}_{\text{old}}|\boldsymbol{\mu}_{\text{new}})}{q(\boldsymbol{\mu}_{\text{new}}|\boldsymbol{\mu}_{\text{old}})} \right)
$$

where $\mathcal{L}$ is the rendering error and $q$ is the proposal distribution [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def mcmc_densification_step(params, optimizers, iteration, hyperparams):
    """
    params: dict with 'means', 'scales', 'quats', 'opacities' (logits)
    optimizers: dict of optimizer states
    iteration: current training iteration
    hyperparams: dict with cap_max, min_opacity, noise_lr, refine_start_iter, refine_stop_iter, refine_every
    """
    if iteration < hyperparams['refine_start_iter'] or iteration > hyperparams['refine_stop_iter']:
        return
    if iteration % hyperparams['refine_every'] != 0:
        return

    # 1. Initialization
    if not hasattr(mcmc_densification_step, 'binoms'):
        mcmc_densification_step.binoms = torch.zeros(51, 51, dtype=torch.int)
        for n in range(51):
            for k in range(n + 1):
                mcmc_densification_step.binoms[n, k] = math.comb(n, k)
    binoms = mcmc_densification_step.binoms

    assert set(params.keys()) == {'means', 'scales', 'quats', 'opacities'}
    
    # 2. Identify Dead/Alive
    opacities = torch.sigmoid(params['opacities'])
    mask = opacities < hyperparams['min_opacity']
    dead_indices = torch.where(mask)[0]
    alive_indices = torch.where(~mask)[0]
    
    if len(alive_indices) == 0:
        return

    # 3. Relocation
    weights = opacities[alive_indices]
    weights = weights / weights.sum()
    n_sample = len(dead_indices)
    
    if n_sample > 0:
        sampled_local_indices = torch.multinomial(weights, n_sample, replacement=True)
        sampled_indices = alive_indices[sampled_local_indices]
        
        counts = torch.bincount(sampled_local_indices, minlength=len(alive_indices)) + 1
        ratios = counts[sampled_local_indices].float()
        
        sampled_opacities = opacities[sampled_indices]
        sampled_scales = torch.exp(params['scales'][sampled_indices])
        
        # Note: The exact formula for compute_relocation is not provided in the sources.
        new_opacities, new_scales = compute_relocation(sampled_opacities, sampled_scales, ratios, binoms)
        
        eps = 1e-7
        new_opacities = torch.clamp(new_opacities, min=hyperparams['min_opacity'], max=1-eps)
        
        params['opacities'][sampled_indices] = torch.logit(new_opacities)
        params['scales'][sampled_indices] = torch.log(new_scales)
        
        if len(dead_indices) > 0:
            params['opacities'][dead_indices] = params['opacities'][sampled_indices[:len(dead_indices)]]
            params['scales'][dead_indices] = params['scales'][sampled_indices[:len(dead_indices)]]
            
            for key in ['means', 'scales', 'quats', 'opacities']:
                if key in optimizers:
                    state = optimizers[key]
                    if 'exp_avg' in state:
                        state['exp_avg'][dead_indices] = 0.0
                    if 'exp_avg_sq' in state:
                        state['exp_avg_sq'][dead_indices] = 0.0

    # 4. Sample Add
    n_add = len(dead_indices)
    if n_add > 0:
        weights = opacities[alive_indices]
        weights = weights / weights.sum()
        add_local_indices = torch.multinomial(weights, n_add, replacement=True)
        add_indices = alive_indices[add_local_indices]
        
        add_opacities = opacities[add_indices]
        add_scales = torch.exp(params['scales'][add_indices])
        
        ratios_add = torch.ones(n_add)
        # Note: The exact formula for compute_relocation is not provided in the sources.
        new_add_opacities, new_add_scales = compute_relocation(add_opacities, add_scales, ratios_add, binoms)
        
        new_add_opacities = torch.clamp(new_add_opacities, min=hyperparams['min_opacity'], max=1-eps)
        
        new_means = params['means'][add_indices]
        new_quats = params['quats'][add_indices]
        
        params['means'] = torch.cat([params['means'], new_means], dim=0)
        params['scales'] = torch.cat([params['scales'], torch.log(new_add_scales)], dim=0)
        params['quats'] = torch.cat([params['quats'], new_quats], dim=0)
        params['opacities'] = torch.cat([params['opacities'], torch.logit(new_add_opacities)], dim=0)
        
        for key in ['means', 'scales', 'quats', 'opacities']:
            if key in optimizers:
                state = optimizers[key]
                if 'exp_avg' in state:
                    state['exp_avg'] = torch.cat([state['exp_avg'], torch.zeros(n_add, *state['exp_avg'].shape[1:], device=state['exp_avg'].device)], dim=0)
                if 'exp_avg_sq' in state:
                    state['exp_avg_sq'] = torch.cat([state['exp_avg_sq'], torch.zeros(n_add, *state['exp_avg_sq'].shape[1:], device=state['exp_avg_sq'].device)], dim=0)

    # 5. Inject Noise
    scales = torch.exp(params['scales'])
    covars = compute_covariance(params['quats'], scales)
    
    k = 100.0
    x0 = 0.995
    op_sigmoid = lambda x: 1.0 / (1.0 + torch.exp(-k * (x - x0)))
    noise_scale = op_sigmoid(1.0 - opacities).unsqueeze(-1)
    
    noise = torch.randn_like(params['means']) * noise_scale * hyperparams['noise_lr']
    noise = torch.einsum('bij,bj->bi', covars, noise)
    params['means'].add_(noise)

def compute_covariance(quats, scales):
    # Standard 3DGS covariance computation from quaternions and scales [G]
    qw, qx, qy, qz = quats.unbind(-1)
    inv_norm = 1.0 / torch.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
    qw, qx, qy, qz = qw*inv_norm, qx*inv_norm, qy*inv_norm, qz*inv_norm
    x2, y2, z2 = qx*qx, qy*qy, qz*qz
    xy, xz, yz = qx*qy, qx*qz, qy*qz
    wx, wy, wz = qw*qx, qw*qy, qw*qz
    
    R = torch.stack([
        1 - 2*(y2+z2), 2*(xy-wz), 2*(xz+wy),
        2*(xy+wz), 1 - 2*(x2+z2), 2*(yz-wx),
        2*(xz-wy), 2*(yz+wx), 1 - 2*(x2+y2)
    ], dim=-1).view(-1, 3, 3)
    
    S = torch.diag_embed(scales)
    C = R @ S @ S.transpose(-2, -1) @ R.transpose(-2, -1)
    return C

def compute_relocation(opacities, scales, ratios, binoms):
    # Note: The exact formula for compute_relocation is not provided in the sources.
    # Returns inputs as a safe fallback for implementation.
    return opacities, scales
```

## Subtopics

### [Optimization and Training Strategy](9157-optimization-and-training-strategy.md)
Defines the optimization schedule, loss formulation, and regularization techniques for training radiance fields using 3D Gaussian Splatting with MCMC-based densification. It addresses overfitting by incorporating MCMC-derived regularization terms on opacity and scale, using cosine annealing for feature/MLP learning rates, applying EMA to MLP weights, and executing a final refinement phase that freezes geometry.

### [Kernel-Agnostic MCMC](23064-kernel-agnostic-mcmc.md)
Replaces heuristic densification with a probabilistic MCMC framework that treats primitive opacity as a probability to identify "dead" primitives and respawn them. Unlike 3DGS-MCMC, which relies on Gaussian-specific scale adjustments and logit-based noise, this method uses opacity regularization and a Beta Kernel noise function to achieve kernel-agnostic stability.

## Operating characteristics
*   **Time Complexity:** Densification steps are executed periodically (e.g., every 100 iterations) [S3, unofficial], reducing overhead compared to per-step heuristics. The cost involves sampling, tensor operations, and covariance computation.
*   **Memory Complexity:** Controlled by `cap_max` (default 1,000,000) [S3, unofficial]. The strategy maintains a precise count of Gaussians, potentially reducing memory usage compared to uncontrolled splitting [S2, unofficial].
*   **Performance:** Yields sharper details and better performance than original 3DGS densification, particularly in scenes with high-frequency details (e.g., underwater scenes) [S4]. It produces more efficient and artifact-free clouds [S1, unofficial].
*   **Strengths:** Precise control over Gaussian count, less reliance on good initialization, better exploration of unknown gradient regions [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires implementation of `compute_relocation` and covariance-based noise injection, which may be more complex than simple gradient thresholding [S3, unofficial].

## Background
3DGS-MCMC was introduced as an improvement to the standard 3D Gaussian Splatting densification process, which relies on noisy positional gradient magnitudes [S1, unofficial][S4]. It reinterprets the Gaussian cloud as samples from an underlying probability distribution and uses Markov Chain Monte Carlo sampling to guide the life cycle of primitives [S1, unofficial]. The method was adopted in various research contexts, including underwater rendering, to capture high-frequency details [S4].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Better Gaussian Splatting in Julia, https://pxl-th.github.io/blog/better-gs-julia/, fetched 2026-10-26 (unofficial)
[S3] carlinds/splatad, https://github.com/carlinds/splatad, fetched 2026-10-27 (unofficial)
[S4] Gaussian splashing enables direct volumetric rendering underwater, https://doi.org/10.1038/s41598-026-56917-4, fetched 2026-10-27
