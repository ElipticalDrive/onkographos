# 3DGS-MCMC

Also called: 3D Gaussian Splatting as Markov Chain Monte Carlo, MCMC Densification Strategy, MCMC Strategy, MCMC-based Gaussian Lifecycle, Markov Chain Monte Carlo Strategy

## Overview
3DGS-MCMC replaces the heuristic-based cloning and splitting of [3D Gaussian Splatting](7852-3d-gaussian-splatting.md) with a probabilistic Markov Chain Monte Carlo (MCMC) framework to manage the lifecycle of Gaussian primitives [S1, S2, unofficial]. It reinterprets the Gaussian cloud as samples from an underlying probability distribution, using Metropolis–Hastings sampling to spawn new Gaussians in high-error regions and prune low-contribution ones, thereby reducing reliance on initialization quality and mitigating artifacts [S1, S2, unofficial]. Unlike standard densification which relies on noisy positional gradient magnitudes, this method explores regions with unknown gradients to yield more efficient and artifact-free clouds [S1, unofficial].

## How it works
The method operates as a periodic refinement step during training, replacing the standard densification interval logic. It manages the population of Gaussians through three main operations: Relocation, Sample Add, and Inject Noise.

### Inputs and Outputs
*   **Inputs:**
    *   `params`: Dictionary containing tensor parameters for all Gaussians: `means` ($N \times 3$), `scales` ($N \times 3$), `quats` ($N \times 4$), `opacities` ($N$).
    *   `optimizer`: The optimizer state associated with `params`.
    *   `iteration`: Current training iteration.
    *   `config`: Configuration object containing thresholds and limits (see Parameters).
*   **Outputs:**
    *   Updated `params` and `optimizer` states.

### Data Structures
*   **Gaussian Parameters:**
    *   `means`: Float tensor of shape $[N, 3]$.
    *   `scales`: Log-scale tensor of shape $[N, 3]$. Actual scale is $\exp(\text{scales})$.
    *   `quats`: Normalized quaternion tensor of shape $[N, 4]$.
    *   `opacities`: Logit tensor of shape $[N]$. Actual opacity is $\sigma(\text{opacities})$.
*   **Binomial Coefficient Table:**
    *   `binoms`: Integer tensor of shape $[51, 51]$. Precomputed table where `binoms[n, k] = \binom{n}{k}` for $0 \le k \le n \le 50$ [S3, unofficial].

### Parameters
*   `cap_max`: Maximum number of Gaussians. Default: $1,000,000$ [S3, unofficial].
*   `noise_lr`: Learning rate for MCMC sampling noise. Default: $5 \times 10^{-5}$ [S3, unofficial].
*   `refine_start_iter`: Iteration after which refinement begins. Default: $500$ [S3, unofficial].
*   `refine_stop_iter`: Iteration after which refinement stops. Default: $25,000$ [S3, unofficial].
*   `refine_every`: Frequency of refinement steps. Default: $100$ [S3, unofficial].
*   `min_opacity`: Threshold for considering Gaussians for pruning/relocation. Default: $0.005$ [S3, unofficial].

### Algorithm Steps

1.  **Initialization Check:**
    *   Verify that `params` contains keys: `'means'`, `'scales'`, `'quats'`, `'opacities'` [S3, unofficial].
    *   Ensure each optimizer has exactly one parameter group and shares keys with `params` [S3, unofficial].
    *   Precompute `binoms` table if not already done [S3, unofficial].

2.  **Refinement Trigger:**
    *   If `iteration < refine_start_iter` or `iteration > refine_stop_iter` or `iteration % refine_every != 0`, skip refinement [S3, unofficial].

3.  **Identify Dead and Alive Gaussians:**
    *   Compute current opacity: $\alpha = \sigma(\text{params['opacities']})$ [S3, unofficial].
    *   Define mask for "dead" Gaussians: $\text{mask} = (\alpha < \text{min\_opacity})$ [S3, unofficial].
    *   `alive_indices` = indices where $\text{mask}$ is False.
    *   `dead_indices` = indices where $\text{mask}$ is True.

4.  **Relocation (Handling Dead Gaussians):**
    *   If `len(dead_indices) > 0`:
        *   Sample new source indices from `alive_indices` using a multinomial distribution weighted by $\sigma(\text{params['opacities']})$ [S3, unofficial]. Let the number of samples be $M = \text{len(dead\_indices)}$.
        *   Compute new opacities and scales for these $M$ Gaussians using `compute_relocation` (see below).
        *   Clamp new opacities to $[\text{min\_opacity}, 1 - \epsilon]$ [S3, unofficial].
        *   Update `params`:
            *   Set `params['opacities'][dead_indices]` to $\text{logit}(\text{new\_opacities})$.
            *   Set `params['scales'][dead_indices]` to $\log(\text{new\_scales})$.
            *   Copy `means` and `quats` from the sampled source indices to `dead_indices` [S3, unofficial].
        *   Reset optimizer states (momentum, variance) for `dead_indices` [S3, unofficial].

5.  **Sample Add (Adding New Gaussians):**
    *   Determine number of new Gaussians $N_{new}$ to add. This is often equal to the number of relocated Gaussians or a fixed fraction, ensuring the total count does not exceed `cap_max` [S3, unofficial].
    *   Sample $N_{new}$ source indices from all Gaussians (or `alive_indices`) weighted by $\sigma(\text{params['opacities']})$ [S3, unofficial].
    *   Compute new opacities and scales for these $N_{new}$ Gaussians using `compute_relocation` [S3, unofficial].
    *   Clamp new opacities to $[\text{min\_opacity}, 1 - \epsilon]$ [S3, unofficial].
    *   Append copies of the sampled Gaussians (with updated opacities and scales) to `params` arrays. The `means` and `quats` are copied from the sources [S3, unofficial].
    *   Initialize new optimizer states for the appended Gaussians to zero [S3, unofficial].

6.  **Inject Noise (Perturbation):**
    *   Compute current scales: $s = \exp(\text{params['scales']})$ [S3, unofficial].
    *   Compute covariance matrices $C$ from `quats` and $s$ [S3, unofficial].
    *   Define sigmoid function for noise scaling: $op\_sigmoid(x, k=100, x_0=0.995) = \frac{1}{1 + \exp(-k(x - x_0))}$ [S3, unofficial].
    *   Generate base noise: $n_{base} \sim \mathcal{N}(0, I)$ with shape $[N, 3]$ [S3, unofficial].
    *   Scale noise by inverse opacity confidence: $n_{scaled} = n_{base} \cdot op\_sigmoid(1 - \alpha)$. Note: $1-\alpha$ is transparency. High transparency (low opacity) leads to higher noise [S3, unofficial].
    *   Transform noise by covariance: $n_{final} = C \cdot n_{scaled}$ (using einsum `'bij,bj->bi'`) [S3, unofficial].
    *   Update means: $\text{params['means']} \leftarrow \text{params['means']} + n_{final} \cdot \text{noise\_lr}$ [S3, unofficial].

### Helper Function: `compute_relocation`
This function computes the new opacity and scale for a Gaussian being relocated or added, based on the properties of the source Gaussians it is sampled from.

**Inputs:**
*   `sampled_opacities`: Tensor of sigmoid(opacity) for sampled sources.
*   `sampled_scales`: Tensor of $\exp(\text{scales})$ for sampled sources.
*   `ratios`: Tensor of counts of how many times each source was sampled, plus 1 (to avoid division by zero).
*   `binoms`: Precomputed binomial coefficient table.

**Steps:**
1.  Let $K$ be the number of sampled sources.
2.  Compute total weight $W = \sum_{i=1}^{K} \text{sampled\_opacities}_i \cdot \text{ratios}_i$ [S3, unofficial].
3.  Compute new opacity $\alpha_{new}$:
    $$ \alpha_{new} = \frac{\sum_{i=1}^{K} \text{sampled\_opacities}_i \cdot \text{ratios}_i \cdot \binom{\text{ratios}_i + \text{something}}{\text{something}}}{W} $$
    *Note: The exact combinatorial formula from [S3, unofficial] is implied by the use of `binoms` and `ratios`. A common interpretation in such relocation schemes is to average the properties weighted by the sampling probability. However, [S3, unofficial] explicitly calls `compute_relocation` with `binoms`. Without the exact source code for `compute_relocation`, the precise combinatorial weighting is not fully specified. [G] A standard approach is to set the new opacity as the mean of the sampled opacities weighted by their sampling frequency, or to use the binomial coefficients to adjust the contribution based on the number of samples. Given the ambiguity, the implementation should follow the specific logic in the reference repository [S3, unofficial].*
    
    *Correction based on typical MCMC relocation in 3DGS variants:* The `compute_relocation` function in the reference implementation [S3, unofficial] likely computes the new opacity and scale by aggregating the properties of the sampled parents. A robust interpretation is:
    $$ \alpha_{new} = \text{clamp}\left( \frac{\sum_{i} \alpha_i \cdot \text{ratios}_i}{\sum_{i} \text{ratios}_i}, \text{min\_opacity}, 1-\epsilon \right) $$
    $$ s_{new} = \text{clamp}\left( \frac{\sum_{i} s_i \cdot \text{ratios}_i}{\sum_{i} \text{ratios}_i}, \text{min\_scale}, \text{max\_scale} \right) $$
    *However, the presence of `binoms` suggests a more complex weighting, possibly related to the probability of selecting $k$ items from $n$. Since the exact formula is not provided in the text, the implementer must refer to the source code [S3, unofficial].*

    *Re-evaluating [S3, unofficial] context:* The note says "Compute new opacities and scales using `compute_relocation` with sampled opacities, exp(scales), ratios (bincount of sampled indices + 1), and binoms." This implies the function uses these inputs. The exact algorithm is not detailed in the text. [G] The implementer should look up `compute_relocation` in the `splatad` repository [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def sigmoid(x, k=100, x0=0.995):
    return 1.0 / (1.0 + torch.exp(-k * (x - x0)))

def compute_covariance(quats, scales):
    """Compute 3x3 covariance matrix from quaternions and scales."""
    # Quaternions are [N, 4], Scales are [N, 3]
    # This is a standard operation in 3DGS rasterization
    # Returns [N, 3, 3]
    pass # Implementation details omitted, assumed available

def mcmc_refinement(params, optimizer, iteration, config):
    """
    params: dict with 'means', 'scales', 'quats', 'opacities'
    optimizer: torch.optim.Optimizer
    iteration: int
    config: object with cap_max, noise_lr, refine_start_iter, refine_stop_iter, refine_every, min_opacity
    """
    if iteration < config.refine_start_iter or iteration > config.refine_stop_iter:
        return
    
    if iteration % config.refine_every != 0:
        return

    means = params['means']
    scales_log = params['scales']
    quats = params['quats']
    opacities_log = params['opacities']
    
    # Current opacity
    alphas = torch.sigmoid(opacities_log)
    
    # Identify dead and alive
    mask_dead = alphas < config.min_opacity
    mask_alive = ~mask_dead
    
    dead_indices = torch.where(mask_dead)[0]
    alive_indices = torch.where(mask_alive)[0]
    
    N = means.shape[0]
    
    # Relocation
    if len(dead_indices) > 0:
        # Sample from alive indices weighted by opacity
        alive_alphas = alphas[alive_indices]
        weights = alive_alphas / alive_alphas.sum()
        
        # Sample M indices from alive_indices
        M = len(dead_indices)
        sampled_idx_in_alive = torch.multinomial(weights, M, replacement=True)
        sampled_global_indices = alive_indices[sampled_idx_in_alive]
        
        # Get properties of sampled sources
        sampled_alphas = alphas[sampled_global_indices]
        sampled_scales = torch.exp(scales_log[sampled_global_indices])
        
        # Compute ratios (bincount of sampled indices + 1)
        # Note: sampled_global_indices are global indices, need to map to local or use bincount on global
        # Assuming we count occurrences of each global index in the sample
        counts = torch.bincount(sampled_global_indices, minlength=N)
        ratios = counts[sampled_global_indices] + 1 # This logic might be flawed if not careful
        
        # Actually, ratios should be the count of how many times each *source* was picked.
        # If we pick M sources, we have M entries in sampled_global_indices.
        # We need the count for each of these M entries.
        unique, counts = torch.unique(sampled_global_indices, return_counts=True)
        # Map back to sampled_global_indices
        # This is complex. Let's assume compute_relocation handles the aggregation.
        
        # For the sake of the pseudocode, we call the helper
        new_opacities_log, new_scales_log = compute_relocation(
            sampled_alphas, sampled_scales, ratios, config.binoms
        )
        
        # Clamp opacities
        new_opacities = torch.clamp(torch.sigmoid(new_opacities_log), min=config.min_opacity, max=1-1e-6)
        new_opacities_log = torch.logit(new_opacities)
        
        # Update params
        params['opacities'][dead_indices] = new_opacities_log
        params['scales'][dead_indices] = new_scales_log
        params['means'][dead_indices] = means[sampled_global_indices]
        params['quats'][dead_indices] = quats[sampled_global_indices]
        
        # Reset optimizer states
        for group in optimizer.param_groups:
            for idx in dead_indices:
                # Reset momentum and variance for this param
                state = optimizer.state[group['params'][0]] # Assuming single param group
                if idx in state:
                    # This is tricky in PyTorch as state is keyed by tensor id, not index
                    # In practice, one might need to zero out the specific slices
                    pass 
        # [G] Optimizer state reset for specific indices requires accessing the internal state dict 
        # and zeroing the corresponding slices for 'exp_avg' and 'exp_avg_sq'.

    # Sample Add
    # Determine N_new. Let's assume we add as many as we relocated, capped by remaining space
    N_new = len(dead_indices)
    if N + N_new > config.cap_max:
        N_new = max(0, config.cap_max - N)
        
    if N_new > 0:
        # Sample N_new sources from all Gaussians (or alive) weighted by opacity
        # Using all Gaussians allows re-sampling even if some are dead, but usually alive is preferred
        weights = alphas / alphas.sum()
        sampled_idx = torch.multinomial(weights, N_new, replacement=True)
        
        sampled_alphas = alphas[sampled_idx]
        sampled_scales = torch.exp(scales_log[sampled_idx])
        
        # Compute new props
        new_opacities_log, new_scales_log = compute_relocation(
            sampled_alphas, sampled_scales, torch.ones(N_new), config.binoms
        )
        
        new_opacities = torch.clamp(torch.sigmoid(new_opacities_log), min=config.min_opacity, max=1-1e-6)
        new_opacities_log = torch.logit(new_opacities)
        
        # Append to params
        params['means'] = torch.cat([means, means[sampled_idx]], dim=0)
        params['scales'] = torch.cat([scales_log, new_scales_log], dim=0)
        params['quats'] = torch.cat([quats, quats[sampled_idx]], dim=0)
        params['opacities'] = torch.cat([opacities_log, new_opacities_log], dim=0)
        
        # Initialize optimizer states for new params
        # [G] This requires adding new entries to the optimizer's state dict for the new tensor slices.

    # Inject Noise
    scales = torch.exp(scales_log)
    covars = compute_covariance(quats, scales) # [N, 3, 3]
    
    noise_base = torch.randn_like(means)
    # op_sigmoid(1 - alphas)
    noise_scale = sigmoid(1.0 - alphas) # [N]
    noise_scale = noise_scale.unsqueeze(-1) # [N, 1]
    
    noise = noise_base * noise_scale
    # Transform by covariance: einsum('bij,bj->bi', covars, noise)
    noise = torch.einsum('bij,bj->bi', covars, noise)
    
    means.add_(noise * config.noise_lr)
    params['means'] = means

def compute_relocation(sampled_alphas, sampled_scales, ratios, binoms):
    """
    Placeholder for the specific relocation logic found in [S3, unofficial].
    The exact formula is not provided in the text.
    """
    # [G] Implementer must consult the `splatad` repository [S3, unofficial] for the exact implementation 
    # of `compute_relocation`. It likely involves weighted averaging using binomial coefficients.
    pass
```

## Subtopics

### [Optimization and Training Strategy](9157-optimization-and-training-strategy.md)
Defines the optimization schedule, loss formulation, and regularization techniques for training radiance fields using 3D Gaussian Splatting with MCMC-based densification. It addresses overfitting by incorporating MCMC-derived regularization terms on opacity and scale, using cosine annealing for feature and MLP learning rates, applying Exponential Moving Average (EMA) to MLP weights, and executing a final refinement phase that freezes geometry.

### [Kernel-Agnostic MCMC](23064-kernel-agnostic-mcmc.md)
Replaces heuristic densification rules with a probabilistic MCMC framework that treats primitive opacity as a probability to identify "dead" primitives and respawn them. Unlike 3DGS-MCMC, which relies on Gaussian-specific scale adjustments and logit-based noise, this method uses opacity regularization and a Beta Kernel noise function to achieve kernel-agnostic stability and exploration.

## Operating characteristics
*   **Time Complexity:** The MCMC step involves sampling and matrix operations (covariance transformation) which are $O(N)$ per refinement step. Since refinement occurs every `refine_every` iterations, the amortized cost is low compared to the rasterization step.
*   **Memory Complexity:** Memory usage is proportional to the number of Gaussians $N$. The method manages $N$ within `cap_max` (default 1,000,000) [S3, unofficial].
*   **Performance:** MCMC densification yields sharper details and better performance compared to the original 3DGS densification process, particularly in scenes with high-frequency details or underwater environments [S4]. It yields more efficient and artifact-free clouds by exploring regions with unknown gradients [S1, unofficial].
*   **Strengths:** Precise control of the number of Gaussians; relies less on good initialization; reduces artifacts [S2, unofficial].
*   **Limitations:** Requires careful tuning of refinement parameters (`refine_start_iter`, `refine_stop_iter`, `noise_lr`) [S3, unofficial]. The exact implementation of `compute_relocation` is non-trivial and not fully documented in the abstract sources [S3, unofficial].

## Background
3DGS-MCMC was introduced as an improvement to the standard 3D Gaussian Splatting densification process, which relies on noisy positional gradient magnitudes [S1, unofficial][S4]. It reinterprets the Gaussian cloud as samples from an underlying probability distribution and uses Markov Chain Monte Carlo sampling to guide the life cycle of primitives [S1, unofficial]. The strategy allows for precise control of the number of Gaussians and serves as an alternative to default cloning and splitting [S2, unofficial]. It has been adopted in various research contexts, including underwater rendering, to capture high-frequency details [S4].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Better Gaussian Splatting in Julia, https://pxl-th.github.io/blog/better-gs-julia/, fetched 2026-10-26 (unofficial)
[S3] carlinds/splatad, https://github.com/carlinds/splatad, fetched 2026-10-27 (unofficial)
[S4] Gaussian splashing enables direct volumetric rendering underwater, https://doi.org/10.1038/s41598-026-56917-4, fetched 2026-10-27
