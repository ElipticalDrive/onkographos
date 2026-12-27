# Adaptive Densification

Also called: Adaptive Density Control (ADC), Cloning and Splitting, Gaussian Cloning, Gaussian Cloning and Splitting, Splitting, and Pruning, Gradient-based Densification, Original Densification

## Overview
Adaptive Densification is a density control mechanism that dynamically adjusts the number of 3D Gaussian primitives during optimization to improve reconstruction quality [S1][S2, unofficial][S3, S5]. It addresses the fundamental limitation of gradient descent, which can only move, stretch, or fade existing Gaussians but cannot create new ones in empty regions or cleanly remove useless ones [S2, unofficial]. By periodically inspecting view-space positional gradients, the method identifies under-reconstructed regions (high gradient, small size) for cloning and over-reconstructed regions (high gradient, large size) for splitting, while pruning low-opacity primitives [S1][S2, S6, unofficial]. It sets itself apart from fixed-grid or fixed-budget methods by allowing the model capacity to grow on demand, matching the complexity of the scene [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Current Gaussian parameters (means $\mu \in \mathbb{R}^{n \times 3}$, standard deviations/scales $\sigma \in \mathbb{R}^{n \times 1}$, intensities/opacities $I \in \mathbb{R}^{n \times 1}$), accumulated positional gradients $\nabla_{\mu} \mathcal{L}$, current iteration count, and hyperparameters ($n_{max}, \tau, \theta, \text{size}$) [S5].
*   **Outputs:** Updated arrays of Gaussian parameters with modified counts [S5].

**Data Structures:**
*   $\mu \in \mathbb{R}^{n \times 3}$: Mean positions of $n$ Gaussians.
*   $\sigma \in \mathbb{R}^{n \times 1}$: Standard deviation (scale) of Gaussians.
*   $I \in \mathbb{R}^{n \times 1}$: Intensity or opacity of Gaussians.
*   $\nabla_{\mu} \mathcal{L}$: Accumulated view-space positional gradient magnitude for each Gaussian.

**Parameters:**
*   $n_{max}$: Maximum allowed number of Gaussians. Default: 500,000 [S5][S6, unofficial].
*   $\tau$: Minimum average gradient threshold for densification. Default: $2 \times 10^{-4}$ [S5][S6, unofficial].
*   $\theta$: Threshold for classifying Gaussians as small or large, defined as $0.005$ of the scene's body diagonal length. Default: $0.005 \times \text{diagonal}$ [S5].
*   $\text{size}$: Box size threshold for pruning. Default: 17 [S5].
*   $T$: Accumulated gradient threshold (alternative formulation). Default: 0.0002 [S6, unofficial].
*   Opacity prune threshold: Default: 0.005 [S6, unofficial].

**Steps:**
1.  **Iteration Loop:** Execute densification every $K=100$ iterations, starting from iteration 100 up to the maximum iteration count [S1, S5][S6, unofficial].
2.  **Gradient Averaging:** Calculate the average positional gradient for each Gaussian. In the standard formulation, this is the accumulated gradient divided by the current iteration count: $\text{avg\_grad} = \nabla_{\mu} \mathcal{L} / \text{iteration}$ [S5]. Note: Some implementations track accumulated gradients directly without division [S6, unofficial].
3.  **Cloning (Under-reconstructed):**
    *   Identify Gaussians where $\text{avg\_grad} \ge \tau$ AND $\sigma \le \theta$ [S5].
    *   Calculate available slots: $n_{avail} = n_{max} - n$ [S5].
    *   Select up to $n_{clone} = \min(n_{avail}, \text{count of candidates})$ Gaussians, prioritizing those with the highest gradients [S5].
    *   Create clones: Copy $\mu$ and $\sigma$ from the selected Gaussians. Halve the intensity: $I_{clone} = I / 2$ [S5].
    *   Detach gradients from clones (set to zero) to prevent immediate re-densification [S5].
    *   Append clones to the arrays, increasing $n$ [S5].
    *   *Alternative View:* Some descriptions state the clone is nudged along the gradient direction [S1][S2, unofficial].
4.  **Splitting (Over-reconstructed):**
    *   Identify Gaussians where $\text{avg\_grad} \ge \tau$ AND $\sigma > \theta$ [S5].
    *   Recalculate available slots: $n_{avail} = n_{max} - n$ [S5].
    *   Select up to $n_{split}$ Gaussians with highest gradients [S5].
    *   Replace each selected Gaussian with two new ones:
        *   Positions $\mu_{new}$ are sampled from the Probability Density Function (PDF) of the original Gaussian, typically $\mathcal{N}(\mu, \Sigma)$ [S5][S2, unofficial].
        *   Scale is reduced to maintain volume: $\sigma_{new} = \sigma / (\sqrt{3}/2)$ [S5].
        *   Intensity/Opacity is distributed (often halved or kept proportional) [S5][S2, unofficial].
    *   Remove the original Gaussians and append the new ones [S5].
    *   *Alternative View:* Some implementations split if the largest scale exceeds a fixed threshold (e.g., 0.01) [S6, unofficial].
5.  **Pruning:**
    *   Identify Gaussians for removal where $\text{avg\_grad} \le \tau$ OR $\sigma > 3 \times \text{size}$ [S5].
    *   Alternatively, prune Gaussians with opacity $\alpha < 0.005$ [S6, unofficial].
    *   Filter the arrays to retain only Gaussians not in the prune mask [S5].
    *   *Periodic Reset:* Periodically reset all opacities to a small value to force floating artifacts to re-earn opacity or vanish [S2, S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_densification(mu, sigma, I, grad_accum, iteration, n_max, tau, theta, size):
    """
    mu: list of [x, y, z]
    sigma: list of [scale]
    I: list of [intensity]
    grad_accum: list of floats
    iteration: current training iteration
    n_max: max number of Gaussians
    tau: gradient threshold
    theta: size threshold
    size: pruning size threshold
    """
    if iteration < 100 or iteration % 100 != 0:
        return mu, sigma, I, grad_accum

    n = len(mu)
    avg_grad = [g / iteration for g in grad_accum]

    # --- Cloning ---
    mask_clone = [i for i in range(n) if avg_grad[i] >= tau and sigma[i][0] <= theta]
    available = n_max - n
    n_clone = min(available, len(mask_clone))
    
    if n_clone > 0:
        sorted_clone_indices = sorted(mask_clone, key=lambda i: avg_grad[i], reverse=True)[:n_clone]
        mu_clone = [mu[i] for i in sorted_clone_indices]
        sigma_clone = [sigma[i] for i in sorted_clone_indices]
        I_clone = [[val[0] / 2.0] for val in [I[i] for i in sorted_clone_indices]]
        
        mu.extend(mu_clone)
        sigma.extend(sigma_clone)
        I.extend(I_clone)
        grad_accum.extend([0.0] * n_clone)
        n += n_clone

    # --- Splitting ---
    mask_split = [i for i in range(n) if avg_grad[i] >= tau and sigma[i][0] > theta]
    available = n_max - n
    n_split = min(available, len(mask_split))
    
    if n_split > 0:
        sorted_split_indices = sorted(mask_split, key=lambda i: avg_grad[i], reverse=True)[:n_split]
        mu_new = []
        sigma_new = []
        I_new = []
        
        for idx in sorted_split_indices:
            scale = sigma[idx][0]
            # [G] Sample 2 new positions from N(mu, Sigma)
            samples = sample_gaussian(mu[idx], scale, 2)
            mu_new.extend(samples)
            sigma_new.extend([[scale / (1.73205 / 2.0)] for _ in range(2)])
            I_new.extend([[I[idx][0] / 2.0] for _ in range(2)])
            
        keep_mask = [i for i in range(n) if i not in sorted_split_indices]
        mu = [mu[i] for i in keep_mask]
        sigma = [sigma[i] for i in keep_mask]
        I = [I[i] for i in keep_mask]
        grad_accum = [grad_accum[i] for i in keep_mask]
        
        mu.extend(mu_new)
        sigma.extend(sigma_new)
        I.extend(I_new)
        grad_accum.extend([0.0] * (n_split * 2))
        n += n_split

    # --- Pruning ---
    mask_prune = [i for i in range(n) if avg_grad[i] <= tau or sigma[i][0] > 3 * size]
    keep_mask = [i for i in range(n) if i not in mask_prune]
    mu = [mu[i] for i in keep_mask]
    sigma = [sigma[i] for i in keep_mask]
    I = [I[i] for i in keep_mask]
    grad_accum = [grad_accum[i] for i in keep_mask]
    
    return mu, sigma, I, grad_accum

def sample_gaussian(mean, std, count):
    """[G] Standard normal sampling scaled by std and shifted by mean."""
    import random
    return [[mean[0] + random.gauss(0, std), mean[1] + random.gauss(0, std), mean[2] + random.gauss(0, std)] for _ in range(count)]
```

## Subtopics

### Density-preserving Splitting
A variant that discards cloning operations entirely, relying only on splitting to avoid loss function perturbations caused by cloning [S7]. It modifies the splitting operation to preserve density by shifting means along the longest principal axis by $\pm \alpha \sigma$ (where $\alpha=0.3$) and adjusting sizes and opacity of the children to match the mother Gaussian's density [S7].

## Operating characteristics
*   **Time Complexity:** Densification is performed periodically (e.g., every 100 iterations), so its amortized cost is low per iteration [G]. However, array resizing and sorting ($O(N \log N)$ for gradient sorting) add overhead during densification steps [S5].
*   **Memory Complexity:** The number of Gaussians $N$ can grow up to $N_{max}$ (typically 500K–1M) [S5][S6, unofficial].
*   **Performance:** Enables high-fidelity reconstruction of complex scenes by adapting density to geometric complexity [S1][S2, unofficial]. Without splitting, backgrounds remain blurry; without cloning, thin structures are lost [S2, unofficial].
*   **Limitations:** Can lead to over-reconstruction or noise if thresholds are not tuned. Gradient collisions (cancellation of positive/negative gradients) can reduce effectiveness in some formulations [S6, unofficial].

## Background
Adaptive Densification was introduced by Kerbl et al. in the original 3D Gaussian Splatting paper (2023) [S1][S6, unofficial]. It was designed to overcome the static nature of point clouds in neural rendering, allowing the representation to grow and shrink based on optimization dynamics [S2, unofficial]. It has become the standard densification method for 3DGS, though variants like Absgrad (accumulating absolute gradients) have been proposed to mitigate gradient cancellation issues [S6, unofficial].

## Sources
[S1] A Survey on 3D Gaussian Splatting, https://doi.org/10.1145/3807511, fetched 2026-10-27
[S2] An Architectural Review of the 3D Gaussian Splatting Rendering Pipeline, https://doi.org/10.5281/zenodo.21739653, fetched 2026-10-26 (unofficial)
[S3] Open-World 3D Vision-Language Scene Representation with Gaussian Splatting and Cross-Modal Alignment, https://doi.org/10.66238/jaiec72, fetched 2026-10-26
[S4] Triangle Splatting for Real-Time Radiance Field Rendering, https://doi.org/10.1109/3DV69130.2026.00123, fetched 2026-10-27
[S5] Discretized Gaussian Representation for Tomographic Reconstruction, https://doi.org/10.1109/ICCV51701.2025.02325, fetched 2026-10-27
[S6] gsplat: An Open-Source Library for Gaussian Splatting, https://doi.org/10.48550/arXiv.2409.06765, fetched 2026-10-29 (unofficial)
[S7] BOGausS: Better Optimized Gaussian Splatting, https://doi.org/10.23919/eusipco63237.2025.11226626, fetched 2026-10-26
