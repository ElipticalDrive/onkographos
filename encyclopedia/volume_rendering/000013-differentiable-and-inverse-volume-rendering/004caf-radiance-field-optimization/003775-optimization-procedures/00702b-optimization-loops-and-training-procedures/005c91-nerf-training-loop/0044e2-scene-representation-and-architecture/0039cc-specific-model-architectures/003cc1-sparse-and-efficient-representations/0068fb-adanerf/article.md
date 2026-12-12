# AdaNeRF

Also called: Adaptive NeRF

## Overview
AdaNeRF is a compact dual-network neural representation designed for the real-time rendering of neural radiance fields by significantly reducing the number of required sample points per ray [S1]. It solves the computational bottleneck of standard NeRF rendering, where every sample point requires a full network evaluation, by introducing a lightweight **sampling network** that predicts sample importance and a **shading network** that only evaluates the most significant samples [S1]. Unlike sibling methods such as [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) or [KiloNeRF](8942-kilonerf.md) which rely on spatial data structures or caching, AdaNeRF achieves sparsity through an adaptive sampling strategy without requiring pretraining, ground truth depth, or special input parametrizations [S1].

## How it works
### Inputs and Outputs
*   **Inputs:** Ray origin $\mathbf{p}$, ray direction $\mathbf{d}$.
*   **Outputs:** Estimated accumulated color $\hat{C}(\mathbf{r})$.
*   **Fixed Samples:** The method uses $N$ fixed, discrete sample locations along each ray [S1]. In the canonical implementation, samples are placed at the center of cells when discretizing the space along the ray [S1]. For the DONeRF dataset, samples are logarithmically spaced; for LLFF, they are in normalized device coordinates [S1].

### Data Structures
The method consists of two Multi-Layer Perceptrons (MLPs), both typically configured with 8 hidden layers and 256 units per layer [S1]:
1.  **Sampling Network ($S$):**
    *   **Input:** Ray origin $\mathbf{p}$ and direction $\mathbf{d}$.
    *   **Output:** A vector $\boldsymbol{\delta} = [\delta_1, \dots, \delta_N]$ of size $N$, where $\delta_i$ represents the predicted importance/density weight for the $i$-th fixed sample location [S1].
2.  **Shading Network ($T$):**
    *   **Input:** Positional encoding of the selected sample positions $\mathbf{x}_i$ and viewing direction $\mathbf{d}$.
    *   **Output:** Per-sample density $\sigma_i$ and color $\mathbf{c}_i$ [S1].

### Training Procedure
The networks are trained end-to-end using a 4-phase scheme to ensure sparsity in the sampling network [S1].

**Phase 1: Dense Training (25k iterations) [S1]**
*   **Goal:** Establish a "teacher" for the shading network by ensuring the sampling network outputs dense predictions [S1].
*   **Loss:** L1-loss encouraging $\delta_i$ to be close to 1 [S1].
*   **Effect:** The sampling network outputs dense predictions, allowing the shading network to be evaluated densely to establish accurate initial gradients [S1].

**Phase 2: Sparsification (50k iterations) [S1]**
*   **Goal:** Incrementally introduce sparsity [S1].
*   **Loss:** A blended loss that linearly transitions from forcing $\delta_i \to 1$ to forcing $\delta_i \to 0$, combined with an L1-loss matching the shading network's density distribution [S1].
*   **Formula:**
    $$
    \mathcal{L}_{\text{sparsity}}(\boldsymbol{\delta}, \boldsymbol{\sigma}) = \lambda \frac{1}{N} \sum_{i=1}^N |\delta_i - 0| + |\sigma_i - \delta_i| + (1 - \lambda) \frac{1}{N} \sum_{i=1}^N |\delta_i - 1|
    $$
    where $\lambda = (t_c - t_0) / t_d$, with $t_0$ as start iteration, $t_d$ as duration, and $t_c$ as current iteration [S1].
*   **Pitfall:** Skipping this blending causes abrupt sparsification, leading to the loss of potentially important samples [S1].

**Phase 3: Sparse Training (225k iterations) [S1]**
*   **Goal:** Adapt the shading network to the sparsified sampling [S1].
*   **Action:** Weights of the sampling network are locked [S1].
*   **Loss:** MSE loss on accumulated RGB color. The sampling network provides the sparsity mask; the shading network learns to render correctly using only the non-culled samples [S1].

**Phase 4: Fine-tuning (300k iterations) [S1]**
*   **Goal:** Optimize for a specific target maximum sample count $N_{\max}$ (e.g., 2, 4, 8, or 16) [S1].
*   **Action:** Fine-tune the shading network. Samples with negligible contribution are removed [S1]. This phase results in separate shading networks for each $N_{\max}$, sharing the same sampling network [S1].

### Rendering Algorithm
1.  **Sample Importance Prediction:** Evaluate $S(\mathbf{p}, \mathbf{d})$ once to obtain $\boldsymbol{\delta} = [\delta_1, \dots, \delta_N]$ [S1].
2.  **Adaptive Selection:** Determine the subset of indices $I$ to evaluate using threshold $\tau$ and maximum samples $N_{\max}$ [S1]:
    *   Let $N_s$ be the count of $\delta_i > \tau$ [S1].
    *   If $N_s = 0$: Select the index $i$ with the largest $\delta_i$ (center of the segment with largest prediction) [S1].
    *   If $N_s \le N_{\max}$: Select all indices where $\delta_i > \tau$ [S1].
    *   If $N_s > N_{\max}$: Select the indices corresponding to the $N_{\max}$ largest $\delta_i$ values [S1].
3.  **Shading:** For each $i \in I$, evaluate $T(\gamma(\mathbf{x}_i), \mathbf{d})$ to get $\sigma_i$ and $\mathbf{c}_i$ [S1].
4.  **Ray Accumulation:** Compute the color using the modified integration formula [S1]:
    $$
    \hat{C}(\mathbf{r}) = \sum_{i \in I} T_i (1 - \exp(-\delta_i \sigma_i t_i)) \mathbf{c}_i
    $$
    where $T_i = \exp\left(-\sum_{j \in I, j < i} \delta_j \sigma_j t_j\right)$, $t_i$ is the distance between adjacent samples, $\sigma_i$ is the shading network density, and $\delta_i$ is the sampling network weight [S1].
    *   **Note:** The multiplication $\delta_i \sigma_i$ is critical. Without it, the sampling network collapses to a constant output because the L1-loss alone is insufficient to stabilize it [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def positional_encoding(x, num_bands=10):
    """Standard positional encoding for a coordinate vector x."""
    encoded = []
    for i in range(num_bands):
        freq = 2.0 ** i
        for coord in x:
            encoded.append(math.sin(freq * math.pi * coord))
            encoded.append(math.cos(freq * math.pi * coord))
    return encoded

def sampling_network_forward(p, d, sampling_net):
    """Evaluates the sampling network once per ray. Returns delta vector of size N."""
    # p and d are lists of 3 floats. Concatenate and pass through MLP.
    input_vec = p + d
    delta = sampling_net(input_vec)
    return delta

def shading_network_forward(x, d, shading_net):
    """Evaluates the shading network for a specific sample. Returns sigma and c."""
    encoded_x = positional_encoding(x)
    input_vec = encoded_x + d
    sigma, c = shading_net(input_vec)
    return sigma, c

def render_ray(p, d, N, N_max, tau, sampling_net, shading_net, t_i_distances):
    """Renders a single ray using AdaNeRF adaptive sampling."""
    # 1. Predict sample importance
    delta = sampling_network_forward(p, d, sampling_net)
    
    # 2. Adaptive Selection Logic
    significant_indices = [i for i, d_val in enumerate(delta) if d_val > tau]
    N_s = len(significant_indices)
    
    selected_indices = []
    
    if N_s == 0:
        max_idx = delta.index(max(delta))
        selected_indices = [max_idx]
    elif N_s <= N_max:
        selected_indices = significant_indices
    else:
        indexed_delta = [(d_val, i) for i, d_val in enumerate(delta)]
        indexed_delta.sort(key=lambda x: x[0], reverse=True)
        selected_indices = [idx for _, idx in indexed_delta[:N_max]]
        
    selected_indices.sort()
    
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_transmittance = 1.0
    
    for i in selected_indices:
        x_i = get_fixed_sample_position(p, d, i, N)
        sigma_i, c_i = shading_network_forward(x_i, d, shading_net)
        
        if i < N - 1:
            t_i = t_i_distances[i]
        else:
            t_i = t_i_distances[-1] if len(t_i_distances) > 0 else 0.0 
            
        alpha_i = 1.0 - math.exp(-delta[i] * sigma_i * t_i)
        
        accumulated_color[0] += accumulated_transmittance * alpha_i * c_i[0]
        accumulated_color[1] += accumulated_transmittance * alpha_i * c_i[1]
        accumulated_color[2] += accumulated_transmittance * alpha_i * c_i[2]
        
        accumulated_transmittance *= (1.0 - alpha_i)
        
        if accumulated_transmittance < 1e-5:
            break
            
    return accumulated_color

def train_step(p, d, gt_color, N, sampling_net, shading_net, optimizer, lambda_0, lambda_1, lambda_sparsity_weight):
    """Single training step. Framework-specific autograd is used for backward pass."""
    optimizer.zero_grad()
    
    delta = sampling_network_forward(p, d, sampling_net)
    
    # Evaluate shading network for all N samples during training to compute loss
    sigma_all = []
    c_all = []
    for i in range(N):
        x_i = get_fixed_sample_position(p, d, i, N)
        s, c = shading_network_forward(x_i, d, shading_net)
        sigma_all.append(s)
        c_all.append(c)
        
    # Modified accumulation for loss calculation (using all N samples)
    pred_color = render_ray(p, d, N, N, tau=0.0, sampling_net, shading_net, t_i_distances)
    
    loss_mse = sum((pred_color[k] - gt_color[k])**2 for k in range(3)) / 3.0
    
    # Sparsity Loss component
    term_zero = sum(abs(d_val) for d_val in delta) / N
    term_match = sum(abs(sigma_all[i] - delta[i]) for i in range(N)) / N
    term_one = sum(abs(d_val - 1.0) for d_val in delta) / N
    
    loss_sparsity = lambda_sparsity_weight * term_zero + term_match + (1 - lambda_sparsity_weight) * term_one
    
    loss_sampling = lambda_0 * loss_mse + lambda_1 * loss_sparsity
    loss_shading = loss_mse
    
    total_loss = loss_sampling + loss_shading
    
    # Framework-specific autograd step
    total_loss.backward()
    optimizer.step()
    
    return total_loss
```

### Parameters
*   **$N_{\max}$:** Maximum number of allowed samples per ray. Typical values: 2, 4, 8, 16 [S1].
*   **$\tau$ (tau):** Adaptive sampling threshold. Typical range swept: $[0.05, 0.40]$ [S1].
*   **Learning Rate:** Adam optimizer, value $5 \times 10^{-4}$ [S1].
*   **Loss Weights:** $\lambda_0 = 0.001$ (MSE weight), $\lambda_1 = 1.0$ (Sparsity weight) [S1].

### Edge Cases and Pitfalls
*   **Collapse:** Without density multiplication ($\delta_i \sigma_i$) in ray accumulation, the sampling network collapses to a constant output because the L1-loss alone is insufficient to stabilize it [S1].
*   **Sparsification Blending:** Skipping the blending in Phase 2 causes the sampling network to be abruptly forced sparse, losing potentially important samples [S1].
*   **Preprocessing:** Unlike some prior methods, AdaNeRF does not require ground truth depth, pretraining, or special input parametrizations (like Plücker coordinates) [S1].

## Operating characteristics
*   **Time Complexity:** The sampling network is evaluated once per ray ($O(1)$ network calls relative to $N$) [S1]. The shading network is evaluated only for selected samples ($N_s \le N_{\max}$) [S1]. This reduces the number of network evaluations from $N$ to $N_s$, significantly speeding up rendering [S1].
*   **Memory Complexity:** Compact dual-network architecture [S1]. Both networks are small MLPs (8 layers, 256 units), resulting in a small memory footprint compared to explicit spatial structures [S1].
*   **Performance:** On the Pavillon scene (DONeRF), $N_{\max}=2$ yields 2.00 samples/ray and 28.25 PSNR; $N_{\max}=4$ yields 3.99 samples/ray and 29.33 PSNR [S1]. Adaptive sampling with $\tau=0.15$ yields 11.63 samples/ray and 31.68 PSNR, outperforming fixed $N=16$ (16.00 samples, 30.89 PSNR) [S1].
*   **Hardware:** Evaluated on Nvidia RTX 3090 using a custom real-time renderer based on CUDA and TensorRT [S1].
*   **Strengths:** Real-time rendering capability, no need for spatial data structures, handles unbounded scenes, variable sample counts per ray [S1].
*   **Limitations:** Requires a 4-phase training scheme which can be complex to tune; quality degrades if sparsification is not handled carefully [S1].

## Background
AdaNeRF was introduced by Kurz et al. in 2022 [S1]. It addresses the limitations of previous sampling network methods which often required preprocessing, pretraining, or special input parametrizations [S1]. It is the first neural representation relying on volume integration that can go down to a single sample per ray and supports variable sample counts without spatial data structures [S1].

## Sources
[S1] AdaNeRF: Adaptive Sampling for Real-Time Rendering of Neural Radiance Fields, https://doi.org/10.1007/978-3-031-19790-1_16, fetched 2026-10-26
[S2] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S3] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
