# AdaNeRF

Also called: Adaptive NeRF

## Overview
AdaNeRF is a compact dual-network neural representation for the real-time rendering of neural radiance fields, designed to significantly reduce the number of required sample points per ray [S1]. It employs a sampling network to predict sample importance and a shading network to evaluate only the most significant samples, enabling end-to-end training without preprocessing or pretraining [S1]. Unlike sibling methods that rely on spatial data structures or integral networks, AdaNeRF uses fixed sample locations and a 4-phase training scheme to incrementally introduce sparsity, achieving high quality at very low sample counts (as few as 2 per ray) [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{p}$ and ray direction $\mathbf{d}$ [S1].
*   **Output:** Accumulated color $\hat{C}(\mathbf{r})$ for the ray [S1].

**Data Structures:**
The method uses two Multi-Layer Perceptrons (MLPs), both consisting of 8 layers with 256 units [S1]:
1.  **Sampling Network ($S$):** Takes $(\mathbf{p}, \mathbf{d})$ as input [S1]. Outputs a vector $\boldsymbol{\delta} = [\delta_1, \dots, \delta_N]$ of size $N$, where $N$ is the total number of fixed sample positions along the ray [S1]. Each $\delta_i$ represents the predicted importance/density weight for the $i$-th sample location [S1].
2.  **Shading Network ($T$):** Takes the positionally encoded coordinates of the selected samples as input [S1]. Outputs density $\sigma_i$ and color $\mathbf{c}_i$ for each selected sample [S1].

**Fixed Sample Positions:**
Samples are placed at fixed, discrete locations along each ray [S1]. In the implementation, exactly one sample is placed in the center of each cell when discretizing the space along the ray [S1].

**Algorithm Steps:**

1.  **Sampling Network Evaluation:**
    Evaluate $S(\mathbf{p}, \mathbf{d})$ once per ray to obtain the importance vector $\boldsymbol{\delta} \in \mathbb{R}^N$ [S1].

2.  **Adaptive Sampling (Culling):**
    Determine the subset of indices $I_{active}$ to evaluate the shading network based on a threshold $\tau$ and a maximum sample count $N_{max}$ [S1]:
    *   Count $N_s$, the number of $\delta_i$ such that $\delta_i > \tau$ [S1].
    *   If $N_s = 0$: Select the index $i$ corresponding to $\max_i \delta_i$. $I_{active} = \{i\}$ [S1].
    *   If $N_s \le N_{max}$: Select all indices where $\delta_i > \tau$. $I_{active} = \{i \mid \delta_i > \tau\}$ [S1].
    *   If $N_s > N_{max}$: Select the indices of the $N_{max}$ largest $\delta_i$ values. $I_{active} = \text{argsort}(\boldsymbol{\delta})[:N_{max}]$ [S1].

3.  **Shading Network Evaluation:**
    Evaluate $T$ only for the subset of samples selected by the adaptive sampling logic to obtain density $\sigma_i$ and color $\mathbf{c}_i$ [S1].

4.  **Ray Accumulation:**
    Compute the accumulated color $\hat{C}(\mathbf{r})$ using the modified volume integration formula [S1]:
    $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\delta_i \sigma_i t_i)) \mathbf{c}_i $$
    where:
    *   $T_i = \exp\left(-\sum_{j=1}^{i-1} \delta_j \sigma_j t_j\right)$ is the accumulated transmittance up to sample $i$ [S1].
    *   $t_i$ is the distance between adjacent sample locations $i-1$ and $i$ [S1].
    *   $\sigma_i$ and $\mathbf{c}_i$ are zero if $i \notin I_{active}$ (or effectively not evaluated) [S1].
    *   $\delta_i$ is the sampling network output for all $i=1 \dots N$ [S1].

**Training Procedure:**
The networks are trained end-to-end using a 4-phase scheme [S1]:

*   **Phase 1: Dense Training (25k iterations):**
    *   Goal: Establish a teacher for the shading network [S1].
    *   Loss: $L_1$-loss on $\boldsymbol{\delta}$ towards 1 [S1].
    *   Effect: Encourages $\delta_i \approx 1$ for all $i$, so the shading network sees the full scene density [S1].

*   **Phase 2: Sparsification (50k iterations):**
    *   Goal: Introduce sparsity gradually [S1].
    *   Loss: Blended loss [S1].
    $$ L_{sampling} = \lambda_0 L_{MSE}(\boldsymbol{\delta}, \sigma, \mathbf{c}) + \lambda_1 L_{sparsity}(\boldsymbol{\delta}, \sigma) $$
    where $\lambda_0 = 0.001$ and $\lambda_1 = 1.0$ [S1].
    $$ L_{sparsity} = \lambda \frac{1}{N} \sum_{i=1}^{N} |\delta_i - 0| + |\sigma_i - \delta_i| + (1 - \lambda) \frac{1}{N} \sum_{i=1}^{N} |\delta_i - 1| $$
    *   $\lambda = (t_c - t_0) / t_d$ linearly increases from 0 to 1 over the phase duration [S1].
    *   The term $|\sigma_i - \delta_i|$ matches the sampling network's output to the shading network's density, acting as a student-teacher regularization [S1].

*   **Phase 3: Sparse Training (225k iterations):**
    *   Goal: Adapt the shading network to the sparsified sampling [S1].
    *   Action: Lock sampling network weights [S1].
    *   Loss: MSE loss on accumulated RGB color $\hat{C}(\mathbf{r})$ against ground truth [S1].

*   **Phase 4: Fine-tuning (300k iterations):**
    *   Goal: Optimize for a specific target $N_{max}$ (e.g., 2, 4, 8, 16) [S1].
    *   Action: Fine-tune shading network only [S1].
    *   Effect: Removes samples with negligible contribution for the specific $N_{max}$ constraint [S1]. Separate shading networks are trained for each target $N_{max}$, sharing the same sampling network [S1].

**Pseudocode:**

```python
import math

def render_ray(ray_origin, ray_direction, fixed_sample_positions, segment_distances, tau, N_max, sampling_network, shading_network):
    """
    ray_origin: (3,) array
    ray_direction: (3,) array
    fixed_sample_positions: list of N (3,) arrays
    segment_distances: list of N floats (distance from sample i to i+1)
    tau: float, threshold
    N_max: int, max samples
    sampling_network: callable(ray_origin, ray_direction) -> list of N floats (deltas)
    shading_network: callable(position, ray_direction) -> (float sigma, (3,) color)
    """
    N = len(fixed_sample_positions)
    deltas = sampling_network(ray_origin, ray_direction)

    # Adaptive sampling logic
    active_indices = []
    N_s = sum(1 for d in deltas if d > tau)

    if N_s == 0:
        max_idx = max(range(N), key=lambda i: deltas[i])
        active_indices = [max_idx]
    elif N_s <= N_max:
        active_indices = [i for i in range(N) if deltas[i] > tau]
    else:
        sorted_indices = sorted(range(N), key=lambda i: deltas[i], reverse=True)
        active_indices = sorted_indices[:N_max]

    # Initialize full density and color arrays
    sigmas = [0.0] * N
    colors = [[0.0, 0.0, 0.0] for _ in range(N)]

    # Evaluate shading network only for active samples
    for i in active_indices:
        sigma, color = shading_network(fixed_sample_positions[i], ray_direction)
        sigmas[i] = sigma
        colors[i] = color

    # Ray accumulation
    accumulated_color = [0.0, 0.0, 0.0]
    transmittance = 1.0
    for i in range(N):
        delta = deltas[i]
        sigma = sigmas[i]
        color = colors[i]
        t_i = segment_distances[i] if i < len(segment_distances) else 0.0

        alpha = 1.0 - math.exp(-delta * sigma * t_i)
        accumulated_color[0] += transmittance * alpha * color[0]
        accumulated_color[1] += transmittance * alpha * color[1]
        accumulated_color[2] += transmittance * alpha * color[2]
        transmittance *= math.exp(-delta * sigma * t_i)

    return accumulated_color
```

**Parameters:**
*   $N_{max}$: Maximum number of allowed samples per ray. Typical values: 2, 4, 8, 16 [S1].
*   $\tau$ (tau): Adaptive sampling threshold. Typical range swept [0.05, 0.40] [S1].
*   Learning Rate: Adam optimizer, value $5 \times 10^{-4}$ [S1].
*   Network Architecture: 8 layers, 256 units per layer for both networks [S1].
*   Training Iterations: 25k (Dense), 50k (Sparsification), 225k (Sparse), 300k (Fine-tuning) [S1].

**Edge Cases and Pitfalls:**
*   **Collapse:** Without density multiplication in ray accumulation, the sampling network collapses to a constant output because the $L_1$-loss alone is insufficient to stabilize it [S1].
*   **Abrupt Sparsification:** Skipping the sparsification blending phase forces the sampling network to be sparse abruptly, causing it to lose potentially important samples [S1].
*   **No Preprocessing:** Unlike previous methods, AdaNeRF does not require ground truth depth, Plücker coordinates, or pretraining [S1].

## Operating characteristics
*   **Time Complexity:** The sampling network is evaluated once per ray [S1]. The shading network is evaluated only for $N_{active} \le N_{max}$ samples [S1]. This reduces the number of expensive shading network evaluations significantly compared to dense sampling [S1].
*   **Memory Complexity:** Uses two small MLPs (8x256) [S1]. No large spatial data structures (like voxels or hash grids) are required, making it compact [S1].
*   **Performance:** On the Pavillon scene (DONeRF), $N_{max}=2$ yields 2.00 samples/ray and 28.25 PSNR; $N_{max}=4$ yields 3.99 samples/ray and 29.33 PSNR [S1]. Adaptive sampling with $\tau=0.15$ yields 11.63 samples/ray and 31.68 PSNR, outperforming fixed $N=16$ (16.00 samples, 30.89 PSNR) [S1].
*   **Hardware:** Implemented using CUDA and TensorRT for real-time rendering [S1]. Evaluated on Nvidia RTX 3090 [S1].
*   **Strengths:** Real-time rendering capability, compact memory footprint, no need for spatial data structures, handles unbounded scenes, variable sample counts per ray [S1].
*   **Limitations:** Requires a 4-phase training scheme which can be complex to configure [S1]. Quality degrades if sparsification is not handled correctly [S1].

## Background
AdaNeRF was introduced by Kurz et al. in 2022 [S1]. It addresses the limitations of previous real-time neural rendering methods that either required large memory (sparse grids/trees) or restricted training data [S1]. It is the first neural representation relying on volume integration that can go down to a single sample per ray and supports variable sample counts without spatial data structures [S1]. It improves upon methods like TermiNeRF (which requires pretraining) and AutoInt (which has complex training) by using fixed sample locations and a simpler, end-to-end training scheme [S1].

## Sources
[S1] AdaNeRF: Adaptive Sampling for Real-Time Rendering of Neural Radiance Fields, https://doi.org/10.1007/978-3-031-19790-1_16, fetched 2026-10-26
[S2] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S3] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
