# AdaNeRF

Also called: Adaptive NeRF

## Overview
AdaNeRF is a compact dual-network neural representation for real-time rendering of neural radiance fields that reduces the number of required sample points per ray by learning to predict sample importance [S1]. It consists of a sampling network and a shading network, optimized end-to-end to achieve high quality even at low sample counts [S1]. Unlike sibling methods such as [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) or [Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md) which rely on explicit spatial data structures, AdaNeRF supports variable sample counts without spatial data structures, making it the first neural representation relying on volume integration to go down to a single sample per ray [S1].

## How it works
### Inputs and Outputs
**Inputs:**
*   Ray origin $p$ and ray direction $d$.
*   Fixed, discrete sample locations along each ray (one sample per cell in the discretized space) [S1].

**Outputs:**
*   Accumulated color $\hat{C}(r)$ for the ray [S1].

### Data Structures
*   **Sampling Network ($S$):** An MLP with 8 layers and 256 units [S1].
    *   Input: Ray origin $p$ and direction $d$.
    *   Output: Vector of predicted sample densities $\delta = [\delta_1, \dots, \delta_N]$, where $N$ is the total number of fixed sample positions along the ray [S1].
*   **Shading Network ($T$):** An MLP with 8 layers and 256 units [S1].
    *   Input: Positionally encoded sample locations (subset of the fixed grid) selected by the sampling network.
    *   Output: Per-sample density $\sigma$ and color $c$ [S1].

### Numbered Steps
1.  **Sampling Network Evaluation:** Input ray origin $p$ and direction $d$ into the sampling network $S$ to obtain the vector $\delta$ [S1].
2.  **Adaptive Selection:** Determine the subset of samples to evaluate based on $\delta$ and a threshold $\tau$ (see Adaptive Sampling Logic below) [S1].
3.  **Shading Network Evaluation:** Evaluate the shading network $T$ only for the selected subset of samples to obtain density $\sigma_i$ and color $c_i$ [S1].
4.  **Ray Accumulation:** Compute the accumulated color $\hat{C}(r)$ using the modified ray marching equation that multiplies the shading network density $\sigma_i$ with the sampling network density $\delta_i$ [S1].

### Adaptive Sampling Logic
Let $N_s$ be the number of sampling network predictions $\delta_i$ exceeding the threshold $\tau$. Let $N_{max}$ be the maximum allowed samples per ray [S1].
1.  If $N_s = 0$, place one sample at the center of the segment corresponding to the largest $\delta_i$ [S1].
2.  If $N_s \le N_{max}$, place samples at the center of all segments where $\delta_i > \tau$ [S1].
3.  If $N_s > N_{max}$, place one sample at the center of the $N_{max}$ segments with the largest $\delta_i$ [S1].

### Formulas
**Modified Ray Accumulation:**
The standard ray accumulation is modified to include the sampling network's density prediction $\delta_i$ [S1]:

$$
\hat{C}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\delta_i \sigma_i t_i)) c_i
$$

where:
*   $T_i = \exp\left(-\sum_{j=1}^{i-1} \delta_j \sigma_j t_j\right)$ is the accumulated transmittance [S1].
*   $t_i$ is the distance between adjacent samples [S1].
*   $\sigma_i$ and $c_i$ are the density and color from the shading network [S1].
*   $\delta_i$ is the density from the sampling network [S1].

**Sampling Network Loss:**
The sampling network is trained with a composite loss [S1]:

$$
l_{sampling}(\delta, \sigma, c) = \lambda_0 \cdot l_{mse}(\delta, \sigma, c) + \lambda_1 \cdot l_{sparsity}(\delta, \sigma)
$$

where $\lambda_0 = 0.001$ and $\lambda_1 = 1.0$ [S1].

**Sparsity Loss:**
$$
l_{sparsity}(\delta, \sigma) = \lambda \cdot \frac{1}{N} \sum_{i=1}^{N} |\delta_i - 0| + |\sigma_i - \delta_i| + (1 - \lambda) \cdot \frac{1}{N} \sum_{i=1}^{N} |\delta_i - 1|
$$

where $\lambda = \frac{t_c - t_0}{t_d}$, with $t_0$ being the start iteration, $t_d$ the duration, and $t_c$ the current iteration [S1].

### Parameters
*   **$\tau$ (tau):** Adaptive sampling threshold. Typical range swept $[0.05, 0.40]$ [S1].
*   **$N_{max}$:** Maximum number of allowed samples per ray. Typical values: 2, 4, 8, or 16 [S1].
*   **Learning Rate:** Adam optimizer with value $5 \times 10^{-4}$ [S1].
*   **Network Architecture:** Both networks are MLPs with 8 layers and 256 units [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_adanerf(ray_origin, ray_direction, sampling_network, shading_network, 
                     fixed_sample_positions, tau, n_max):
    """
    Renders a single ray using the AdaNeRF dual-network architecture.
    
    Args:
        ray_origin: 3D vector (x, y, z)
        ray_direction: 3D vector (x, y, z)
        sampling_network: Function taking (ray_origin, ray_direction) -> list of floats (delta)
        shading_network: Function taking (sample_position) -> (density, color)
        fixed_sample_positions: List of 3D vectors representing fixed sample locations along the ray
        tau: Float, threshold for culling samples
        n_max: Int, maximum number of samples to evaluate
        
    Returns:
        accumulated_color: 3D vector (r, g, b)
    """
    
    # Step 1: Evaluate Sampling Network
    # S outputs a vector of predicted sample densities delta
    delta = sampling_network(ray_origin, ray_direction)
    n_samples = len(delta)
    
    # Step 2: Adaptive Selection
    # Identify indices where delta exceeds threshold
    selected_indices = [i for i, d in enumerate(delta) if d > tau]
    n_s = len(selected_indices)
    
    final_indices = []
    
    if n_s == 0:
        # Case 1: No predictions exceed tau. Pick the segment with largest delta.
        max_delta = -1.0
        max_idx = -1
        for i, d in enumerate(delta):
            if d > max_delta:
                max_delta = d
                max_idx = i
        final_indices = [max_idx]
        
    elif n_s <= n_max:
        # Case 2: Number of predictions <= n_max. Use all that exceed tau.
        final_indices = selected_indices
        
    else:
        # Case 3: Number of predictions > n_max. Pick top n_max.
        # Sort indices by delta value descending
        sorted_indices = sorted(selected_indices, key=lambda i: delta[i], reverse=True)
        final_indices = sorted_indices[:n_max]
        
    # Step 3: Evaluate Shading Network and Accumulate
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_transmittance = 1.0
    
    # Sort indices to maintain order for transmittance calculation
    final_indices.sort()
    
    for i, idx in enumerate(final_indices):
        # Get sample position
        pos = fixed_sample_positions[idx]
        
        # Evaluate Shading Network T
        sigma, color = shading_network(pos)
        
        # Calculate distance to next sample (or end of ray segment)
        # Note: In fixed grid, t_i is typically constant or pre-calculated.
        # Assuming t_i is the distance between adjacent fixed samples.
        # For the last sample, we might use a default step or distance to far plane.
        # Here we assume a helper function or precomputed array for t_i.
        t_i = get_distance_between_samples(idx, fixed_sample_positions)
        
        # Modified Ray Marching Step
        # T_i = exp(-sum(delta_j * sigma_j * t_j))
        # Contribution = T_i * (1 - exp(-delta_i * sigma_i * t_i)) * c_i
        
        optical_depth = delta[idx] * sigma * t_i
        transmittance_factor = 1.0 - math.exp(-optical_depth)
        
        contribution = [
            accumulated_transmittance * transmittance_factor * color[0],
            accumulated_transmittance * transmittance_factor * color[1],
            accumulated_transmittance * transmittance_factor * color[2]
        ]
        
        accumulated_color[0] += contribution[0]
        accumulated_color[1] += contribution[1]
        accumulated_color[2] += contribution[2]
        
        # Update accumulated transmittance for next sample
        accumulated_transmittance *= math.exp(-optical_depth)
        
        # Early termination if transmittance is negligible (optional optimization)
        if accumulated_transmittance < 1e-4:
            break
            
    return accumulated_color

def get_distance_between_samples(idx, fixed_sample_positions):
    """
    Helper to get distance t_i. 
    In AdaNeRF, samples are fixed in cells. t_i is the distance between adjacent samples.
    For simplicity, assuming uniform spacing or precomputed array.
    """
    if idx + 1 < len(fixed_sample_positions):
        p1 = fixed_sample_positions[idx]
        p2 = fixed_sample_positions[idx+1]
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)
    else:
        # Fallback for last sample, typically distance to far plane or same as previous
        return 1.0 # Placeholder for specific scene geometry
```

### Edge Cases and Pitfalls
*   **Network Collapse:** Without density multiplication in ray accumulation (Equation 1), the sampling network collapses to a constant output because the L1-loss alone is insufficient to stabilize it [S1].
*   **Sparsification Blending:** If sparsification blending is skipped, the sampling network is abruptly forced sparse, losing potentially important samples [S1].
*   **Preprocessing Requirements:** AdaNeRF avoids the need for preprocessing, pretraining, or special input parametrizations (like depth maps or Plücker coordinates) required by previous sampling networks [S1].

## Operating characteristics
*   **Time Complexity:** The sampling network is evaluated once per ray. The shading network is evaluated only for the selected subset of samples, reducing the number of network evaluations significantly compared to dense sampling [S1].
*   **Memory Complexity:** Uses two MLPs (8 layers, 256 units each), resulting in a compact memory footprint compared to explicit spatial data structures [S1].
*   **Performance:** On the Pavillon scene (DONeRF), $N_{max}=2$ yields 2.00 samples/ray and 28.25 PSNR. $N_{max}=4$ yields 3.99 samples/ray and 29.33 PSNR [S1]. Adaptive sampling with $\tau=0.15$ yields 11.63 samples/ray and 31.68 PSNR, compared to fixed $N=16$ yielding 16.00 samples/ray and 30.89 PSNR [S1].
*   **Hardware:** Evaluated on Nvidia RTX 3090 using a custom real-time renderer based on CUDA and TensorRT [S1].
*   **Strengths:** Real-time rendering capability, compact memory, no need for spatial data structures, no pretraining required [S1].
*   **Limitations:** Quality may degrade if sparsification is too aggressive or if the sampling network fails to predict important samples correctly [S1].

## Background
AdaNeRF was introduced by Kurz et al. in 2022 [S1]. It is part of the family of methods that reduce NeRF rendering costs by lowering the number of sample points [S3, unofficial]. It builds on the concept of dual-network architectures but distinguishes itself by using fixed sample positions and a 4-phase training scheme to incrementally introduce sparsity [S1]. It is compared against methods like TermiNeRF, AutoInt, and Light Field Networks [S1].

## Sources
[S1] AdaNeRF: Adaptive Sampling for Real-Time Rendering of Neural Radiance Fields, https://doi.org/10.1007/978-3-031-19790-1_16, fetched 2026-10-26
[S2] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S3] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
