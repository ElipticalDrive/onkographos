# Anisotropic Spatiotemporal Filtering Optimizer

Also called: Cross-bilateral filter optimizer, Cross-bilateral filter for inverse rendering, Spatiotemporal Bilateral Gradient Filtering, Spatiotemporal optimizer

## Overview
The Anisotropic Spatiotemporal Filtering Optimizer accelerates convergence in inverse rendering by enforcing piecewise smoothness on optimization parameter updates through a lightweight spatial domain cross-bilateral filter applied to gradients, in addition to Adam's temporal filtering [S1]. It generalizes Adam and Laplacian Smoothing by applying an anisotropic cross-bilateral filter to the gradient across space, in addition to temporal filtering like Adam [S1]. Unlike isotropic spatial filters (inverse Laplacian operator) which oversmooth gradients and hurt convergence at sharp regions, the cross-bilateral filter applies strong filtering in smooth regions and weak filtering around sharp features, preserving edges [S1]. Unlike Adam which only performs per-component temporal filtering and is insufficient for highly noisy gradients or highly anisotropic loss landscapes, this method adds spatial preconditioning to handle anisotropy and noise [S1].

## How it works
The method extends Adam by applying spatial filters to gradients and moments to exploit spatial coherence, performing non-diagonal preconditioning [S1]. It requires the same storage as Adam, as it directly filters gradients and moments [S1].

### Inputs and Outputs
*   **Inputs:**
    *   $\theta$: Current optimization parameters (e.g., texture, volume density, albedo, mesh vertices) [S1].
    *   $g_t$: Gradient of the loss function with respect to $\theta$ at iteration $t$ [S1].
    *   $m_{t-1}, v_{t-1}$: First and second moment estimates from the previous iteration [G].
    *   $I_{guide}$: The current recovered signal (e.g., current texture or volume estimate) used as a guide for the cross-bilateral filter [S1].
    *   $\alpha, \beta_1, \beta_2, \epsilon$: Adam hyperparameters [G].
    *   $\sigma_s, \sigma_d, w_s$: Spatial and range standard deviations and spatial weight for the cross-bilateral filter [G].
    *   $w_d$: Data term weight (must be consistent across parameters for post-filtering stability) [S1].
*   **Outputs:**
    *   $\theta_t$: Updated parameters [S1].
    *   $m_t, v_t$: Updated moment estimates [S1].

### Data Structures
The optimizer maintains the same state variables as Adam:
1.  $\theta$: The parameter tensor (shape matches the input signal) [S1].
2.  $m$: First moment estimate, same shape as $\theta$ [G].
3.  $v$: Second moment estimate, same shape as $\theta$ [G].

### Algorithm Steps
The optimizer applies up to three spatial filters: a "prefilter" on $g_t$ before the exponential moving averages, and two "postfilters" on $m_t$ and $v_t$ after the exponential moving averages [S1].

1.  **Spatial Pre-filtering (Optional):**
    Apply a cross-bilateral filter to the raw gradient $g_t$ using the current recovered signal $I_{guide}$ as a guide to preserve edges [S1]. Let the filtered gradient be $\tilde{g}_t$. For grid-based applications (images, volumes), applying only postfilters is often preferred for performance [S1].
2.  **Temporal Filtering:**
    Compute the biased first and second moment estimates using the (optionally pre-filtered) gradient [G].
    $$ m_t = \beta_1 m_{t-1} + (1 - \beta_1) \tilde{g}_t $$
    $$ v_t = \beta_2 v_{t-1} + (1 - \beta_2) \tilde{g}_t^2 $$
3.  **Spatial Post-filtering:**
    Apply the cross-bilateral filter to the moment estimates $m_t$ and $v_t$ using the current recovered signal $I_{guide}$ as a guide [S1].
    $$ \hat{m}_t = \text{CrossBilateralFilter}(m_t, I_{guide}, \sigma_s, \sigma_d, w_s) $$
    $$ \hat{v}_t = \text{CrossBilateralFilter}(v_t, I_{guide}, \sigma_s, \sigma_d, w_s) $$
4.  **Bias Correction and Parameter Update:**
    Apply bias correction and update the parameters [G].
    $$ \hat{m}_t^{corr} = \frac{\hat{m}_t}{1 - \beta_1^t} $$
    $$ \hat{v}_t^{corr} = \frac{\hat{v}_t}{1 - \beta_2^t} $$
    $$ \theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t^{corr}}{\sqrt{\hat{v}_t^{corr}} + \epsilon} $$

### Filter Implementation
The filter acts as a preconditioner via matrix-vector product $(D^{-1}K)\nabla_\theta f$, where $K$ is a symmetric positive definite affinity matrix accounting for $w_s$ and $w_d$, and $D$ is a diagonal matrix accounting for $z$ [S1]. The matrix $D^{-1}K$ is not symmetric, but all its eigenvalues are real, non-negative, and bounded by 1 [S1]. Since $K$ includes non-diagonal elements which capture correlations across the parameters, the method performs non-diagonal preconditioning [S1]. For grid-based applications (images and volumes), the Edge-avoiding À-trous filter is used to speed up computation [S1]. For meshes, Solomon et al.’s variant is used [S1]. The cross-bilateral filter computes a weighted average of neighboring values where weights depend on both spatial distance and intensity difference in the guide signal, applying strong filtering in smooth regions and weak filtering around sharp features [S1].

### Parameters
*   **Sample count:** 1 sample per pixel is used for gradient estimation in all experiments [S1].
*   **Adam Hyperparameters:** Not given in the sources.
*   **Filter Hyperparameters:** Not given in the sources.

### Edge Cases and Pitfalls
*   **Consistency of Data Term:** When using postfiltering, the same parameters $\theta$ must be used for the data term $w_d$ to ensure bounded steps; violating this significantly degrades recovery [S1].
*   **Oversmoothing:** Isotropic filters (inverse Laplacian) oversmooth gradients and hurt convergence at sharp regions [S1]. The cross-bilateral filter avoids this by being anisotropic [S1].
*   **Noise:** Adam alone is insufficient for highly noisy gradients or highly anisotropic loss landscapes [S1]. The spatial filter reduces gradient noise and improves conditioning [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def cross_bilateral_filter(input_signal, guide_signal, sigma_s, sigma_d, kernel_size=3):
    """
    Applies an edge-aware cross-bilateral filter.
    For grid-based applications, implement using the Edge-avoiding À-trous filter [Dammertz et al. 2010].
    For meshes, implement using Solomon et al. [2014]'s variant.
    This pseudocode shows a standard spatial-range weighted average for clarity.
    """
    pad = kernel_size // 2
    input_padded = np.pad(input_signal, pad, mode='reflect')
    guide_padded = np.pad(guide_signal, pad, mode='reflect')
    
    output = np.zeros_like(input_signal)
    h, w = input_signal.shape[:2]
    
    for i in range(h):
        for j in range(w):
            y_start, y_end = i, i + kernel_size
            x_start, x_end = j, j + kernel_size
            cy, cx = kernel_size // 2, kernel_size // 2
            
            center_guide = guide_padded[y_start + cy, x_start + cx]
            numerator = 0.0
            denominator = 0.0
            
            for dy in range(kernel_size):
                for dx in range(kernel_size):
                    ny, nx = y_start + dy, x_start + dx
                    dist_s = np.sqrt((dy - cy)**2 + (dx - cx)**2)
                    spatial_weight = np.exp(-(dist_s**2) / (2 * sigma_s**2))
                    neighbor_guide = guide_padded[ny, nx]
                    dist_d = np.abs(center_guide - neighbor_guide)
                    range_weight = np.exp(-(dist_d**2) / (2 * sigma_d**2))
                    weight = spatial_weight * range_weight
                    numerator += weight * input_padded[ny, nx]
                    denominator += weight
            
            output[i, j] = numerator / denominator if denominator > 0 else input_signal[i, j]
    return output

def anisotropic_spatiotemporal_optimizer_step(
    theta, g_t, m_t_prev, v_t_prev, guide_signal,
    alpha, beta1, beta2, epsilon, sigma_s, sigma_d, t, use_prefilter=True
):
    """
    One step of the Anisotropic Spatiotemporal Filtering Optimizer.
    """
    # Step 1: Spatial Pre-filtering (Optional)
    g_t_filtered = cross_bilateral_filter(g_t, guide_signal, sigma_s, sigma_d) if use_prefilter else g_t
    
    # Step 2: Temporal Filtering (Adam Update)
    m_t = beta1 * m_t_prev + (1 - beta1) * g_t_filtered
    v_t = beta2 * v_t_prev + (1 - beta2) * (g_t_filtered ** 2)
    
    # Step 3: Spatial Post-filtering
    m_t_filtered = cross_bilateral_filter(m_t, guide_signal, sigma_s, sigma_d)
    v_t_filtered = cross_bilateral_filter(v_t, guide_signal, sigma_s, sigma_d)
    
    # Step 4: Bias Correction and Parameter Update
    m_t_corr = m_t_filtered / (1 - beta1**t)
    v_t_corr = v_t_filtered / (1 - beta2**t)
    theta_new = theta - alpha * (m_t_corr / (np.sqrt(v_t_corr) + epsilon))
    
    return theta_new, m_t, v_t
```

## Subtopics

### Gradient Descent Solver
A basic optimizer without momentum or adaptive learning rates [G]. Simpler but slower convergence for complex inverse rendering tasks [G]. [Link](3280-gradient-descent-solver.md)

### BFGS Solver with Moreau Envelope
A second-order optimizer suitable for smooth, unconstrained problems [G]. More computationally expensive per iteration but may require fewer iterations [G]. [Link](3781-bfgs-solver-with-moreau-envelope.md)

### Training Protocol
The overall schedule and strategy for training, including learning rate schedules and data sampling [G]. [Link](4528-training-protocol.md)

### Inverse Rendering Optimization Setup
The general framework for setting up inverse rendering problems, including loss functions and parameterization [G]. [Link](7165-inverse-rendering-optimization-setup.md)

### Euclidean Projection for Material Constraints
A technique to enforce physical constraints on material parameters (e.g., non-negativity, energy conservation) after each update [G]. [Link](7899-euclidean-projection-for-material-constraints.md)

### Parameter and Optimizer Update
The general mechanism for updating parameters and optimizer states in differentiable rendering [G]. [Link](18359-parameter-and-optimizer-update.md)

## Operating characteristics
*   **Time Complexity:** The addition of spatial filtering increases the per-iteration cost compared to standard Adam [S1]. The complexity depends on the filter implementation [S1]. For grid-based applications, the Edge-avoiding À-trous filter is used for speed, but it is still more expensive than Adam's element-wise operations [S1]. For meshes, Solomon et al.'s variant is used [S1].
*   **Memory Complexity:** The method requires the same storage as Adam, as it directly filters gradients and moments [S1].
*   **Measured Performance:** The method significantly speeds up convergence over Adam and other prior work in a wide range of inverse rendering tasks, including texture, volume, and geometry recovery [S1]. For example, for roughness texture recovery after 100 iterations, the method has converged while others have artifacts [S1]. For volume density and albedo recovery, it can recover the rough shape and color in just 50 iterations [S1]. For mesh recovery, it recovers sharp features and thin structures faster than competing methods [S1].
*   **Scaling:** The method is effective at very low sample counts (1 sample per pixel) [S1].
*   **Strengths:**
    *   Faster convergence than Adam and isotropic filtering methods [S1].
    *   Higher quality reconstructions, especially for piecewise smooth signals [S1].
    *   Preserves sharp features and edges better than isotropic filters [S1].
    *   Handles highly noisy gradients and anisotropic loss landscapes better than Adam [S1].
    *   Performs non-diagonal preconditioning, capturing correlations across parameters [S1].
*   **Limitations:**
    *   Increased computational cost per iteration due to spatial filtering [S1].
    *   Requires careful tuning of filter parameters [G].
    *   Requires the current recovered signal as a guide, which may not be available or accurate in early iterations [G].
*   **When to Use:** Use when the target signal is piecewise smooth (e.g., textures, volumes, meshes) and convergence speed is critical. Particularly useful for low-sample-count scenarios [S1].
*   **When Not to Use:** Use standard Adam if computational resources are extremely limited and convergence speed is not a bottleneck, or if the signal is not piecewise smooth [G].

## Background
The concept of spatially filtering gradients to speed up optimization was previously applied using the inverse Laplacian operator in works by Nicolet et al. [2021], Osher et al. [2018], and Renka [2006] [S1]. The Anisotropic Spatiotemporal Filtering Optimizer generalizes these approaches by using an anisotropic cross-bilateral filter instead of an isotropic inverse Laplacian, allowing for edge preservation [S1]. The method is applied to inverse rendering tasks including texture recovery, volume density and albedo recovery, and mesh recovery [S1]. It is used in conjunction with the Adam optimizer, which is the standard gradient-based optimizer in inverse rendering [S1].

## Sources
[S1] Spatiotemporal Bilateral Gradient Filtering for Inverse Rendering, https://doi.org/10.1145/3680528.3687606, fetched 2026-10-29
