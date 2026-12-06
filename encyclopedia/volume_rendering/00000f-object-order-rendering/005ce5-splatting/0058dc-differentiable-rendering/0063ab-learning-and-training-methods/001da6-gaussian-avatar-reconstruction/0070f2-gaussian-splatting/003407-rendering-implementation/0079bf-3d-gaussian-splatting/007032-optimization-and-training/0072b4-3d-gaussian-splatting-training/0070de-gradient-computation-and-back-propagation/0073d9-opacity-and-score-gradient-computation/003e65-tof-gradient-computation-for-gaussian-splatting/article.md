# ToF Gradient Computation for Gaussian Splatting

Also called: Opacity gradient for ToF image formation, Recursive gradient for quad pixels

## Overview
This method computes the gradient of the loss function with respect to the opacity parameters of 3D Gaussians for Time-of-Flight (ToF) image formation models, specifically for phasor or quad pixel signals [S1]. It extends the standard differentiable alpha-compositing backward pass by modifying the accumulator recurrence relation to account for the non-linear accumulation of ToF signals, where transmittance terms are squared in the accumulation logic [S1].

## How it works
The gradient computation follows the chain rule, relating the loss $L$ to the rendered ToF signal $\mathbf{q}(\mathbf{x})$ and then to the opacity $\alpha_k$ of the $k$-th Gaussian [S1]. The Gaussians are sorted by depth from closest to farthest [G].

### Inputs and Outputs
*   **Inputs**:
    *   $\frac{\partial L}{\partial \mathbf{q}(\mathbf{x})}$: The gradient of the loss with respect to the rendered ToF signal at pixel $\mathbf{x}$ [S1].
    *   $\alpha_k$: The opacity of the $k$-th Gaussian [S1].
    *   $\mathbf{q}_k$: The quad contribution (signal vector) of the $k$-th Gaussian [S1].
    *   $T_k$: The transmittance up to the $k$-th Gaussian, defined as $T_k = \prod_{j=1}^{k-1} (1 - \alpha_j)$ [S1].
    *   $N$: The total number of Gaussians contributing to the pixel [S1].
*   **Outputs**:
    *   $\frac{\partial L}{\partial \alpha_k}$: The gradient of the loss with respect to the opacity of the $k$-th Gaussian, for all $k \in \{1, \dots, N\}$ [S1].

### Data Structures
*   **Accumulator ($\text{acc}_k^q$)**: A vector or scalar value storing the weighted sum of signal contributions from deeper (farther) Gaussians [S1]. It is computed in a backward pass from $k=N-1$ down to $1$ [S1].

### Formulas and Steps
The gradient is computed in two phases: a backward pass to compute the accumulator, and a forward pass to compute the final gradients [S1].

1.  **Backward Accumulation**: Compute $\text{acc}_k^q$ for $k$ from $N-1$ down to $1$ [S1].
    $$
    \text{acc}_k^q = \alpha_{k+1} \mathbf{q}_{k+1} + (1 - \alpha_{k+1})^2 \text{acc}_{k+1}^q
    $$
    Base case:
    $$
    \text{acc}_N^q = 0
    $$
    Here, $\text{acc}_k^q$ aggregates the contributions of Gaussians $k+1$ through $N$, weighted by the squared transmittance factors from the ToF signal formation model [S1].

2.  **Gradient Computation**: For each Gaussian $k$ from $1$ to $N$, compute the gradient of the signal with respect to opacity, then scale by the loss gradient [S1].
    $$
    \frac{\partial \mathbf{q}(\mathbf{x})}{\partial \alpha_k} = T_k^2 \left( \mathbf{q}_k + 2(\alpha_k - 1)\text{acc}_k^q \right)
    $$
    $$
    \frac{\partial L}{\partial \alpha_k} = \frac{\partial L}{\partial \mathbf{q}(\mathbf{x})} \cdot \frac{\partial \mathbf{q}(\mathbf{x})}{\partial \alpha_k}
    $$
    The dot product or element-wise multiplication depends on whether $\mathbf{q}$ is a vector and the loss definition [G].

### Parameters
*   $T_k$: Transmittance, derived from previous opacities [S1].
*   $\mathbf{q}_k$: Quad contribution, implied to be the signal value associated with the Gaussian [S1].
*   $\alpha_k$: Opacity, standard range $[0, 1]$ [G].

### Edge Cases and Pitfalls
*   **Squared Terms**: Unlike standard RGB rendering where the accumulator uses linear transmittance $(1-\alpha)$, ToF quad pixel accumulation uses squared transmittance $(1-\alpha)^2$ [S1].
*   **Precision**: The squaring of transmittance terms can lead to numerical instability if transmittance is very small or if accumulated values become large [G].
*   **Signal Definition**: The formula is derived for quad pixel signals $q(x)$ [S1]. For phasor signals $p(x)$, the accumulation logic may differ slightly as per the main paper's Eq. (4), but the quad pixel case is the primary example provided [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_tof_opacity_gradients(
    loss_grad_signal,  # dL/dq(x), shape: (signal_dim,) or scalar
    alphas,           # Array of opacities alpha_k, shape: (N,)
    quad_contribs,    # Array of quad contributions q_k, shape: (N, signal_dim)
    transmittances    # Array of transmittances T_k, shape: (N,)
):
    """
    Computes dL/dalpha_k for ToF quad pixel rendering.
    """
    N = len(alphas)
    grad_alphas = [None] * N
    accs = [0.0] * N  # accs[i] stores acc_{i+1}^q in 1-based notation
    
    # Backward pass to compute accumulators
    for i in range(N - 2, -1, -1):
        alpha_next = alphas[i + 1]
        q_next = quad_contribs[i + 1]
        accs[i] = alpha_next * q_next + (1.0 - alpha_next)**2 * accs[i + 1]
        
    # Forward pass to compute gradients
    for i in range(N):
        T_i = transmittances[i]
        q_i = quad_contribs[i]
        alpha_i = alphas[i]
        acc_i = accs[i]
        
        grad_signal_alpha = T_i**2 * (q_i + 2.0 * (alpha_i - 1.0) * acc_i)
        grad_alphas[i] = loss_grad_signal * grad_signal_alpha
        
    return grad_alphas
```

## Subtopics

### MaskGaussian Gradient Computation
Computes gradients for mask-based rendering, focusing on binary or soft mask signals rather than continuous ToF signals [G]. Choose when rendering segmentation masks or alpha masks [G]. [MaskGaussian Gradient Computation](4254-maskgaussian-gradient-computation.md)

## Operating characteristics
*   **Time Complexity**: $O(N)$ per pixel, where $N$ is the number of Gaussians [G].
*   **Memory Complexity**: $O(N)$ per pixel to store the accumulator values [G].
*   **Measured Performance**: Not given in the sources.
*   **Strengths**: Enables end-to-end training of 3D Gaussians for ToF data, allowing for depth and reflectance reconstruction [S1].
*   **Limitations**: More complex than standard RGB gradient computation due to squared transmittance terms [S1].
*   **When to use**: When training 3D Gaussian Splatting models on Time-of-Flight data (phasor or quad pixel signals) [S1].
*   **When not to use**: For standard RGB rendering, use the standard 3DGS gradient computation [G].

## Background
This method is described in the paper "Time of the Flight of the Gaussians: Optimizing Depth Indirectly in Dynamic Radiance Fields" [S1]. It extends the original 3D Gaussian Splatting differentiable rendering framework to handle ToF image formation models [S1]. The key insight is that the accumulation of ToF signals involves squared transmittance terms, requiring a modified recursive accumulator for gradient computation [S1].

## Sources
[S1] Time of the Flight of the Gaussians: Optimizing Depth Indirectly in Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52734.2025.01958, fetched 2026-10-26
