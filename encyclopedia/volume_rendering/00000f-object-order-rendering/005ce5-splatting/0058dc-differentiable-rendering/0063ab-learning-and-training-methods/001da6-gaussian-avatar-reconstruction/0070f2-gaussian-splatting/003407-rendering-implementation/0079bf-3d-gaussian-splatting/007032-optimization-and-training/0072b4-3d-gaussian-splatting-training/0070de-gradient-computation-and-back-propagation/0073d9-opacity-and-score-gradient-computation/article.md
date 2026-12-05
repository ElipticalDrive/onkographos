# Opacity and Score Gradient Computation

Also called: Score Gradient, Mask Gradient, ToF Gradient

## Overview
[G] This family defines the specific gradient computations required to backpropagate loss through the opacity parameters of differentiable volume rendering primitives, including standard RGB splatting, masked alpha-blending, and Time-of-Flight (ToF) signal accumulation. [G] It solves the problem of computing $\frac{\partial L}{\partial \alpha_k}$ efficiently in $O(N)$ time per pixel by utilizing recursive accumulators, avoiding the naive $O(N^2)$ complexity of differentiating the alpha-compositing sum directly. [G] It is distinguished from its siblings by focusing on the analytical derivation of the opacity gradient for specific signal models (RGB, Masked, ToF) and probabilistic score terms, whereas [3D Gaussian Splatting Backward Pass](18365-3d-gaussian-splatting-backward-pass.md) provides the general framework for all parameters.

## Shared principles
[G] The core mechanism relies on the differentiable alpha-compositing equation. For a pixel $\mathbf{x}$, the rendered signal $\mathbf{S}(\mathbf{x})$ (color or ToF signal) is computed as:
$$
\mathbf{S}(\mathbf{x}) = \sum_{k=1}^{N} \mathbf{s}_k \alpha_k(\mathbf{x}) T_k(\mathbf{x}) + T_{N+1}(\mathbf{x}) \mathbf{s}_{bg}
$$
where $\mathbf{s}_k$ is the signal contribution of the $k$-th Gaussian, $\alpha_k(\mathbf{x})$ is its opacity, and $T_k(\mathbf{x})$ is the transmittance up to the $k$-th Gaussian:
$$
T_k(\mathbf{x}) = \prod_{j=1}^{k-1} (1 - \alpha_j(\mathbf{x}))
$$
[G] The Gaussians are sorted by depth from closest to farthest.

The gradient of the loss $L$ with respect to the opacity $\alpha_k$ is computed via the chain rule:
$$
\frac{\partial L}{\partial \alpha_k} = \frac{\partial L}{\partial \mathbf{S}(\mathbf{x})} \frac{\partial \mathbf{S}(\mathbf{x})}{\partial \alpha_k}
$$
[G] The term $\frac{\partial \mathbf{S}(\mathbf{x})}{\partial \alpha_k}$ is computed efficiently using a backward pass that maintains a running accumulator. For standard RGB rendering, the accumulator $\text{acc}_k$ stores the weighted sum of signal contributions from deeper Gaussians [18365-3d-gaussian-splatting-backward-pass.md]:
$$
\text{acc}_k = \alpha_{k+1} \mathbf{s}_{k+1} + (1 - \alpha_{k+1}) \text{acc}_{k+1}
$$
with $\text{acc}_N = 0$. The gradient is then:
$$
\frac{\partial \mathbf{S}(\mathbf{x})}{\partial \alpha_k} = T_k (\mathbf{s}_k - \text{acc}_k)
$$
[G] This approach generalizes to other signal models by modifying the accumulator recurrence relation to match the non-linear accumulation of the specific rendering equation (e.g., squared transmittance for ToF).

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_opacity_gradients(grad_signal, alphas, signals, N):
    # Compute transmittances T_k
    T = np.zeros(N + 1)
    T[0] = 1.0
    for i in range(N):
        T[i+1] = T[i] * (1.0 - alphas[i])
    
    # Backward pass: compute accumulator and gradients
    acc = np.zeros_like(signals[0])
    grad_alphas = np.zeros(N)
    
    for k in range(N - 1, -1, -1):
        grad_alphas[k] = T[k] * np.dot(grad_signal, signals[k] - acc)
        if k > 0:
            acc = alphas[k] * signals[k] + (1.0 - alphas[k]) * acc
    return grad_alphas
```

## Subtopics

### [MaskGaussian Gradient Computation](4254-maskgaussian-gradient-computation.md)
Computes the gradient of the loss with respect to probabilistic masks $\mathcal{M}_i$ that modulate Gaussian opacity. It distinguishes itself by accounting for the gradient contribution of the mask on both the foreground Gaussian color accumulation and the background transmittance path. It is chosen when training requires explicit mask optimization to separate foreground objects from the background.

### [ToF Gradient Computation for Gaussian Splatting](9733-tof-gradient-computation-for-gaussian-splatting.md)
Computes the opacity gradient for Time-of-Flight (ToF) image formation models, specifically for phasor or quad pixel signals. It extends standard differentiable alpha-compositing to handle non-linear accumulation where the rendered signal depends on the squared transmittance of occluding Gaussians. It is chosen when optimizing 3D Gaussians against ToF sensor data.

### [Parallelization for Backpropagation](5989-parallelization-for-backpropagation.md)
Focuses on the parallel execution strategy for the backward pass across pixels and Gaussians. It is chosen when hardware utilization and memory bandwidth are the primary bottlenecks in training large-scale scenes.

### [AbsGS](6127-absgs.md)
Uses absolute gradients for specific parameters to stabilize training. It is chosen when standard gradient magnitudes lead to unstable optimization dynamics for certain geometric attributes.

### [Gradient-Weighted Feature Back-Projection](9769-gradient-weighted-feature-back-projection.md)
Back-projects gradients to update features based on their contribution to the loss. It is chosen when feature attributes (e.g., SH coefficients) require spatially varying update weights.

### [SNS Backward Pass with Intermediate Variable Q](10040-sns-backward-pass-with-intermediate-variable-q.md)
Introduces an intermediate variable $Q$ to simplify the backward pass for specific neural scene representations. It is chosen when the rendering equation involves complex intermediate states that benefit from explicit caching.

### [Specular-Aware Gradient Gating](13432-specular-aware-gradient-gating.md)
Gates gradients based on specular highlights to prevent overfitting to shiny surfaces. It is chosen when training on scenes with high dynamic range or strong specular reflections.

### [Deferred Back-propagation](13506-deferred-back-propagation.md)
Defers gradient computation to a later stage, often to optimize memory usage. It is chosen when memory bandwidth limits the throughput of the immediate backward pass.

### [Weight Freezing by Mask](15877-weight-freezing-by-mask.md)
Freezes weights for Gaussians that do not contribute significantly to the loss. It is chosen to reduce computational cost in sparse scenes or during early training stages.

### [Softmax Depth Gradient Derivation](17405-softmax-depth-gradient-derivation.md)
Derives gradients for depth values using a softmax weighting scheme. It is chosen when depth consistency is explicitly optimized alongside color.

### [3D Gaussian Splatting Backward Pass](18365-3d-gaussian-splatting-backward-pass.md)
Provides the general framework for backpropagating through 3D Gaussian parameters. It is the foundational method for all other gradient computations in this family.

### Score Term Gradient Computation
The score term gradient is used for computing the loss gradient in probabilistic rendering models [S1, unofficial]. It computes the gradient of the log probability with respect to opacity parameters [S1, unofficial]. The formula is:
$$
\frac{\partial \log p(f)}{\partial \alpha_{f'}} = \begin{cases} 1/\alpha_f, & f' = f \\ -1/(1 - \alpha_{f'}), & D_{f'} < D_f \end{cases}
$$
where $D_f$ is the depth of Gaussian $f$ [S1, unofficial]. This expression follows directly from applying the chain rule to the product expression of $p(f)$ [S1, unofficial].

## Background
[G] The standard differentiable alpha-compositing gradient was introduced in the context of differentiable rendering for neural radiance fields and splatting methods. The specific handling of ToF signals and masked alpha-blending extends these principles to non-linear signal accumulation models [9733-tof-gradient-computation-for-gaussian-splatting.md][4254-maskgaussian-gradient-computation.md]. The score term gradient derivation appears in recent work on differentiable triangle soup rendering, where probabilistic visibility is modeled [S1, unofficial].

## Sources
[S1] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30 (unofficial)
