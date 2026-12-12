# MaskGaussian Gradient Computation

Also called: Gradient of Masks, Mask Gradient Backpropagation

## Overview
MaskGaussian Gradient Computation computes the gradient of the loss $\mathcal{L}$ with respect to the probabilistic mask $\mathcal{M}_i$ for each Gaussian $i$ during 3D Gaussian Splatting training [S1]. It solves the problem of backpropagating through the alpha-compositing equation when opacity is modulated by a learnable mask parameter, enabling adaptive Gaussian pruning [S1]. It differs from standard opacity gradient computation [Opacity and Score Gradient Computation](22870-opacity-and-score-gradient-computation.md) by treating $\mathcal{M}_i$ as an independent differentiable parameter that scales effective opacity $\alpha_i$, and by explicitly accounting for the gradient flow through the background contribution, which depends on the product of all $(1 - \alpha_j \mathcal{M}_j)$ terms [S1].

## How it works
The method computes gradients by splitting the rendered pixel color $\mathbf{c}(\mathbf{x})$ into a foreground component $\mathbf{c}_g(\mathbf{x})$ contributed by the Gaussians and a background component $\mathbf{c}_b(\mathbf{x})$ contributed by the final transmittance [S1].

### Inputs and Outputs
**Inputs:**
*   $\frac{\partial \mathcal{L}}{\partial \mathbf{c}(\mathbf{x})}$: Gradient of the loss with respect to the final rendered pixel color (shape: $3$ for RGB) [S1].
*   $\mathbf{c}_i$: Color of the $i$-th Gaussian (shape: $3$) [S1].
*   $\alpha_i$: Opacity of the $i$-th Gaussian (scalar) [S1].
*   $\mathcal{M}_i$: Mask value for the $i$-th Gaussian (scalar) [S1].
*   $\mathbf{c}_{bg}$: Background color (shape: $3$) [S1].
*   $N$: Total number of Gaussians sorted by depth (closest to farthest) [S1].
*   $T_i$: Transmittance up to the $i$-th Gaussian, $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j \mathcal{M}_j)$ [S1].
*   $T_{N+1}$: Final transmittance, $T_{N+1} = \prod_{j=1}^{N} (1 - \alpha_j \mathcal{M}_j)$ [S1].
*   $\mathbf{b}_{i+1}$: Intermediate color rendered from the $(i+1)$-th Gaussian to the last, defined recursively [S1].

**Outputs:**
*   $\frac{\partial \mathcal{L}}{\partial \mathcal{M}_i}$: Gradient of the loss with respect to the mask $\mathcal{M}_i$ for each $i \in \{1, \dots, N\}$ [S1].

### Data Structures
*   **Gradients Array**: An array of size $N$ storing $\frac{\partial \mathcal{L}}{\partial \mathcal{M}_i}$ for each Gaussian [S1].
*   **Intermediate Colors**: The forward pass computes $\mathbf{b}_i$ for $i=N+1$ down to $1$ [S1]. $\mathbf{b}_{N+1}$ is initialized to $\mathbf{0}$ for the foreground recursion, as the background contribution is computed separately via $T_{N+1}\mathbf{c}_{bg}$ [S1]. The recursion $\mathbf{b}_i = \mathcal{M}_i \alpha_i \mathbf{c}_i + (1 - \mathcal{M}_i \alpha_i) \mathbf{b}_{i+1}$ builds the foreground color $\mathbf{c}_g(\mathbf{x}) = \mathbf{b}_1$ [S1].

### Numbered Steps
1.  **Forward Pass (Intermediate Colors & Transmittance):** Compute $\mathbf{b}_i$ and $T_i$ for $i = N, \dots, 1$ [S1].
    *   Initialize $\mathbf{b}_{N+1} = \mathbf{0}$ [S1].
    *   For $i$ from $N$ down to $1$:
        $$ \mathbf{b}_i = \mathcal{M}_i \alpha_i \mathbf{c}_i + (1 - \mathcal{M}_i \alpha_i) \mathbf{b}_{i+1} $$
    *   Initialize $T_1 = 1$ [S1].
    *   For $i$ from $2$ to $N+1$:
        $$ T_i = T_{i-1} (1 - \alpha_{i-1} \mathcal{M}_{i-1}) $$
2.  **Gradient Accumulation (Backward Pass):** Compute $\frac{\partial \mathcal{L}}{\partial \mathcal{M}_i}$ for $i = 1, \dots, N$ [S1].
    *   Compute the gradient of the loss with respect to the intermediate color $\mathbf{b}_i$:
        $$ \frac{\partial \mathcal{L}}{\partial \mathbf{b}_i} = T_i \frac{\partial \mathcal{L}}{\partial \mathbf{c}(\mathbf{x})} $$
    *   Compute the gradient of $\mathbf{b}_i$ with respect to $\mathcal{M}_i$:
        $$ \frac{\partial \mathbf{b}_i}{\partial \mathcal{M}_i} = \alpha_i (\mathbf{c}_i - \mathbf{b}_{i+1}) $$
    *   Compute the gradient of the background contribution $\mathbf{c}_b(\mathbf{x})$ with respect to $\mathcal{M}_i$:
        $$ \frac{\partial \mathbf{c}_b(\mathbf{x})}{\partial \mathcal{M}_i} = \frac{-\alpha_i T_{N+1}}{1 - \alpha_i \mathcal{M}_i} \mathbf{c}_{bg} $$
    *   Combine the gradients using the chain rule:
        $$ \frac{\partial \mathcal{L}}{\partial \mathcal{M}_i} = \frac{\partial \mathcal{L}}{\partial \mathbf{b}_i} \cdot \frac{\partial \mathbf{b}_i}{\partial \mathcal{M}_i} + \frac{\partial \mathcal{L}}{\partial \mathbf{c}(\mathbf{x})} \cdot \frac{\partial \mathbf{c}_b(\mathbf{x})}{\partial \mathcal{M}_i} $$
        Substituting and factoring out $\frac{\partial \mathcal{L}}{\partial \mathbf{c}(\mathbf{x})}$ yields the final scalar gradient (via dot product over channels):
        $$ \frac{\partial \mathcal{L}}{\partial \mathcal{M}_i} = \frac{\partial \mathcal{L}}{\partial \mathbf{c}(\mathbf{x})} \cdot \left[ \alpha_i T_i (\mathbf{c}_i - \mathbf{b}_{i+1}) - \frac{\alpha_i T_{N+1}}{1 - \alpha_i \mathcal{M}_i} \mathbf{c}_{bg} \right] $$

### Formulas
*   **Pixel Color Split:** $\mathbf{c}(\mathbf{x}) = \mathbf{c}_g(\mathbf{x}) + \mathbf{c}_b(\mathbf{x})$ [S1].
*   **Background Contribution:** $\mathbf{c}_b(\mathbf{x}) = T_{N+1} \mathbf{c}_{bg}$ [S1].
*   **Intermediate Color Recursion:** $\mathbf{b}_i = \mathcal{M}_i \alpha_i \mathbf{c}_i + (1 - \mathcal{M}_i \alpha_i) \mathbf{b}_{i+1}$ [S1].
*   **Transmittance:** $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j \mathcal{M}_j)$ [S1].
*   **Gradient of Intermediate Color w.r.t Mask:** $\frac{\partial \mathbf{b}_i}{\partial \mathcal{M}_i} = \alpha_i (\mathbf{c}_i - \mathbf{b}_{i+1})$ [S1].
*   **Gradient of Background w.r.t Mask:** $\frac{\partial \mathbf{c}_b(\mathbf{x})}{\partial \mathcal{M}_i} = \frac{-\alpha_i T_{N+1}}{1 - \alpha_i \mathcal{M}_i} \mathbf{c}_{bg}$ [S1].
*   **Final Mask Gradient:** $\frac{\partial \mathcal{L}}{\partial \mathcal{M}_i} = \alpha_i T_i \frac{\partial \mathcal{L}}{\partial \mathbf{c}(\mathbf{x})} (\mathbf{c}_i - \mathbf{b}_{i+1}) - \frac{\alpha_i T_{N+1}}{1 - \alpha_i \mathcal{M}_i} \frac{\partial \mathcal{L}}{\partial \mathbf{c}(\mathbf{x})} \mathbf{c}_{bg}$ [S1].

### Parameters
*   $\lambda_m$: A scaling factor applied to the mask gradient during specific training iterations [S1]. Value: $0.1$ [S1]. Applied during iterations 19,000 to 20,000 [S1].

### Edge Cases and Pitfalls
*   **Division by Zero:** The term $\frac{1}{1 - \alpha_i \mathcal{M}_i}$ becomes undefined if $\alpha_i \mathcal{M}_i = 1$ [S1]. [G] A standard guard is to clamp $\alpha_i \mathcal{M}_i$ to $1 - \epsilon$ where $\epsilon = 10^{-6}$ to prevent numerical instability.
*   **Zero Transmittance:** If $T_i = 0$, the foreground gradient term vanishes, correctly reflecting that the Gaussian is fully occluded [G].
*   **Background Color Dependency:** The gradient depends on $\mathbf{c}_{bg}$ [S1]. If the background is dynamic or unknown, it must be tracked or estimated accordingly [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_mask_gradients(
    grad_color,  # Shape (3,), dL/dc(x)
    c_gaussians, # Shape (N, 3), c_i
    alphas,      # Shape (N,), alpha_i
    masks,       # Shape (N,), M_i
    c_bg,        # Shape (3,), c_bg
    N: int
):
    # Forward pass: compute intermediate colors b_i and transmittances T_i
    # b_history[k] stores b_{k+1} (1-based index). b_history[N] = b_{N+1} = 0.
    b_history = [None] * (N + 1)
    b_history[N] = [0.0, 0.0, 0.0]
    
    # T[k] stores T_{k+1} (1-based index). T[0] = T_1 = 1.
    T = [0.0] * (N + 1)
    T[0] = 1.0

    for i in range(N - 1, -1, -1):
        eff = masks[i] * alphas[i]  # M_{i+1} * alpha_{i+1}
        # b_{i+1} = M_{i+1} * alpha_{i+1} * c_{i+1} + (1 - M_{i+1} * alpha_{i+1}) * b_{i+2}
        b_history[i] = [
            eff * c_gaussians[i][c] + (1.0 - eff) * b_history[i+1][c]
            for c in range(3)
        ]
        # T_{i+2} = T_{i+1} * (1 - alpha_{i+1} * M_{i+1})
        T[i+1] = T[i] * (1.0 - eff)

    # Backward pass: compute dL/dM_i for i = 0..N-1 (Gaussians 1..N)
    grad_M = [0.0] * N

    for i in range(N):
        # Gradient of loss w.r.t intermediate color b_{i+1}: dL/db_{i+1} = T_{i+1} * dL/dc(x)
        grad_b_i = [T[i] * grad_color[c] for c in range(3)]

        # Gradient of b_{i+1} w.r.t M_{i+1}: alpha_{i+1} * (c_{i+1} - b_{i+2})
        grad_b_M = [alphas[i] * (c_gaussians[i][c] - b_history[i+1][c]) for c in range(3)]

        # Foreground gradient component (dot product for scalar loss)
        grad_M_fg = sum(grad_b_i[c] * grad_b_M[c] for c in range(3))

        # Background gradient component
        denom = 1.0 - alphas[i] * masks[i]
        if abs(denom) < 1e-6:
            grad_M_bg = 0.0
        else:
            # dL/dc_b * dc_b/dM_{i+1}
            grad_c_b_M = [(-alphas[i] * T[N] / denom) * c_bg[c] for c in range(3)]
            grad_M_bg = sum(grad_color[c] * grad_c_b_M[c] for c in range(3))

        grad_M[i] = grad_M_fg + grad_M_bg

    return grad_M
```

## Operating characteristics
*   **Time Complexity:** $O(N)$ per pixel, where $N$ is the number of Gaussians [G]. The forward and backward passes each require a single linear pass over the sorted Gaussians [G].
*   **Memory Complexity:** $O(N)$ to store intermediate colors $\mathbf{b}_i$ and transmittances $T_i$ for the backward pass [G].
*   **Measured Performance:** On Mip-NeRF360, the method achieves PSNR 27.44, SSIM 0.811, and LPIPS 0.227 while reducing the Gaussian count to 1.205M, compared to standard 3DGS (PSNR 27.45, SSIM 0.811, LPIPS 0.223, 3.204M Gaussians) [S1].
*   **Strengths:** Enables exact gradient computation for learnable masks, facilitating adaptive Gaussian pruning and representation optimization [S1].
*   **Limitations:** Requires storing per-Gaussian intermediate colors, increasing memory overhead compared to standard opacity backpropagation [G]. The division by $(1 - \alpha_i \mathcal{M}_i)$ introduces numerical sensitivity near full opacity [S1].
*   **When to use:** Training 3D Gaussian Splatting models with learnable masks for adaptive representation or pruning [S1].
*   **When not to use:** Standard rendering without mask parameters, or memory-constrained environments where $O(N)$ storage per pixel is prohibitive [G].

## Background
MaskGaussian was introduced in "MaskGaussian: Adaptive 3D Gaussian Representation from Probabilistic Masks" [S1]. The method applies Gaussian pruning at the 20,000th iteration when training from scratch, using a mask parameter $\lambda_m = 0.1$ during iterations 19,000 to 20,000 [S1]. It is compared against LightGaussian, which compresses an already trained model, demonstrating comparable PSNR and SSIM to standard 3DGS while significantly reducing the Gaussian count [S1].

## Sources
[S1] MaskGaussian: Adaptive 3D Gaussian Representation from Probabilistic Masks, https://doi.org/10.1109/cvpr52734.2025.00072, fetched 2026-10-30
