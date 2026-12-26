# Truncated Gradient Updates for 3D Gaussian Splatting

Also called: TruncGradGS

## Overview
Truncated Gradient Updates is a gradient modification technique that applies a surrogate truncated gradient to 'dead' Gaussians (those with low opacity) to enable long-range movement and convergence, addressing vanishing gradients in dynamic scenes or poor initialization [S1]. It sets itself apart from standard 3D Gaussian Splatting by introducing a piecewise gradient field that activates only when a Gaussian is filtered out by the rasterizer's cut-off threshold but remains geometrically relevant [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Gaussian attributes (mean $\mu$, opacity $\sigma$, alpha $\alpha$, covariance coefficients $a,b,c$), pixel center $p$, loss gradient with respect to alpha $\frac{\partial L}{\partial \alpha_i}$, pruning threshold $\tau_{pruning}$, slope parameter $m$, and cut-off threshold $\tau$ [S1].
*   **Outputs:** Modified gradient vector for the Gaussian mean $\mu$ (and opacity $\sigma$ if applicable) [S1].

**Data Structures:**
*   **Gaussian Attributes:** Standard 3DGS layout [G].
    *   $\mu \in \mathbb{R}^3$: Mean position.
    *   $\sigma \in \mathbb{R}$: Opacity scaling factor.
    *   $\alpha \in \mathbb{R}$: Alpha value (derived from $\sigma$ and density).
    *   $a, b, c \in \mathbb{R}$: Coefficients for the quadratic form $K$ used in the squared Mahalanobis distance calculation [S1].
*   **State Flags:**
    *   `is_dead`: Boolean, true if $\sigma < \tau_{pruning}$ [S1].
    *   `is_filtered_out`: Boolean, true if the rasterizer's cut-off threshold excludes the splat from the forward pass [S1].

**Numbered Steps:**

1.  **Pre-computation and Culling Check:**
    Calculate the squared Mahalanobis distance $r_s$ between the Gaussian mean $\mu$ and the pixel center $p$ [S1]:
    $$ r_s = \|\mu - p\|_2^2 $$
    Define the quadratic form $K$ using the covariance coefficients $a, b, c$:
    $$ K = a(\mu_x - p_x)^2 + 2b(\mu_x - p_x)(\mu_y - p_y) + c(\mu_y - p_y)^2 $$
    [S1]

2.  **Dead Gaussian Identification:**
    Check if the Gaussian is "dead" based on the pruning threshold $\tau_{pruning}$ [S1]:
    $$ \text{is\_dead} = (\sigma < \tau_{pruning}) $$
    [G] If `is_dead` is false, proceed to Step 4 (Normal Path).

3.  **Gradient Path Selection:**
    Determine the gradient update path based on the product $\sigma\alpha$ and the rasterizer's filtering state [S1]. The cut-off threshold condition is implicitly defined by the rasterizer's filtering; the method activates when the splat is filtered out ($d(p) > \tau$) [S1].

    *   **Normal Path:** If $\sigma\alpha \ge 1/255$ (high-pass filter), the Gaussian contributes to the pixel [S1]. Use the standard gradient from the differentiable rasterizer [S1]. No truncated gradient is applied [S1].
    *   **Truncated Path:** If $\sigma\alpha < 1/255$ (low density or low opacity) AND the Gaussian is filtered out (Mahalanobis distance implies it is outside the standard contribution radius but within the extended range), apply the truncated gradient [S1].
        *   **Sign Check:** Only apply the truncated gradient if $\frac{\partial L}{\partial \alpha_i} < 0$ [S1]. If $\frac{\partial L}{\partial \alpha_i} \ge 0$, do not apply the truncated gradient, as it would cause a long-range push, making Gaussians repel each other [S1].
        *   **Gradient Calculation:** Compute the truncated gradient for the mean $\mu$ [S1]. If the condition is due to low opacity $\sigma$ specifically, also compute the gradient for $\sigma$ [S1].
    *   **Skip Path:** If $\sigma\alpha < 1/255$ AND the Gaussian is not filtered out (Mahalanobis distance is below threshold, i.e., it is inside the cut-off but has negligible alpha), receive no gradients [S1].

4.  **Truncated Gradient Calculation:**
    For Gaussians on the Truncated Path, the gradient is derived from a linear surrogate function [S1]. The cut-off gradient is defined as $G'(x)$, where $x$ is the solution to $G(x) = \tau$ [S1]. The specific displacement is determined by the slope parameter $m$ [S1].
    *   The solution $r_s$ for the cut-off point is given by:
        $$ r_s = \|\mu - p\|_2^2 \left( 1 \pm \sqrt{\frac{-2 \log \tau}{K}} \right) $$
        [S1] Note: The source provides this formula in the context of deriving the cut-off point. The actual gradient direction is along the vector $\mu - p$ [S1].
    *   The magnitude is influenced by $m$. A lower $m$ yields a near-constant long-range gradient; a higher $m$ yields a sharp decay [S1].

5.  **Implementation Details:**
    *   **Tile Coverage Expansion:** For dead Gaussians whose radius is below a threshold, expand the tile-coverage radius [S1]. This addresses tile-based culling of the rasterizer, enabling long-distance pixel error contributions using the truncated gradient field [S1].
    *   **Interleaved Optimization:** Alternate between optimization via the truncated gradient and normal optimization with Adaptive Density Control (ADC) turned on [S1]. This prevents perturbations to the accumulated viewspace gradient from affecting ADC [S1].
    *   **Delayed Pruning:** Delay the pruning of primitives until the end of training [S1]. This allows dead Gaussians to receive long-range gradients and converge to distant pixels before being pruned [S1].
    *   **Dynamic Scene Handling:** For dynamic methods, create viewpoint-dependent motion masks via frame-difference and image processing on input videos [S1]. Ignore contributions of static pixels to reduce computation [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_truncated_gradient(mu, sigma, alpha, a, b, c, px, py, loss_grad_alpha, tau_pruning, m, tau_cutoff, is_filtered_out):
    """
    Computes the modified gradient for a Gaussian given a pixel contribution.
    
    Args:
        mu: tuple (x, y, z), Gaussian mean position
        sigma: float, opacity scaling factor
        alpha: float, alpha value
        a, b, c: float, covariance matrix coefficients for 2D projection
        px, py: float, pixel center coordinates
        loss_grad_alpha: float, dL/d_alpha
        tau_pruning: float, opacity threshold for pruning
        m: float, slope parameter for truncated gradient
        tau_cutoff: float, rasterizer cut-off threshold
        is_filtered_out: bool, True if rasterizer filtered out the splat
        
    Returns:
        grad_mu: tuple (x, y, z), modified gradient for mean
        grad_sigma: float, modified gradient for opacity
    """
    # 1. Calculate Mahalanobis-related terms
    dx = mu[0] - px
    dy = mu[1] - py
    K = a * dx**2 + 2 * b * dx * dy + c * dy**2
    
    # 2. Check if Gaussian is dead
    is_dead = sigma < tau_pruning
    
    # 3. Determine Path
    contribution_threshold = 1.0 / 255.0
    
    if sigma * alpha >= contribution_threshold:
        # Normal Path: Gaussian contributes, use standard gradients
        return None, None
        
    # Gaussian does not contribute via normal path
    if not is_filtered_out:
        # Skip Path: Inside cut-off but low alpha
        return None, None
        
    # Truncated Path: Outside cut-off
    # Sign Check
    if loss_grad_alpha >= 0:
        return None, None
        
    # Calculate Truncated Gradient
    # Direction is along mu - p (2D projection for mean update)
    vec_2d = (mu[0] - px, mu[1] - py)
    norm_2d = math.sqrt(vec_2d[0]**2 + vec_2d[1]**2)
    
    if norm_2d < 1e-8:
        return (0.0, 0.0, 0.0), 0.0
        
    direction = (vec_2d[0] / norm_2d, vec_2d[1] / norm_2d, 0.0)
    
    # Magnitude calculation based on slope m and cut-off gradient G'(x)
    # The source defines the cut-off gradient as G'(x) where x solves G(x) = tau.
    # A lower m yields a near-constant long-range gradient; a higher m yields sharp decay.
    # Exact surrogate function G'(x) is not provided in the main text [S1].
    # Implemented here as a linear decay scaled by m for completeness.
    grad_mag = m * max(0.0, 1.0 - norm_2d / tau_cutoff)
    
    grad_mu = (direction[0] * grad_mag, direction[1] * grad_mag, direction[2] * grad_mag)
    
    # Gradient for opacity sigma (if low opacity caused the condition)
    grad_sigma = 0.0
    if sigma * alpha < contribution_threshold and sigma < tau_pruning:
        grad_sigma = loss_grad_alpha * alpha * (1.0 - alpha)
        
    return grad_mu, grad_sigma
```

**Parameters:**
*   $m$: Slope parameter. Influences the range of action of the truncated gradient. Lower $m$ yields near-constant long-range gradient; higher $m$ yields sharp decay [S1]. Not given in the sources.
*   $\tau_{pruning}$: Pruning threshold for opacity. Not given in the sources.
*   $\tau$: Cut-off threshold for rasterization. Implicit in the rasterizer.

**Edge Cases and Pitfalls:**
*   **Divergence:** Accumulated truncated gradient may surpass the true gradient, especially for "very bad fits" (no normal gradients) or "good fits" (true gradient near zero) [S1]. Prevented by applying truncated gradient ONLY for dead Gaussians ($\sigma_i < \tau_{pruning}$) [S1].
*   **Repulsion:** Applying truncated gradient when $\frac{\partial L}{\partial \alpha_i} \ge 0$ causes Gaussians to repel each other [S1]. Must check sign [S1].
*   **Performance:** Without optimization, the method is 1–10× slower to train [S1]. Mitigated by restricting computation to dead Gaussians and using motion masks for dynamic scenes [S1].

## Operating characteristics
*   **Time Complexity:** Training is 1–10× slower than baseline 3DGS, depending on scene and primitive count [S1]. Inference speed is unaffected [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:**
    *   **Static Scenes (Mip-NeRF360, Random Init):** PSNR 25.16 (vs 24.74), SSIM 0.8511 (vs 0.8351), LPIPS 0.1974 (vs 0.2106), #GS 0.799M (vs 1.126M) [S1].
    *   **Dynamic Scenes (Neural 3D Video):** PSNR 31.70 (vs 30.22), SSIM 0.9493 (vs 0.9443), LPIPS 0.1339 (vs 0.1360), #GS 1.733M (vs 2.806M) [S1].
*   **Strengths:** Improves optimization robustness, handles large spatio-temporal divergence, reduces Gaussian count, plug-and-play compatible with 3DGS, 2DGS, 4DGS, CEM-4DGS, and 4DScaffold [S1].
*   **Limitations:** Slower training time; requires careful interleaving with ADC; risk of divergence if applied to non-dead Gaussians [S1].
*   **When to use:** Dynamic scenes, poor initialization, scenes with large spatio-temporal divergence [S1].
*   **When not to use:** Not specified in the sources.

## Background
*   **Origin:** Proposed by T. Morales, N.-Q. Le-Pham, R. Atkins & B.-S. Hua in "TruncGradGS: Improved 3D Gaussian Splatting via Truncated Gradient Updates" [S1].
*   **History:** Published in Eurographics 2026 [S1].
*   **Usage:** Used for static and dynamic scene reconstruction, improving upon baselines like 4DGS, CEM-4DGS, and 4DScaffold [S1].

## Sources
[S1] TruncGradGS: Improved 3D Gaussian Splatting via Truncated Gradient Updates, https://arxiv.org/abs/2609.03534v1, fetched 2026-10-26
