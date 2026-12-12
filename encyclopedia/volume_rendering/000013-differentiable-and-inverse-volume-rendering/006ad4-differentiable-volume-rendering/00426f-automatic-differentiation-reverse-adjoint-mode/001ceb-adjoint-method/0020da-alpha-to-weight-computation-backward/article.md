# Alpha-to-Weight Computation (Backward)

Also called: Alpha to Weight Conversion (Backward)

## Overview
Computes the gradient of the rendering loss with respect to per-sample alpha values, given gradients with respect to the rendered weights and the final transmittance [S1, unofficial][S2, unofficial]. It implements the reverse-mode automatic differentiation step for the alpha-to-weight forward pass [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `alpha`: 1D tensor of size $N$ (total samples across all rays), containing opacity values $\alpha_i$ [S2, unofficial].
    *   `weight`: 1D tensor of size $N$, containing rendered weights $w_i$ from the forward pass [S2, unofficial].
    *   `T`: 1D tensor of size $N$, containing transmittance values $T_i$ at each sample point [S2, unofficial].
    *   `alphainv_last`: 1D tensor of size $N_{\text{rays}}$, containing the final transmittance for each ray [S2, unofficial].
    *   `i_start`: 1D tensor of size $N_{\text{rays}}$, containing the starting sample index for each ray [S2, unofficial].
    *   `i_end`: 1D tensor of size $N_{\text{rays}}$, containing the ending sample index (exclusive) for each ray [S2, unofficial].
    *   `grad_weights`: 1D tensor of size $N$, containing the gradient of the loss with respect to the weights $\frac{\partial L}{\partial w_i}$ [S1, unofficial][S2, unofficial].
    *   `grad_last`: 1D tensor of size $N_{\text{rays}}$, containing the gradient of the loss with respect to the final transmittance $\frac{\partial L}{\partial T_{\text{last}}}$ [S1, unofficial][S2, unofficial].
*   **Output:**
    *   `grad`: 1D tensor of size $N$, containing the gradient of the loss with respect to the alpha values $\frac{\partial L}{\partial \alpha_i}$ [S1, unofficial][S2, unofficial].

**Data Structures:**
Not given in the sources.

**Algorithm Steps:**
1. Initialize a backward cumulative gradient variable, `back_cum`, for each ray using the final transmittance gradient and the final transmittance value [S1, unofficial][S2, unofficial].
2. Iterate backwards through the samples for each ray, from the last sample index ($i_e - 1$) down to the first sample index ($i_s$) [S1, unofficial][S2, unofficial].
3. For each sample $i$, compute the gradient with respect to alpha using the current `back_cum` and the forward pass values [S1, unofficial][S2, unofficial].
4. Update `back_cum` by adding the product of the current sample's weight gradient and its weight to the cumulative term for the next iteration [S1, unofficial][S2, unofficial].

**Formulas:**
The gradient for a specific sample $i$ along a ray is computed as [S1, unofficial][S2, unofficial]:

$$
\frac{\partial L}{\partial \alpha_i} = \frac{\partial L}{\partial w_i} T_i - \frac{\text{back\_cum}}{1 - \alpha_i + \epsilon}
$$

The backward cumulative gradient is updated as [S1, unofficial][S2, unofficial]:

$$
\text{back\_cum}_{\text{new}} = \text{back\_cum}_{\text{old}} + \frac{\partial L}{\partial w_i} w_i
$$

Where:
*   $\frac{\partial L}{\partial w_i}$ is `grad_weights[i]` [S1, unofficial].
*   $T_i$ is `T[i]` [S2, unofficial].
*   $\alpha_i$ is `alpha[i]` [S2, unofficial].
*   $w_i$ is `weight[i]` [S2, unofficial].
*   $\epsilon$ is a small constant for numerical stability [S1, unofficial][S2, unofficial].

**Parameters:**
*   **Numerical stability epsilon ($\epsilon$):** A small value, typically $10^{-10}$, added to the denominator $(1 - \alpha_i)$ to prevent division by zero when $\alpha_i$ approaches 1.0 [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def alpha_to_weight_backward(alpha, weight, T, alphainv_last, i_start, i_end, grad_weights, grad_last, n_rays):
    """
    Computes gradients of the loss with respect to alpha values.
    
    Args:
        alpha: 1D array/tensor of length N, alpha values for all samples.
        weight: 1D array/tensor of length N, rendered weights for all samples.
        T: 1D array/tensor of length N, transmittance values for all samples.
        alphainv_last: 1D array/tensor of length n_rays, final transmittance per ray.
        i_start: 1D array/tensor of length n_rays, start index per ray.
        i_end: 1D array/tensor of length n_rays, end index (exclusive) per ray.
        grad_weights: 1D array/tensor of length N, gradient w.r.t weights.
        grad_last: 1D array/tensor of length n_rays, gradient w.r.t final transmittance.
        n_rays: Integer, number of rays.
        
    Returns:
        grad: 1D array/tensor of length N, gradient w.r.t alpha.
    """
    grad = [0.0] * len(alpha)
    
    for i_ray in range(n_rays):
        i_s = i_start[i_ray]
        i_e = i_end[i_ray]
        
        back_cum = grad_last[i_ray] * alphainv_last[i_ray]
        
        for i in range(i_e - 1, i_s - 1, -1):
            denom = 1.0 - alpha[i] + 1e-10
            grad[i] = grad_weights[i] * T[i] - back_cum / denom
            back_cum += grad_weights[i] * weight[i]
            
    return grad
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If $\alpha_i$ is exactly 1.0, the term $(1 - \alpha_i)$ becomes zero [S1, unofficial]. The addition of $\epsilon = 10^{-10}$ prevents this [S1, unofficial][S2, unofficial].
*   **Ray Boundaries:** The loop range must strictly respect `i_start` and `i_end` to avoid accessing invalid memory or processing samples belonging to other rays [G].
*   **Precision:** The backward pass relies on values from the forward pass (`T`, `weight`, `alpha`) [G]. Any numerical errors in the forward pass will propagate [G].

## Subtopics

### Opacity Response Derivation
This variant focuses on the derivative of the rendered image with respect to continuous opacity multipliers $\eta$ in the context of 3D Gaussian Splatting, rather than discrete alpha values [S3, unofficial]. It derives the gradient by isolating the contribution of a single Gaussian $g_\ell$ at depth rank $\ell$ [S3, unofficial]. The rendered color is expressed as $I_{vpq}(\eta) = A_{<\ell} + T_\ell \alpha_\ell(\eta)c_\ell + (1 - \alpha_\ell(\eta))C^\ell_{\text{back}}$, where $A_{<\ell}$ is the foreground contribution, $T_\ell$ is the transmittance to $\ell$, $c_\ell$ is the Gaussian color, and $C^\ell_{\text{back}}$ is the suffix color [S3, unofficial]. The suffix color is computed as $C^\ell_{\text{back}} = \sum_{r=\ell+1}^{L_{vp}} \left( \prod_{u=\ell+1}^{r-1} (1 - \alpha_u) \right) \alpha_r c_r + \left( \prod_{u=\ell+1}^{L_{vp}} (1 - \alpha_u) \right) c_{\text{bg}}$ [S3, unofficial]. Here, $L_{vp}$ denotes the number of Gaussians covering pixel $p$ in view $v$ [S3, unofficial]. The derivative is $\frac{\partial I_{vpq}(\eta)}{\partial \eta_i} = T_\ell \alpha_\ell (c_\ell - C^\ell_{\text{back}})$ evaluated at the reference model [S3, unofficial]. This exact correspondence holds only if projected footprints remain fixed and alpha values are not clamped [S3, unofficial]. Alpha clamping, contribution thresholds, and early ray termination can invalidate this exact derivative [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.

## Background
The alpha-to-weight backward computation is a fundamental operation in differentiable volume rendering [S1, unofficial][S2, unofficial]. It was introduced as part of the broader framework for computing gradients through the volume rendering integral using reverse-mode automatic differentiation [S1, unofficial][S2, unofficial]. The specific implementation details, including the numerical stability epsilon, are documented in the source code of DirectVoxGO [S1, unofficial] and its reference implementation [S2, unofficial]. The variant for opacity multipliers in Gaussian Splatting is described in SplatQ [S3, unofficial].

## Sources
[S1] sunset1995/DirectVoxGO, https://github.com/sunset1995/DirectVoxGO, fetched 2026-10-26 (unofficial)
[S2] gkouros/ref-dvgo, https://github.com/gkouros/ref-dvgo, fetched 2026-10-28 (unofficial)
[S3] SplatQ: Interaction-Aware Pruning of 3D Gaussian Splatting via Quadratic Selection, https://arxiv.org/abs/2610.13503, fetched 2026-10-29 (unofficial)
