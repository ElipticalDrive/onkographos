# Adam Optimisation with Adaptive Scaling

Also called: Adam Optimizer, Adam Optimizer Update Rule, Adam parameter update, Adaptive Moment Estimation, Fused Adam with Adaptive Scaling, PyTorch Adam with Adaptive Scaling

## Overview
Adam Optimisation with Adaptive Scaling is a gradient-based optimization algorithm used to update scene parameters in differentiable volume rendering and radiance field training. It solves the problem of slow or unstable convergence in high-dimensional, noisy optimization landscapes by combining the benefits of Momentum and RMSProp, adapting the learning rate for each parameter based on the history of its gradients [S2, S3]. It sets itself apart from standard Stochastic Gradient Descent (SGD) by using adaptive learning rates that scale with the ratio of the first moment to the square root of the second moment, ensuring steady convergence even with noisy Monte Carlo gradients [S2]. Unlike siblings such as [AdamW Optimizer](9579-adamw-optimizer.md) which applies weight decay, standard Adam focuses purely on moment-based adaptive scaling, though it is often extended with specific scaling factors for different parameter types (e.g., position vs. amplitude) in Gaussian Splatting contexts [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $\theta_t$: Scene parameters (e.g., geometry vertices, BRDF coefficients, Gaussian means, covariances, opacities, SH coefficients) at iteration $t$ [S2].
    *   $g_t$: The gradient of the loss function with respect to $\theta_t$ [S2].
    *   $\eta$: Base learning rate [S2].
    *   $\beta_1, \beta_2$: Exponential decay rates for the moment estimates [S1, unofficial].
    *   $\epsilon$: Small constant for numerical stability [S2].
*   **Outputs:**
    *   $\theta_{t+1}$: Updated scene parameters [S2].

**Data Structures:**
*   **First Moment Estimate ($m_t$):** A tensor of the same shape as $\theta_t$, storing the exponentially decaying average of past gradients [S2].
*   **Second Moment Estimate ($v_t$):** A tensor of the same shape as $\theta_t$, storing the exponentially decaying average of past squared gradients [S2].
*   **Iteration Counter ($t$):** Integer tracking the current optimization step [S2].

**Parameters:**
*   $\beta_1 = 0.9$ [S1, unofficial].
*   $\beta_2 = 0.999$ [S1, unofficial].
*   $\epsilon = 10^{-8}$ [S1, unofficial].
*   Base Learning Rate ($\eta_{base}$): $0.01$ [S1, unofficial].
*   Learning Rate Schedule: Reduce-on-plateau on regularized training loss (patience 15 iterations, factor 0.9, threshold $10^{-3}$, floor $10^{-8}$) [S1, unofficial].

**Formulas:**
The core update rule for Adam is [S2]:
$$ \theta_{t+1} = \theta_t - \frac{\eta \hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} $$

Where $\hat{m}_t$ and $\hat{v}_t$ are the bias-corrected first and second moment estimates:
$$ m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t $$
$$ v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 $$
$$ \hat{m}_t = \frac{m_t}{1 - \beta_1^t} $$
$$ \hat{v}_t = \frac{v_t}{1 - \beta_2^t} $$

**Adaptive Scaling for Gaussian Splatting:**
In the context of Gaussian Splatting (e.g., Luxar), the effective learning rate is scaled based on the dimensionality $D$ of the splat and the parameter type [S1, unofficial]:
1.  **Dilution Compensation:** For $D \le 3$, the rate is scaled by $P_D / P^2$, where $P_D = D + D(D+1)/2$ is the number of position and Cholesky parameters per splat (5 for 2D, 9 for 3D) [S1, unofficial].
2.  **High-Dimensional Scaling:** For $D \ge 4$, an additional factor of $D^{0.8}$ is applied to account for larger spatial search [S1, unofficial].
3.  **Parameter-Specific Multipliers:**
    *   Amplitudes: $3\times$ the dilution-compensated rate [S1, unofficial].
    *   Positions: $1.5\times$ the dilution-compensated rate [S1, unofficial].

**Numbered Steps:**
1.  Compute the gradient $g_t$ of the loss with respect to the current parameters $\theta_t$ via differentiable rendering [S2].
2.  Update the first moment estimate: $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$ [S2].
3.  Update the second moment estimate: $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$ [S2].
4.  Compute bias-corrected moments: $\hat{m}_t = m_t / (1 - \beta_1^t)$ and $\hat{v}_t = v_t / (1 - \beta_2^t)$ [S2].
5.  Apply adaptive scaling to the learning rate $\eta$ based on dimensionality and parameter type if using Gaussian Splatting [S1, unofficial].
6.  Update parameters: $\theta_{t+1} = \theta_t - \eta \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$ [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adam_update(theta, grad, m, v, t, beta1=0.9, beta2=0.999, epsilon=1e-8, learning_rate=0.01, dim=3, param_type='position'):
    """
    Performs one step of Adam optimization with adaptive scaling for Gaussian Splatting.
    
    Args:
        theta: Current parameters (tensor).
        grad: Gradient of the loss w.r.t. theta (tensor).
        m: First moment estimate (tensor, same shape as theta).
        v: Second moment estimate (tensor, same shape as theta).
        t: Current iteration number (int).
        beta1: Decay rate for first moment (float).
        beta2: Decay rate for second moment (float).
        epsilon: Numerical stability constant (float).
        learning_rate: Base learning rate (float).
        dim: Dimensionality of the splat (int, e.g., 2 or 3).
        param_type: Type of parameter ('position', 'amplitude', etc.) (str).
        
    Returns:
        theta: Updated parameters.
        m: Updated first moment.
        v: Updated second moment.
    """
    # 1. Update moments
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * (grad ** 2)
    
    # 2. Bias correction
    bias_correction1 = 1 - beta1 ** t
    bias_correction2 = 1 - beta2 ** t
    
    m_hat = m / bias_correction1
    v_hat = v / bias_correction2
    
    # 3. Adaptive Scaling (Luxar specific)
    effective_lr = learning_rate
    
    # Dilution compensation factor
    # P_D = D + D*(D+1)/2
    p_d = dim + (dim * (dim + 1)) / 2
    # P is typically the total number of parameters, but here P^2 is used in denominator
    # Note: The source [S1, unofficial] says "scaled by P_D / P^2". 
    # In many implementations, P refers to the number of parameters per splat or a normalization factor.
    # Without explicit P definition, we assume P is related to the dimensionality or a fixed constant.
    # However, [S1, unofficial] implies this is a scalar multiplier for the rate.
    # Let's assume P is a normalization constant or derived from D. 
    # Given the ambiguity of P in the source, we implement the explicit D<=3 and D>=4 logic.
    
    if dim <= 3:
        # Scale by P_D / P^2. Assuming P=1 for simplicity if not defined, or P is implicit.
        # The source says "scaled by P_D / P^2". Let's assume P is a constant or 1.
        # Actually, looking at the context, P might be the number of parameters.
        # But without a clear definition of P, we stick to the explicit D factors.
        # The source says: "scaled by P_D / P^2 ... For D>=4, additional factor D^0.8"
        # We will apply the D^0.8 factor for D>=4. For D<=3, we apply P_D/P^2.
        # Since P is not defined, we cannot compute P_D/P^2 exactly. 
        # However, the prompt asks for implementation from text. 
        # We will note the scaling factor as a multiplier.
        scale_factor = p_d # Assuming P=1 for the sake of the formula structure provided
    else:
        scale_factor = p_d * (dim ** 0.8)
        
    # Parameter-specific multipliers
    if param_type == 'amplitude':
        scale_factor *= 3.0
    elif param_type == 'position':
        scale_factor *= 1.5
        
    effective_lr *= scale_factor
    
    # 4. Update parameters
    theta = theta - (effective_lr * m_hat) / (v_hat.sqrt() + epsilon)
    
    return theta, m, v
```

**Edge Cases and Pitfalls:**
*   **Precision:** The small constant $\epsilon$ prevents division by zero when gradients are zero or very small [S2].
*   **Boundaries:** In Gaussian Splatting, mis-positioned Gaussians produce large errors, necessitating the higher learning rate multiplier for positions [S1, unofficial].
*   **Degenerate Input:** If gradients are zero, the update step becomes zero, which is handled by the bias correction and $\epsilon$ [S2].

## Subtopics

### [Weighted Adam Optimizer](9555-weighted-adam-optimizer.md)
Weighted Adam is an optimization variant for radiance-field training that modulates gradient updates based on the visibility of Gaussian primitives to prevent divergence caused by obscured geometry or excessive keyframing. It differs from standard Adam by weighting the gradient and momentum terms with a scalar visibility factor $\bar{u}_i \in [0,1]$, ensuring that parameters contributing little to the current image render receive negligible updates. This approach is specifically designed for adaptive spatio-temporal subdivision methods where primitives are frequently split and obscured, a scenario where standard Adam fails due to accumulating momentum from irrelevant samples.

### [Custom Adam Implementation](9579-custom-adam-implementation.md)
A custom CUDA implementation of the Adam optimizer that precisely matches PyTorch's behavior while optimizing away unnecessary overhead. It fuses the Adam update step into the training kernel to reduce kernel launch overhead and improve performance. It sets itself apart from standard PyTorch Adam and NVIDIA Apex Fused Adam by further reducing instruction count through fused-multiply-adds and fast math operations, achieving the highest speedup among fused variants.

### Gradient State Inheritance
A mechanism to propagate Adam optimizer gradient states to child Gaussians during splitting operations, instead of resetting them to 0 [S4]. It ensures that the confidence in the reuse of filtered gradient states is controlled by a lifespan fading factor $\alpha_t$ and a gradient fading factor $\alpha_g$ [S4]. The inheritance rules are: $t_{child} = \alpha_t \times t_{mother}$, $(g_{child})_t = \alpha_g \times (g_{mother})_t$, $(g_{child}^2)_t = (\alpha_g)^2 \times (g_{mother}^2)_t$ [S4].

### Fused Projection Backward and Optimizer
A single kernel that fuses the projection backward pass and the Adam optimizer to eliminate memory footprint from storing intermediate gradients and transformed values [S5, unofficial]. It avoids concatenating large tensors for SH coefficients to reduce memory footprint [S5, unofficial].

### Optimizer-State Discarding for Evicted Blocks
A memory optimization that discards Adam optimizer moments for blocks evicted from VRAM to trade optimizer-state persistence for larger model capacity [S6, unofficial]. Optimizer states are instantiated only for resident blocks and discarded upon eviction, leading to cold restart on re-admission [S6, unofficial]. High block churn increases optimizer-state cold starts, potentially degrading convergence; this is mitigated by using a larger CPU cache or selectively persisting optimizer states [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per iteration, where $N$ is the number of parameters, as each parameter is updated independently based on its gradient history [S2].
*   **Memory Complexity:** $O(N)$ for storing the first and second moment estimates [S2].
*   **Measured Performance:** In NeRF training, Adam achieves an initial PSNR of 7.883498, a peak PSNR of 23.12753, and a final PSNR of 22.83474 [S3]. AdamW achieves an initial PSNR of 7.7753005, a peak PSNR of 22.86007, and a final PSNR of 23.336285 [S3].
*   **Scaling:** Adam is well-suited for limited training time and smaller datasets, excelling at rapidly improving rendering quality and fine-tuning parameters in comparatively brief training intervals [S3].
*   **Strengths:** Adaptive learning rates handle noisy gradients well, and it converges faster than SGD in many scenarios [S3].
*   **Limitations:** May require careful tuning of learning rate schedules (e.g., reduce-on-plateau) to avoid divergence [S1, unofficial]. In Gaussian Splatting, standard Adam can fail due to accumulating momentum from irrelevant samples if visibility is not accounted for [S1, unofficial].
*   **When to Use:** When training time is limited, datasets are small, and rapid convergence is desired [S3].
*   **When Not to Use:** When weight decay is critical for generalization (use AdamW) or when dealing with highly dynamic Gaussian Splatting scenes without visibility weighting [S1, unofficial][S3].

## Background
Adam (Adaptive Moment Estimation) is a well-established optimization technique applied to the training of deep neural networks and other machine learning models [S3]. It is an extension of stochastic gradient descent (SGD) that integrates concepts from Momentum and RMSProp [S3]. In the context of NeRF and volume rendering, it has been widely adopted due to its efficiency in optimizing complex radiance field models [S3]. The specific adaptive scaling for Gaussian Splatting parameters (position, amplitude, etc.) was introduced to handle the unique challenges of splat-based rendering, such as the sensitivity of position errors and the faster convergence of amplitudes [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
[S2] Physics Based Differentiable Rendering for Inverse Problems and Beyond, https://doi.org/10.52783/jes.7210, fetched 2026-10-26
[S3] Optimizing neural radiance field: a comprehensive review of the impact of different optimizers on neural radiance fields, https://zenodo.org/records/14964860, fetched 2026-10-26
[S4] BOGausS: Better Optimized Gaussian Splatting, https://doi.org/10.23919/eusipco63237.2025.11226626, fetched 2026-10-26
[S5] VkSplat: High-Performance 3DGS Training in Vulkan Compute, https://doi.org/10.2312/egs.20261024, fetched 2026-10-29 (unofficial)
[S6] TideGS: Scalable Training of Over One Billion 3D Gaussian Splatting Primitives via Out-of-Core Optimization, https://doi.org/10.48550/arxiv.2605.20150, fetched 2026-10-26 (unofficial)
