# Weighted Adam Optimizer

Also called: Visibility-aware Adam, Weighted Adam, Weighted Adam Optimization, Weighted Adam Updates

## Overview
Weighted Adam is an optimization variant for radiance-field training that modulates gradient updates based on the visibility of Gaussian primitives to prevent divergence caused by obscured geometry or excessive keyframing [S1]. It differs from standard Adam by weighting the gradient and momentum terms with a scalar visibility factor $\bar{u}_i \in [0,1]$, ensuring that parameters contributing little to the current image render receive negligible updates [S1]. This approach is specifically designed for adaptive spatio-temporal subdivision methods where primitives are frequently split and obscured, a scenario where standard Adam fails due to accumulating momentum from irrelevant samples [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Current parameters $\theta_{i-1}$, raw gradients $g_{\text{raw}}$, previous first and second moment estimates $m_{i-1}, v_{i-1}$, previous bias correction accumulators $b_{i-1}^m, b_{i-1}^v$, hyperparameters $\beta_1, \beta_2, \alpha, \gamma$ [G].
*   **Outputs:** Updated parameters $\theta_i$, updated moments $m_i, v_i$, updated bias accumulators $b_i^m, b_i^v$ [G].

**Data Structures:**
*   **Parameters:** Tensors of shape matching the model weights (e.g., Gaussian centers, covariances, colors) [G].
*   **Moments:** Tensors of same shape as parameters, initialized to zero [G].
*   **Bias Accumulators:** Tensors of same shape as parameters, initialized to zero [G]. Unlike standard Adam counters, these are weighted sums that track the effective decay history [S1].

**Step 1: Compute Visibility Weight**
For each Gaussian primitive $g$ in the current training image $l$, compute the weight $\eta$ (denoted $\bar{u}_i$ in the update formulas) as the average transmittance over the projected pixels [S1]:
$$ \eta = \overline{T}_{g,l} = \frac{\sum_{p \in l} T_{g,p}}{N_{g,l}^p} $$
where $T_{g,p}$ is the transmittance of Gaussian $g$ at pixel $p$, and $N_{g,l}^p$ is the number of pixels covered by the Gaussian in image $l$ [S1]. The weight $\eta$ lies in $[0,1]$ [S1].

**Step 2: Modulate Learning Rate**
Modulate the base learning rate $\gamma$ using the largest singular value of the Gaussian's covariance matrix (largest scale $s_{g,i}$) to handle the faster shrinking of Gaussians in adaptive subdivision [S1]:
$$ \gamma_g = \min \left\{ 1, \alpha \max_i \{ s_{g,i} \} \right\} \gamma $$
where $\alpha = 0.01$ [S1]. This modulation applies to geometric parameters (centers, translations) [S1]. For other parameters (e.g., color, opacity), the standard base learning rate $\gamma$ is used unless specified otherwise [G].

**Step 3: Compute Effective Gradient**
The raw gradient $g_{\text{raw}}$ is divided by the visibility weight $\eta$ to form the effective gradient $g_i$ [S1]:
$$ g_i = \frac{g_{\text{raw}}}{\eta} $$
If $\eta$ is zero or near-zero, the gradient is treated as zero to avoid division by zero, effectively skipping the update for that primitive [G].

**Step 4: Update First and Second Moments**
Update the first moment estimate $m_i$ and second moment estimate $v_i$ using the weighted decay rates [S1]:
$$ m_i = (1 - (1 - \beta_1)\eta)m_{i-1} + (1 - \beta_1)\eta g_i $$
$$ v_i = (1 - (1 - \beta_2)\eta)v_{i-1} + (1 - \beta_2)\eta g_i^2 $$
where $\beta_1$ and $\beta_2$ are the decay rates for the first and second moments, typically $0.9$ and $0.999$ respectively [S1].

**Step 5: Update Bias Correction Accumulators**
Because the weighting factor $\eta$ varies per iteration and per parameter, the standard closed-form bias correction $(1-\beta^t)$ is invalid [S1]. Instead, accumulate the bias correction terms $b_i^m$ and $b_i^v$ [S1]:
$$ b_i^m = (1 - (1 - \beta_1)\eta) b_{i-1}^m + (1 - \beta_1)\eta $$
$$ b_i^v = (1 - (1 - \beta_2)\eta)b_{i-1}^v + (1 - \beta_2)\eta $$

**Step 6: Compute Bias-Corrected Moments**
$$ \hat{m}_i = \frac{m_i}{b_i^m} $$
$$ \hat{v}_i = \frac{v_i}{b_i^v} $$

**Step 7: Parameter Update**
Update the parameters using the weighted Adam update rule [S1]:
$$ \theta_i = \theta_{i-1} - \eta \frac{\beta_1 \hat{m}_i}{\beta_2 \hat{v}_i + \eta} $$
where the weight $\eta$ scales the step size based on visibility [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def weighted_adam_step(params, grads, moments, bias_accum, visibility_weights,
                       beta1=0.9, beta2=0.999, lr=0.001, alpha=0.01, eps=1e-8):
    """
    params: list of parameter tensors
    grads: list of raw gradient tensors
    moments: list of [m, v] tensor pairs
    bias_accum: list of [bm, bv] tensor pairs
    visibility_weights: list of scalar weights (eta) per parameter group or per element
    """
    for i, (param, grad, (m, v), (bm, bv), eta) in enumerate(zip(params, grads, moments, bias_accum, visibility_weights)):
        if eta <= 0:
            continue
        g_eff = grad / eta
        m_new = (1 - (1 - beta1) * eta) * m + (1 - beta1) * eta * g_eff
        v_new = (1 - (1 - beta2) * eta) * v + (1 - beta2) * eta * (g_eff ** 2)
        bm_new = (1 - (1 - beta1) * eta) * bm + (1 - beta1) * eta
        bv_new = (1 - (1 - beta2) * eta) * bv + (1 - beta2) * eta
        m_hat = m_new / bm_new
        v_hat = v_new / bv_new
        update = eta * (beta1 * m_hat / (beta2 * v_hat + eta))
        param = param - update
        moments[i] = (m_new, v_new)
        bias_accum[i] = (bm_new, bv_new)
```

**Edge Cases and Pitfalls:**
*   **Zero Visibility:** If a Gaussian is completely obscured ($\eta = 0$), the gradient division $g_{\text{raw}}/\eta$ is undefined. The update is skipped for that primitive [G].
*   **Keyframed Attributes:** For keyframed attributes, updates occur only if the attribute was used in the current training iteration [S1].
*   **Divergence:** Standard Adam diverges when primitives are obscured or have many keyframes because it updates all parameters regardless of visibility [S1]. Weighted Adam prevents this by scaling updates with $\eta$ [S1].

## Subtopics

### Resolution-Aware Adam
A modification to the texture parameter update rule that compensates for gradient dilution caused by dynamic texture upsampling, ensuring high-resolution textures converge at a sufficient rate [S2]. Unlike standard Adam which applies uniform updates, this method scales texture updates based on resolution to counteract the dilution effect of bilinear sampling during backpropagation [S2]. It is chosen when using dynamic texture upsampling in Gaussian Splatting [S2]. The effective update is computed as $\Delta \theta_i^{eff} = \lambda_i \Delta \theta_i^{Adam}$, where $\lambda_i = \text{clip}(\frac{A_i^\gamma}{A_0}, 1, \lambda_{max})$, with $A_i$ being the current texture area, $A_0=4$ the initial area, $\gamma=0.5$, and $\lambda_{max}=4$ [S2]. This scaling is applied only to the texture-map parameter group in a custom fused Adam optimizer, while geometric parameters use standard Adam updates [S2].

### Weight Updating for Camera Multiplex
A mechanism to update camera weights and velocities in memory banks to alleviate issues where bad cameras outperform good ones due to favorable sample distributions [S3]. It is used in neural rendering pipelines that multiplex camera inputs [S3]. The weights $W \in \mathbb{R}^{j \times 4}$ and velocities $V \in \mathbb{R}^{j \times 4}$ are updated using momentum $m=0.75$ and learning rate $s=0.3$ [S3]:
$$ W_j^* = \max(W_j + m V_j^* + g, 0) $$
$$ V_j^* = m V_j + g $$
$$ g = s(S_j - W_j) $$
where $S_j$ are the new weights from the current optimization step [S3].

## Operating characteristics
**Time and Memory Complexity:**
The method adds minimal computational overhead to the standard Adam optimizer, requiring only the computation of visibility weights (average transmittance) and the maintenance of additional bias accumulator tensors $b_i^m, b_i^v$ [S1]. The memory overhead is proportional to the number of parameters, as two additional tensors per parameter group are needed for the bias accumulators [S1].

**Measured Performance:**
Removing Weighted Adam causes a significant drop in quality metrics: PSNR drops from 25.95 to 20.42, SSIM from 0.848 to 0.551, and VMAF from 71.96 to 28.34 [S1]. This demonstrates its critical role in maintaining optimization stability for adaptive spatio-temporal 3D Gaussian Splatting [S1].

**Strengths and Limitations:**
*   **Strengths:** Prevents divergence in scenes with dynamic geometry, occlusion, and keyframing by ignoring irrelevant gradients [S1]. Allows for increased learning rates due to sparser but more consistent updates [S1].
*   **Limitations:** Requires accurate visibility estimation (average transmittance) for each Gaussian per iteration [S1]. The bias correction mechanism is more complex than standard Adam, requiring accumulation rather than closed-form calculation [S1].

**When to Use:**
Use Weighted Adam when training radiance fields with adaptive Gaussian subdivision (e.g., 3DGS variants with temporal densification) where primitives are frequently obscured or split, and standard Adam leads to divergence [S1].

## Background
Weighted Adam was introduced in the context of Adaptive Spatio-Temporal 3D Gaussian Splatting for Scenes with Oscillatory Motion [S1]. It was developed to address the failure of standard Adam in scenarios where the adaptive spatio-temporal subdivision makes the optimization dynamics different from original 3DGS, particularly when primitives are obscured or have many keyframes [S1]. Weighted Adam brings a significant improvement to the quality of results in these adaptive subdivision scenarios [S1].

## Sources
[S1] Adaptive Spatio‐Temporal 3D Gaussian Splatting for Scenes with Oscillatory Motion, https://doi.org/10.1111/cgf.70410, fetched 2026-10-26
[S2] LiteTex-GS: Fast and Lightweight Texturing for Gaussian Splatting, https://doi.org/10.1111/cgf.70637, fetched 2026-10-30
[S3] SAMURAI: Shape and Material from Unconstrained Real-World Arbitrary Image Collections, https://doi.org/10.52202/068431-1914, fetched 2026-10-29
