# Output Noise Regularization

Also called: Density Noise Regularization, Gaussian Noise Regularization on Density, Training Regularization for Real Scenes

## Overview
Output Noise Regularization is a training-time technique that improves the visual quality of novel view synthesis in real-world scenes by injecting Gaussian noise into the predicted density ($\sigma$) values [S1][S2, unofficial]. It acts as a stochastic regularizer on the scene representation during optimization [S1]. Unlike sibling methods that impose spatial smoothness constraints or structural priors, this method perturbs the raw network output directly before subsequent activation functions [S2, unofficial].

## How it works
The method modifies the forward pass of the neural network during training [S1][S2, unofficial]. It targets the density channel of the network's raw output, adding noise only when specific sampling strategies are active [S2, unofficial].

**Inputs and Outputs:**
*   **Input:** Raw network output tensor `raw` of shape `[batch_size, num_coarse_samples, 4]` (assuming RGB + Density layout) [S2, unofficial].
*   **Output:** Updated `raw` tensor with the same shape, where the density channel contains the noisy density values [S2, unofficial].

**Data Structures:**
*   `raw`: A floating-point tensor (typically `float32`) containing the predicted color (RGB) and density ($\sigma$) for each sample point along the ray [S2, unofficial].
*   `noise_std`: A scalar parameter controlling the magnitude of the injected noise [S2, unofficial].
*   `use_stratified_sampling`: A boolean flag indicating if stratified sampling is enabled [S2, unofficial].

**Parameters:**
*   `noise_std`: Standard deviation of the Gaussian noise. Default is `None` (disabled) [S2, unofficial].
*   Noise Distribution: The base noise is drawn from a Gaussian distribution with mean $0$ and variance $1$ [S1], then scaled by `noise_std` [S2, unofficial].

**Steps:**
1.  **Check Conditions:** Verify if noise regularization is enabled by checking `noise_std is not None`, `noise_std > 0.0`, and `use_stratified_sampling` [S2, unofficial].
2.  **Generate Noise:** Generate random Gaussian noise with shape matching the density channel of the raw output tensor [S2, unofficial].
3.  **Inject Noise:** Add the generated noise to the density channel of the raw output tensor [S2, unofficial].
4.  **Activation:** The network subsequently applies the ReLU activation to the noisy density values [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import jax.numpy as jnp
import jax.random as random

def output_noise_regularization(raw, key, noise_std, use_stratified_sampling):
    """
    Adds Gaussian noise to the density channel of the raw network output.
    
    Args:
        raw: jnp.ndarray, shape [batch_size, num_coarse_samples, 4] (RGB + Sigma)
        key: jax.random.PRNGKey, random key for noise generation
        noise_std: float, standard deviation of the noise. If None or <= 0, no noise is added.
        use_stratified_sampling: bool, flag to enable noise only during stratified sampling.
        
    Returns:
        noisy_raw: jnp.ndarray, same shape as raw
        new_key: jax.random.PRNGKey, updated random key
    """
    if noise_std is None or noise_std <= 0.0 or not use_stratified_sampling:
        return raw, key

    # Split key for noise generation
    key, noise_key = random.split(key)

    # Generate noise with shape matching the sigma channel
    # raw[..., 3:4] has shape [batch_size, num_coarse_samples, 1]
    noise = random.normal(noise_key, raw[..., 3:4].shape, dtype=raw.dtype) * noise_std

    # Concatenate original RGB channels with noisy sigma channel
    # raw[..., :3] are RGB, raw[..., 3:4] is sigma
    noisy_raw = jnp.concatenate([raw[..., :3], raw[..., 3:4] + noise], axis=-1)

    return noisy_raw, key
```

**Edge Cases and Pitfalls:**
*   **Activation Order:** Noise must be added *before* the ReLU activation to affect the pre-activation density value [S1].
*   **Sampling Strategy:** The regularization is applied only during stratified sampling [S2, unofficial].
*   **Precision:** Ensure the noise generation uses the same data type as the network output to avoid precision issues during concatenation [S2, unofficial].

## Subtopics

### [Denoising in Inverse Rendering](11121-denoising-in-inverse-rendering.md)
This method applies a learned denoiser to Monte Carlo renders in inverse rendering pipelines to reduce variance. Unlike sibling methods that impose spatial constraints on radiance field parameters, it operates directly on pixel-space images. However, directly denoising the primal rendered image introduces bias that impedes gradient-based optimization, whereas applying the denoiser to a control variate estimator progressively reduces bias and improves reconstruction quality.

### [Smoothness Priors](11408-smoothness-priors.md)
Smoothness priors are regularization terms applied during training and inference to reduce surface noise and improve geometric smoothness in neural radiance fields and implicit surface representations.

### [Background Regularization](13413-background-regularization.md)
Background Regularization is a regularization technique that reduces background artifacts in object-centric scenes by sampling rays from pixels outside the input image space and constraining their rendered color to a constant background color. It addresses the issue where training rays are confined to the input image bounds ($p_x \in [0, H], p_y \in [0, W]$), causing extrapolated areas to exhibit apparent artifacts.

### [Complexity Dropout](16025-complexity-dropout.md)
Complexity Dropout is a training regularization technique that probabilistically excludes the complexity term from the importance score calculation during densification. It solves the problem of densification repeatedly targeting the same high-complexity regions, which prevents opacity sampling from covering remaining areas and leads to suboptimal reconstruction. It interpolates between always-applying the complexity term ($\delta=0$) and pure opacity sampling ($\delta=1$) via a single dropout rate parameter.

### Gaussian Opacity Perturbation
This variant evaluates model robustness by injecting Gaussian noise into predicted opacity values before sigmoid activation to prevent negative values, then measuring segmentation metric degradation [S3, unofficial]. At noise scale 0.25, mIoU drops from 50.75 to 50.13 and mAcc from 62.00 to 60.94 [S3, unofficial]. At scale 0.5, mIoU is 50.18 and mAcc is 60.88 [S3, unofficial]. Performance remains stable up to scale 0.5 [S3, unofficial]. At noise scale 1.0, mIoU drops to 47.13 and mAcc to 57.10 [S3, unofficial]. At scale 2.0, mIoU is 38.13 and mAcc is 44.11 [S3, unofficial]. At scale 4.0, mIoU collapses to 16.12 and mAcc to 32.19 [S3, unofficial].

### Ray Density Regularization
A regularization technique that imposes sparsity constraints on the entire scene space to reduce noise using a relaxed geometry proxy [S4]. It improves PSNR from 20.01 (Model-C) to 20.07 (AR-NeRF) on DTU 3-view [S4]. It outperforms Emptiness loss and ray density entropy loss [S4]. Emptiness loss fails because $w_i$ is a biased geometry proxy [S4]. Ray density entropy loss encourages unimodal distribution, which is not necessarily true [S4].

### Ray density entropy loss
A ray regularization technique that encourages a unimodal distribution for ray densities [S4]. It achieves 19.94 PSNR on DTU 3-view, performing worse than Model-C (20.01) and AR-NeRF (20.07) [S4]. It encourages unimodal distribution for ray densities, which is not necessarily true in practice [S4].

### Discrete Regularization
A regularization technique that adds Gaussian noise to sigma values to encourage discreteness in the rendered output [S5, unofficial]. If discrete_reg is True or training is active, generate Gaussian noise with mean 0 and variance 1 for each sigma value [S5, unofficial]. Free energy calculation with noise: $\text{free\_energy} = \text{ReLU}(\text{noise} + \sigma) \times \text{sampled\_dists}$ [S5, unofficial]. Scaled free energy: $\text{free\_energy} = \text{free\_energy} \times 7.0$ [S5, unofficial].

### Shadow Network Input Jitter
A technique to mitigate overfitting to training lightings by adding normal noise to environment coefficients [S6]. $S'(\{\mathbf {x}_i\}_{i=1}^{N_\mathrm {depth}}, \mathbf {L}) = S(\{\mathbf {x}_i\}_{i=1}^{N_\mathrm {depth}}, \mathbf {L} + \mathbf {\varepsilon })$, where $\mathbf {\varepsilon} \sim \mathcal {N}(0, 0.025\mathbf {I})$ [S6]. Interpreted as a locality condition: in similar lighting conditions, shadows should not be too different, allowing smoother transitions [S6].

### Density and Normal Regularization
Normal regularization term penalizes densities which decrease along the ray, encouraging concentrated modeling of the scene surface [S7]. Density regularization term is the mean absolute value of all features, encouraging a sparse density field [S7]. $L = (\hat{c} - c_{gt})^2 + \alpha \sum_{i=0}^{N-1} w_i \max(0, \mathbf{d} \cdot \mathbf{n}_i)^2 + \beta \frac{1}{|F|} \sum_{i=0}^{M-1} |\sigma_i|$ [S7]. $\alpha$: 0.3. $\beta$: 0.0004 [S7].

## Operating characteristics
*   **Performance:** Slightly improves visual performance for rendering novel views in real scenes [S1].
*   **Strengths:** Simple to implement, effective for real-world data, and stabilizes training by preventing overfitting to noisy observations [S1][S2, unofficial].
*   **When to use:** Recommended for training on real-world scene data where noise and artifacts are prevalent [S1].
*   **Time Complexity:** Not given in the sources.

## Background
The method was introduced to handle the challenges of real-world scene data, where traditional neural radiance field models tend to overfit [S1]. It is applied during optimization for real scene data [S1].

## Sources
[S1] NeRF: Representing scenes as neural radiance fields for view synthesis, http://www.matthewtancik.com/nerf, fetched 2026-10-27
[S2] google/nerfies, https://github.com/google/nerfies, fetched 2026-10-26 (unofficial)
[S3] Quantile Rendering: Efficiently Embedding High-dimensional Feature on 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2512.20927, fetched 2026-10-26 (unofficial)
[S4] Few-shot NeRF by Adaptive Rendering Loss Regularization, https://core.ac.uk/download/708671746.pdf, fetched 2026-10-30
[S5] facebookresearch/NSVF, https://github.com/facebookresearch/NSVF, fetched 2026-10-27 (unofficial)
[S6] NeRF for Outdoor Scene Relighting, https://doi.org/10.1007/978-3-031-19787-1_35, fetched 2026-10-26
[S7] Multiscale Tensor Decomposition and Rendering Equation Encoding for View Synthesis, https://doi.org/10.1109/CVPR52729.2023.00412, fetched 2026-10-27
