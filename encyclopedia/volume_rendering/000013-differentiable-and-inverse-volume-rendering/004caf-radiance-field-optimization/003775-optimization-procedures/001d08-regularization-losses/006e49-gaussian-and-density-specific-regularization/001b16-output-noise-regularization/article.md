# Output Noise Regularization

Also called: Density Noise Regularization, Gaussian Noise Regularization on Density, Training Regularization for Real Scenes

## Overview
Output Noise Regularization is a training-time technique that improves the visual quality of novel view synthesis in real-world scenes by injecting Gaussian noise into the predicted density ($\sigma$) values before they are processed by activation functions [S1][S2, unofficial]. It addresses the overfitting and noise artifacts common in neural radiance fields when trained on sparse or real-world image collections [S1]. Unlike sibling methods that impose spatial smoothness constraints on the field parameters or opacity values, this method perturbs the raw output of the network directly, acting as a stochastic regularizer that prevents the model from memorizing high-frequency noise in the input data [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
The method takes the raw output tensor from the neural network, typically containing RGB color and density (sigma) channels, and returns an updated tensor with noisy density values [S2, unofficial].

**Data Structures:**
The input `raw` is a tensor of shape `[batch_size, num_coarse_samples, 4]` (assuming 3 RGB channels + 1 density channel) with `float32` dtype [S2, unofficial]. The noise is generated with the same shape as the density channel `[batch_size, num_coarse_samples, 1]` [S2, unofficial].

**Parameters:**
*   `noise_std`: Standard deviation of the Gaussian noise. Default is `None` (disabled) [S2, unofficial].
*   `use_stratified_sampling`: Boolean flag. Noise is applied only if this is `True` [S2, unofficial].
*   Noise Distribution: Gaussian with mean 0 and variance 1 [S1].

**Steps:**
1.  Check if noise regularization is enabled: `noise_std` is not `None`, `noise_std > 0.0`, and `use_stratified_sampling` is `True` [S2, unofficial].
2.  If enabled, generate Gaussian noise with mean 0 and standard deviation `noise_std` [S1][S2, unofficial].
3.  Add the noise to the density channel of the raw output [S2, unofficial].
4.  Pass the noisy density through the ReLU activation function [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import jax.random as random
import jax.numpy as jnp

def apply_output_noise_regularization(raw, key, noise_std, use_stratified_sampling):
    """
    Applies Gaussian noise to the density (sigma) channel of the raw network output.
    
    Args:
        raw: jnp.ndarray, shape [batch_size, num_samples, 4] (RGB + Sigma).
        key: jax.random.PRNGKey.
        noise_std: float, standard deviation of the noise.
        use_stratified_sampling: bool, whether stratified sampling is active.
        
    Returns:
        raw: jnp.ndarray, updated raw tensor with noisy sigma.
        key: jax.random.PRNGKey, updated key.
    """
    if noise_std is None or noise_std <= 0.0 or not use_stratified_sampling:
        return raw, key

    # Split key for noise generation
    key, noise_key = random.split(key)

    # Generate noise matching the shape of the sigma channel (last channel)
    # raw[..., 3:4] selects the sigma channel
    noise = random.normal(noise_key, raw[..., 3:4].shape, dtype=raw.dtype) * noise_std

    # Concatenate original RGB channels with noisy sigma channel
    # raw[..., :3] are RGB, raw[..., 3:4] is original Sigma
    raw_noisy = jnp.concatenate([raw[..., :3], raw[..., 3:4] + noise], axis=-1)

    return raw_noisy, key
```

**Edge Cases and Pitfalls:**
*   **Activation Order:** Noise must be added to $\sigma$ *before* the ReLU activation [S1]. Adding it after ReLU would result in zero noise for negative density values, breaking the regularization effect [S1].
*   **Stratified Sampling:** In some implementations (e.g., Nerfies), noise is only applied during stratified sampling [S2, unofficial].
*   **Precision:** The noise is added in the same dtype as the raw output (typically `float32`) to maintain precision [S2, unofficial].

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
Evaluates model robustness by injecting Gaussian noise into predicted opacity values before sigmoid activation to prevent negative values, then measuring segmentation metric degradation [S3, unofficial]. Steps: 1. Take predicted opacity values. 2. Inject Gaussian noise with a specified scale parameter [S3, unofficial]. 3. Apply noise before the sigmoid activation to avoid negative opacity values [S3, unofficial]. 4. Evaluate segmentation performance (mIoU, mAcc) at varying noise scales [S3, unofficial]. At noise scale 0.25, mIoU drops from 50.75 to 50.13 and mAcc from 62.00 to 60.94 [S3, unofficial]. At scale 0.5, mIoU is 50.18 and mAcc is 60.88 [S3, unofficial]. Performance remains stable up to scale 0.5 [S3, unofficial]. At noise scale 1.0, mIoU drops to 47.13 and mAcc to 57.10 [S3, unofficial]. At scale 2.0, mIoU is 38.13 and mAcc is 44.11 [S3, unofficial]. At scale 4.0, mIoU collapses to 16.12 and mAcc to 32.19 [S3, unofficial].

### Ray Density Regularization
A regularization technique that imposes sparsity constraints on the entire scene space to reduce noise using a relaxed geometry proxy [S4]. Improves PSNR from 20.01 (Model-C) to 20.07 (AR-NeRF) on DTU 3-view [S4]. Outperforms Emptiness loss and ray density entropy loss [S4]. Emptiness loss fails because $w_i$ is a biased geometry proxy [S4]. Ray density entropy loss encourages unimodal distribution, which is not necessarily true [S4].

### Ray density entropy loss
A ray regularization technique that encourages a unimodal distribution for ray densities [S4]. Encourages unimodal distribution for ray densities, which is not necessarily true in practice [S4]. Achieves 19.94 PSNR on DTU 3-view, performing worse than Model-C (20.01) and AR-NeRF (20.07) [S4].

### Discrete Regularization
A regularization technique that adds Gaussian noise to sigma values to encourage discreteness in the rendered output [S5, unofficial]. If discrete_reg is True or training is active, generate Gaussian noise with mean 0 and variance 1 for each sigma value [S5, unofficial]. Free energy calculation with noise: $\text{free\_energy} = \text{ReLU}(\text{noise} + \sigma) \times \text{sampled\_dists}$ [S5, unofficial]. Scaled free energy: $\text{free\_energy} = \text{free\_energy} \times 7.0$ [S5, unofficial]. `discrete_regularization` is a boolean flag to enable adding Gaussian noise to sigma [S5, unofficial].

### Shadow Network Input Jitter
A technique to mitigate overfitting to training lightings by adding normal noise to environment coefficients [S6]. Formula: $S'(\{\mathbf {x}_i\}_{i=1}^{N_\mathrm {depth}}, \mathbf {L}) = S(\{\mathbf {x}_i\}_{i=1}^{N_\mathrm {depth}}, \mathbf {L} + \mathbf {\varepsilon })$, where $\mathbf {\varepsilon} \sim \mathcal {N}(0, 0.025\mathbf {I})$ [S6]. $\mathbf {\varepsilon} \sim \mathcal {N}(0, 0.025\mathbf {I})$ is the normal noise added to lighting coefficients [S6]. Interpreted as a locality condition: in similar lighting conditions, shadows should not be too different, allowing smoother transitions [S6].

### Density and Normal Regularization
Normal regularization term penalizes densities which decrease along the ray, encouraging concentrated modeling of the scene surface [S7]. Density regularization term is the mean absolute value of all features, encouraging a sparse density field [S7]. Formula: $L = (\hat{c} - c_{gt})^2 + \alpha \sum_{i=0}^{N-1} w_i \max(0, \mathbf{d} \cdot \mathbf{n}_i)^2 + \beta \frac{1}{|F|} \sum_{i=0}^{M-1} |\sigma_i|$. $\hat{c}$: rendered color. $c_{gt}$: ground truth color. $N$: number of samples in cast ray. $M$: number of features in density field. $\mathbf{d}$: ray direction. $\mathbf{n}_i$: predicted surface normal. $\sigma_i$: density feature. $|F|$: total number of features. $\alpha$: normal regularization weight. $\beta$: density regularization weight [S7]. Parameters: $\alpha = 0.3$, $\beta = 0.0004$ [S7].

## Operating characteristics
**Time and Memory Complexity:**
The method requires generating random noise (proportional to the number of samples) and adding it to the density channel, which is an $O(N)$ operation where $N$ is the number of samples per ray [S1][S2, unofficial].

**Measured Performance:**
*   **Visual Quality:** Slightly improves visual performance for rendering novel views in real scenes [S1].
*   **Metrics:** In the context of Nerfies, it is used alongside MSE, PSNR, and SSIM metrics, but specific quantitative improvements solely attributed to noise regularization are not isolated in the provided sources [S2, unofficial].

**Scaling:**
The method scales linearly with the number of samples and batch size [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Simple to implement; effective for real-world scenes with sparse or noisy input data; prevents overfitting to high-frequency noise [S1].
*   **Limitations:** Requires careful tuning of `noise_std` [S2, unofficial].

**When to use it and when not:**
Use it when training neural radiance fields on real-world scenes where overfitting to noise is a concern [S1].

## Background
**Origin:**
The method was introduced in the original NeRF paper by Mildenhall et al. [S1]. It was also adopted in the Nerfies project by Tancik et al. [S2, unofficial].

**History and Development:**
The technique was developed to address the issue of neural networks overfitting to the noise present in real-world image collections [S1]. By adding Gaussian noise to the density output, the network is forced to learn a smoother, more generalizable representation of the scene [S1].

**Where it is used:**
It is used in various neural radiance field implementations, including the original NeRF codebase and the Nerfies project [S1][S2, unofficial].

## Sources
[S1] NeRF: Representing scenes as neural radiance fields for view synthesis, http://www.matthewtancik.com/nerf, fetched 2026-10-27
[S2] google/nerfies, https://github.com/google/nerfies, fetched 2026-10-26 (unofficial)
[S3] Quantile Rendering: Efficiently Embedding High-dimensional Feature on 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2512.20927, fetched 2026-10-26 (unofficial)
[S4] Few-shot NeRF by Adaptive Rendering Loss Regularization, https://core.ac.uk/download/708671746.pdf, fetched 2026-10-30
[S5] facebookresearch/NSVF, https://github.com/facebookresearch/NSVF, fetched 2026-10-27 (unofficial)
[S6] NeRF for Outdoor Scene Relighting, https://doi.org/10.1007/978-3-031-19787-1_35, fetched 2026-10-26
[S7] Multiscale Tensor Decomposition and Rendering Equation Encoding for View Synthesis, https://doi.org/10.1109/CVPR52729.2023.00412, fetched 2026-10-27
