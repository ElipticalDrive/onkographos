# GRay Optimization Settings


## Overview
GRay Optimization Settings define the hyperparameter configurations for the GRay method, a ray-tracing-based training approach for 3D Gaussian Splatting that prioritizes rendering speed and training efficiency over the standard splatting rasterizer [S1]. Unlike standard 3D Gaussian Splatting (3DGS) and its ray-tracing variant 3DGRT, GRay explicitly avoids opacity resets and size-based pruning [S1]. It offers a spectrum of presets ranging from high-speed low-quality (GRayLQ) to high-quality high-speed (GRayHQ), enabling trade-offs between training time, final frame rate, and reconstruction fidelity [S1].

## How it works
The optimization process manages the lifecycle of 3D Gaussians through specific parameter thresholds that control pruning, scale decay, and spherical harmonic (SH) updates [S1]. The method operates on a per-Gaussian basis to determine survival and update frequency [G].

**Inputs and Outputs:**
*   **Input:** Current set of 3D Gaussians (position, covariance, opacity, SH coefficients), camera poses, and target images [G].
*   **Output:** Pruned set of Gaussians with updated parameters after training iterations [G].

**Data Structures:**
The Gaussian attributes are stored in contiguous arrays [G]. Key fields include:
*   `opacity`: Scalar value $\alpha_k \in [0, 1]$ [G].
*   `scale`: Vector representing the Gaussian's spatial extent [G].
*   `pruning_metric`: Accumulated significance metric for the Gaussian [G].
*   `sh_coeffs`: Spherical harmonic coefficients [G].

**Pruning and Sparsification Logic:**
GRay determines which Gaussians to remove based on opacity and a pruning threshold, avoiding size-based checks used in 3DGS [S1].

1.  **Opacity Thresholding:** Gaussians with opacity below a minimum threshold $\alpha_{\min}$ are candidates for removal [S1]. The contribution of a Gaussian to the pruning score is weighted by a generalized exponent $\alpha_{\text{expo}}$ [S1].
2.  **Pruning Thresholding:** A pruning threshold $\mu_{\text{prune}}$ is applied to the Gaussian's significance metric [S1]. Gaussians falling below this threshold are considered insignificant and are pruned [S1].
3.  **Scale Decay:** A scale decay factor $\eta_{\text{decay}}$ may be applied to the scale parameters during optimization to control growth [S1].
4.  **SH Stepping Laziness:** Spherical harmonic coefficients are updated using a laziness mechanism governed by $\alpha_{\text{lazy}}$ [S1].

**Parameters and Typical Values:**
The specific values depend on the chosen preset (see Subtopics) [S1]. Common parameters include:
*   $\alpha_{\min}$: Minimum opacity for survival [S1].
*   $\alpha_{\text{expo}}$: Exponent for opacity weighting in pruning scores [S1].
*   $\mu_{\text{prune}}$: Significance threshold for pruning [S1].
*   $\eta_{\text{decay}}$: Scale decay factor per iteration [S1].
*   $\alpha_{\text{lazy}}$: Threshold for SH stepping laziness [S1].

**Pseudocode:**
The following pseudocode outlines the per-iteration update and pruning logic for a single Gaussian $k$ [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_and_prune_gaussian(gaussian, pruning_metric, iteration,
                              alpha_min, alpha_expo, mu_prune,
                              alpha_lazy, eta_decay):
    # 1. Update Spherical Harmonics based on laziness threshold
    if gaussian.opacity >= alpha_lazy:
        # Apply SH coefficient update via optimizer [G]

    # 2. Apply Scale Decay
    gaussian.scale = gaussian.scale * eta_decay

    # 3. Check for Pruning
    weighted_score = (gaussian.opacity ** alpha_expo) * pruning_metric

    if gaussian.opacity < alpha_min or weighted_score < mu_prune:
        return False  # Gaussian is pruned
    return True  # Gaussian survives
```

**Edge Cases and Pitfalls:**
*   **DHT Truncation:** Disabling the Differentiable Hashing Table (DHT) or using high opacity thresholds without DHT can lead to catastrophic quality drops (e.g., PSNR < 25) and failure to converge due to rapid Gaussian expansion [S1].
*   **Initialization Binning:** Disabling initialization binning increases the initial Gaussian count significantly (e.g., from 3.27M to 3.97M) with minimal quality gain, increasing memory usage [S1].
*   **Resolution:** Experiments are often conducted at half resolution to manage memory, which may affect the absolute values of metrics like PSNR and FPS [S1].

## Subtopics

### GRayLQ Preset
A low-quality, high-speed configuration designed for rapid training and high frame rates [S1]. It uses aggressive pruning and decay settings [S1].
*   **Parameters:** $\alpha_{\min}=0.02$, $\alpha_{\text{expo}}=3$, $\mu_{\text{prune}}=5\times10^{-7}$, $\eta_{\text{decay}}=0.9998$, $\alpha_{\text{lazy}}=12$, total iterations=7500 [S1].
*   **Characteristics:** Trains in under a minute, more than doubles 3DGS frame rate, but with lower reconstruction quality (PSNR 26.23, LPIPS 0.191) [S1]. Final Gaussian count is reduced to 0.48M from 3.27M [S1].

### GRayHQ Preset
A high-quality configuration that balances speed and fidelity, approaching 3DGS-DI quality [S1].
*   **Parameters:** $\alpha_{\min}=0.001$, $\alpha_{\text{expo}}=1$, $\tau_{\min}=0.001$, $\mu_{\text{prune}}=10^{-9}$, scale decay disabled, initialization binning disabled [S1].
*   **Characteristics:** Improves quality over GRayLQ (PSNR 27.41, LPIPS 0.154) but requires significantly longer training time (36:11 vs 00:46) and maintains a high Gaussian count (3.79M final) [S1]. Frame rate is lower (55 FPS) compared to GRayLQ [S1].

### GRay NoBinning
A variant that disables initialization binning to test the impact on Gaussian count and quality [S1].
*   **Characteristics:** Results in a higher initial Gaussian count (3.97M vs 3.27M) with negligible change in PSNR (26.49 vs 26.47) and LPIPS (0.234 vs 0.236) [S1].

### GRay NoDHT
A variant that disables the Differentiable Hashing Table (DHT) to assess its impact on stability and quality [S1].
*   **Characteristics:** Without DHT, increasing $\alpha_{\min}$ leads to rapid quality deterioration and potential convergence failure due to Gaussian expansion [S1]. For example, $\alpha_{\min}=0.03$ results in PSNR 24.54 and LPIPS 0.284 [S1].

## Operating characteristics
*   **Training Time:** GRayLQ trains in under a minute, significantly faster than standard 3DGS [S1]. GRayHQ takes approximately 36 minutes at half resolution [S1].
*   **Rendering Speed:** GRayLQ achieves over 1000 FPS at half resolution, more than doubling 3DGS's frame rate [S1]. GRayHQ achieves 55 FPS [S1].
*   **Memory Usage:** GRayLQ reduces the final Gaussian count to 0.48M, while GRayHQ retains 3.79M, impacting memory footprint [S1].
*   **Quality:** GRayHQ achieves PSNR 27.41 and SSIM 0.847, approaching 3DGS-DI but not exceeding it [S1]. GRayLQ sacrifices quality for speed (PSNR 26.23) [S1].
*   **Limitations:** Performance is sensitive to DHT configuration and opacity thresholds [S1]. High thresholds without DHT cause instability [S1]. Experiments are primarily reported at half resolution, so full-resolution metrics may vary [S1].

## Background
GRay is introduced in the paper "GRay: Ray Tracing 3D Gaussians Near the Speed of Splats" [S1]. It represents a shift from splatting-based rasterization to ray tracing for 3D Gaussian Splatting training, aiming to combine the visual quality of ray tracing with the speed of splatting [S1]. The method distinguishes itself by rejecting opacity resets and size-based pruning common in 3DGS and 3DGRT, focusing instead on opacity and gradient-based management [S1].

## Sources
[S1] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
