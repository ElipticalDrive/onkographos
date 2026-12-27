# GRay Optimization Settings

Also called: GRayLQ, GRayHQ, GRay Configuration

## Overview
GRay Optimization Settings define the hyperparameter configurations for training 3D Gaussian primitives using the GRay ray-tracing renderer [S1]. Unlike standard 3D Gaussian Splatting (3DGS) or 3D Gaussian Ray Tracing (3DGRT), these settings explicitly disable opacity resets and size-based pruning, relying instead on opacity thresholds and accumulated significance metrics to manage the primitive count [S1]. The method provides two distinct presets: GRayLQ for maximum training speed and frame rate, and GRayHQ for higher reconstruction fidelity [S1].

## How it works
**Inputs and Outputs:**
*   Input: Set of Gaussians $\mathcal{G} = \{g_1, \dots, g_N\}$ with parameters $\{\mathbf{p}_i, \mathbf{s}_i, \mathbf{q}_i, \alpha_i, \mathbf{c}_i\}$ representing position, scale, rotation, opacity, and spherical harmonic coefficients [G].
*   Input: Configuration preset (LQ or HQ) [S1].
*   Output: Optimized set of Gaussians $\mathcal{G}'$ with updated parameters and reduced count [S1].

**Data Structures:**
*   Gaussian attributes stored in contiguous arrays to support efficient ray traversal [G].
*   Per-Gaussian accumulators for opacity $\alpha_i$ and pruning metric $\mu_i$ (significance/weight) [G].

**Numbered Steps:**
1.  **Initialization:** Generate initial Gaussians. Apply initialization binning if enabled; a threshold of $\alpha_{\bin} = 0.04$ removes over 15% of initial Gaussians with minimal quality loss [S1].
2.  **Training Loop:** For each iteration, render the image via ray tracing, compute the reconstruction loss, backpropagate gradients, and update Gaussian parameters using the Adam optimizer [G].
3.  **Pruning:** Periodically evaluate each Gaussian; if $\alpha_i < \alpha_{\min}$ or $\mu_i < \mu_{\prune}$, mark the Gaussian for removal and compact the memory buffers to maintain contiguous access [S1].
4.  **Special Rules:** Do not apply opacity resets to pruned or failed Gaussians [S1]. Do not prune Gaussians based on their spatial extent or scale [S1].
5.  **Preset-Specific Adjustments:** Apply scale decay $\mathbf{s}_i \leftarrow \mathbf{s}_i \times \eta_{\decay}$ only if the preset enables it [S1]. Apply SH stepping laziness by freezing spherical harmonic coefficient updates when $\alpha_i < \alpha_{\lazy}$ [S1].

**Formulas:**
*   Scale decay update: $\mathbf{s}_i \leftarrow \mathbf{s}_i \times \eta_{\decay}$ [S1].
*   Pruning condition: Remove $g_i$ if $\alpha_i < \alpha_{\min} \lor \mu_i < \mu_{\prune}$ [S1].
*   SH laziness condition: Freeze $\mathbf{c}_i$ updates if $\alpha_i < \alpha_{\lazy}$ [S1].

**Parameters:**
*   $\alpha_{\min}$: Minimum opacity threshold for pruning [S1].
*   $\alpha_{\expo}$: Generalized exponent for opacity blending or metric calculation [S1].
*   $\mu_{\prune}$: Pruning threshold based on accumulated significance [S1].
*   $\eta_{\decay}$: Scale decay factor [S1].
*   $\alpha_{\lazy}$: SH stepping laziness threshold [S1].
*   $\tau_{\min}$: Ray marching step size threshold used in DHT variants [S1].
*   $\alpha_{\bin}$: Binning threshold for initialization [S1].

**Edge Cases and Pitfalls:**
*   **DHT Truncation:** Disabling the Dynamic Hashing Table (DHT) with high $\tau_{\min}$ causes rapid quality deterioration or convergence failure due to rapid Gaussian expansion [S1]. For example, $\tau_{\min}=0.03$ drops PSNR to 24.54 and LPIPS to 0.284, while $\tau_{\min}=0.04$ may cause complete failure to converge [S1].
*   **Binning Sensitivity:** Aggressive binning thresholds remove initial primitives but must be balanced to avoid quality loss; $\alpha_{\bin} = 0.04$ is empirically safe [S1].

## Subtopics

### GRayLQ Preset
A configuration optimized for speed. It uses aggressive pruning ($\alpha_{\min}=0.02$, $\mu_{\prune}=5\times10^{-7}$) and enables scale decay ($\eta_{\decay}=0.9998$) [S1]. It runs for 7500 iterations at half resolution [S1]. Results: PSNR 26.23, SSIM 0.839, LPIPS 0.191, Init Time 01:58, Opt Time 00:46, FPS 1051, Init #G 3.27M, Final #G 0.48M [S1].

### GRayHQ Preset
A configuration optimized for quality. It uses conservative pruning ($\alpha_{\min}=0.001$, $\mu_{\prune}=10^{-9}$), disables scale decay and binning, and uses $\alpha_{\expo}=1$ [S1]. It runs longer at half resolution (exact iteration count not given in the sources) [S1]. Results: PSNR 27.41, SSIM 0.847, LPIPS 0.154, Init Time 01:58, Opt Time 36:11, FPS 55, Init #G 3.97M, Final #G 3.79M [S1].

## Operating characteristics
*   **Speed:** GRayLQ trains in under a minute and achieves >1000 FPS at half resolution, more than doubling 3DGS's frame rate [S1]. GRayHQ takes ~36 minutes for optimization but achieves higher quality [S1].
*   **Quality:** GRayHQ approaches 3DGS-DI quality (PSNR 27.41) but does not fully reach it [S1]. GRayLQ has lower quality (PSNR 26.23) [S1].
*   **Memory:** GRayLQ reduces the final Gaussian count to 0.48M from 3.27M [S1]. GRayHQ retains 3.79M from 3.97M [S1].
*   **Limitations:** Disabling DHT with high truncation thresholds leads to convergence failure or severe quality drops [S1]. Benchmarks are conducted at half resolution, which may limit direct comparison to full-resolution methods [S1].

## Background
GRay is a ray-tracing based renderer for 3D Gaussians, introduced in the paper "GRay: Ray Tracing 3D Gaussians Near the Speed of Splats" [S1]. The optimization settings were developed to balance the trade-off between training speed and reconstruction quality, specifically addressing the inefficiencies of opacity resets and size-based pruning found in 3DGS [S1].

## Sources
[S1] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
