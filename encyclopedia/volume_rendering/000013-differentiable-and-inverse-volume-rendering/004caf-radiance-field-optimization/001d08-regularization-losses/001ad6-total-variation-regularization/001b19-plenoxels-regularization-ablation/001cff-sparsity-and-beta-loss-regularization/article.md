# Sparsity and Beta Loss Regularization

Also called: Additional Regularization for Real Scenes, Beta Loss, Plenoxel Cauchy Loss, Plenoxel Sparsity and Beta Regularization

## Overview
This method applies scene-specific regularization terms to the radiance field optimization to enforce sparsity and improve foreground-background separation [S1]. It complements the base Total Variation (TV) regularization by adding a sparsity prior for forward-facing and 360° scenes, and a beta distribution regularizer for 360° scenes [S1]. Unlike TV which enforces spatial smoothness, these terms directly penalize non-empty voxels and ambiguous transmittance values to reduce memory usage and artifacts [S1]. It is used alongside [Plenoxel Optimization with TV Regularization](1132-plenoxel-optimization-with-tv-regularization.md), [Static-Dynamic Factorization Regularization](14960-static-dynamic-factorization-regularization.md), and [Sparsity Regularization](21685-sparsity-regularization.md).

## How it works
**Inputs and Outputs:**
*   **Inputs:** Training rays $\mathbf{r}$, samples along rays, opacity/density values $\sigma$, accumulated foreground transmittance $T_{FG}$, and hyperparameters $\lambda_s$ (sparsity weight) and $\lambda_\beta$ (beta loss weight) [S1][S2, unofficial].
*   **Outputs:** Scalar loss values $\mathcal{L}_s$ and $\mathcal{L}_\beta$ added to the total optimization loss [S1].

**Data Structures:**
*   **Samples:** Each sample $k$ on ray $i$ has an associated opacity/density $\sigma(\mathbf{r}_i(t_k))$ [S1][S2, unofficial].
*   **Rays:** Each training ray $\mathbf{r}$ has an accumulated foreground transmittance $T_{FG}(\mathbf{r}) \in [0, 1]$ [S1][S2, unofficial].

**Formulas:**

1.  **Sparsity Loss ($\mathcal{L}_s$):**
    Applied to forward-facing and 360° scenes [S1]. It uses a Cauchy-like loss function to encourage voxels to be empty (zero opacity/density) [S1].
    $$ \mathcal{L}_s = \lambda_s \sum_{i,k} \log \left( 1 + 2\sigma(\mathbf{r}_i(t_k))^2 \right) $$
    Where:
    *   $\lambda_s$: Sparsity loss weight [S2, unofficial].
    *   $i$: Index of the training ray.
    *   $k$: Index of the sample along the ray.
    *   $\sigma(\mathbf{r}_i(t_k))$: Opacity of sample $k$ along ray $i$ [S1]. Source [S2, unofficial] refers to this quantity as density instead [S2, unofficial].

2.  **Beta Loss ($\mathcal{L}_\beta$):**
    Applied exclusively to 360° scenes [S1]. It encourages the accumulated foreground transmittance to be either 0 (fully transparent) or 1 (fully opaque), promoting clear foreground-background decomposition [S1].
    $$ \mathcal{L}_\beta = \lambda_\beta \sum_{\mathbf{r}} \left( \log(T_{FG}(\mathbf{r})) + \log(1 - T_{FG}(\mathbf{r})) \right) $$
    Where:
    *   $\lambda_\beta$: Beta loss weight [S2, unofficial].
    *   $\mathbf{r}$: A training ray.
    *   $T_{FG}(\mathbf{r})$: Accumulated foreground transmittance of ray $\mathbf{r}$, bounded between 0 and 1 [S1][S2, unofficial].

**Steps:**
1.  **Determine Scene Type:** Identify if the current scene is forward-facing or 360° [S1].
2.  **Evaluate Sparsity Loss (if applicable):**
    *   For each minibatch, iterate over all active rays $i$ and all samples $k$ on those rays [S1].
    *   Retrieve $\sigma(\mathbf{r}_i(t_k))$ for each sample [S1].
    *   Compute $\log(1 + 2\sigma(\mathbf{r}_i(t_k))^2)$ [S1].
    *   Sum these values and multiply by $\lambda_s$ to get $\mathcal{L}_s$ [S1].
3.  **Evaluate Beta Loss (if 360°):**
    *   For each training ray $\mathbf{r}$ in the minibatch, retrieve $T_{FG}(\mathbf{r})$ [S1].
    *   Compute $\log(T_{FG}(\mathbf{r})) + \log(1 - T_{FG}(\mathbf{r}))$ [S1].
    *   Sum these values and multiply by $\lambda_\beta$ to get $\mathcal{L}_\beta$ [S1].
4.  **Accumulate Loss:** Add $\mathcal{L}_s$ and $\mathcal{L}_\beta$ to the total loss function $\mathcal{L}$ before backpropagation [S1].

**Parameters:**
*   $\lambda_s$: Weight for sparsity loss. Used on real forward-facing and 360° scenes [S2, unofficial]. Value not explicitly given in the sources [G].
*   $\lambda_\beta$: Weight for beta loss. Used on real 360° scenes [S2, unofficial]. Value not explicitly given in the sources [G].

**Edge Cases and Pitfalls:**
*   **Log of Zero:** The beta loss involves $\log(T_{FG})$ and $\log(1 - T_{FG})$ [S1]. If $T_{FG}$ is exactly 0 or 1, the log is undefined [G]. In practice, numerical stability requires clamping $T_{FG}$ to a small $\epsilon$ away from 0 and 1, or relying on the optimizer's behavior if values never hit exact bounds [G]. The sources do not specify a clamping value [G].
*   **Opacity vs Density:** Source [S1] defines $\sigma$ as opacity, while [S2, unofficial] defines it as density [S1][S2, unofficial].
*   **Scene Type Specificity:** Beta loss is only applied to 360° scenes [S1]. Sparsity loss is applied to both forward-facing and 360° scenes [S1]. Applying beta loss to forward-facing scenes is not described [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Reduces memory footprint by encouraging empty voxels [S1]. Improves visual quality in 360° scenes by separating foreground and background [S1].
*   **Limitations:** Requires careful tuning of $\lambda_s$ and $\lambda_\beta$ [G].

## Background
This regularization strategy was introduced in the Plenoxels paper (Fridovich-Keil et al., CVPR 2022) [S1][S2, unofficial]. The sparsity prior is based on the Cauchy loss from SNeRG [S1]. The beta distribution regularizer follows Neural Volumes [S1]. It is part of the Plenoxels optimization procedure to handle real-world scenes efficiently [S1].

## Sources
[S1] Plenoxels: Radiance Fields without Neural Networks, https://doi.org/10.1109/cvpr52688.2022.00542, fetched 2026-10-26
[S2] CVPR 2022 Open Access Repository, https://openaccess.thecvf.com/content/CVPR2022/html/Fridovich-Keil_Plenoxels_Radiance_Fields_Without_Neural_Networks_CVPR_2022_paper.html, fetched 2026-10-27 (unofficial)
