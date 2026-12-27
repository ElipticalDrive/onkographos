# RegNeRF

Also called: Regularized NeRF

## Overview
RegNeRF is a method for training Neural Radiance Fields (NeRF) from sparse input views by applying additional depth and color regularization constraints to unobserved viewpoints [S1, S2]. It addresses the divergent training behavior and geometric errors that occur when NeRF is trained with few input images [S2]. Unlike sibling methods that rely on pretrained image features or adversarial training, RegNeRF employs a normalizing flow model for color priors and a smoothness prior for geometry, achieving performance comparable to models that require scene-specific pretraining [S1].

## How it works
RegNeRF builds on the Mip-NeRF backbone [S1]. It operates within the differentiable volume rendering framework where gradients flow from the loss $\mathcal{L}$ back through the rendered color $\hat{\mathbf{C}}(\mathbf{r})$ and depth $\hat{\mathbf{D}}(\mathbf{r})$ to the network parameters $\theta$ [G]. The method introduces two primary regularization terms: a depth smoothness loss and a color negative log-likelihood loss, both computed on patches rendered from randomly sampled unobserved viewpoints [S1, S2]. It also employs a "sampled space annealing" technique to stabilize the initial training phase [S1].

### Inputs and Outputs
*   **Inputs:** A sparse set of $N$ input images with known camera poses $\{I_n, \mathbf{P}_n\}_{n=1}^N$. A Normalizing Flow model $\phi$ trained on a varied unposed dataset (e.g., JFT-300M) [S1].
*   **Outputs:** A trained NeRF model (density $\sigma$ and color $\mathbf{c}$ fields) capable of synthesizing novel views [S1].

### Data Structures
*   **NeRF Model:** Standard Mip-NeRF MLP architecture [S1].
*   **Normalizing Flow Model:** A bijection $\phi$ mapping image patches to a latent space, trained to fit a Gaussian distribution $p_z$ [S1].
*   **Patches:** Small square regions of size $S_{patch} \times S_{patch}$ rendered from depth and color maps of unobserved viewpoints [S1].

### Numbered Steps
1.  **Sampled Space Annealing (Initialization):** At the start of training, limit the range of sample points along rays to a small volume defined by the bounding box of all input images [S1]. This prevents divergent NeRF modes with high density at the ray origin [S1]. Gradually extend the sampling range to cover the full scene as training progresses [S1].
2.  **Render Unobserved Viewpoints:** Randomly sample camera poses for viewpoints that are not in the input set [S1]. Render depth maps $\hat{D}$ and color maps $\hat{C}$ for these viewpoints using the current NeRF model [S1, S2].
3.  **Render Patches:** Render patches of size $S_{patch} \times S_{patch}$ from the depth and color maps of the unobserved viewpoints [S1]. Let $r$ denote the center pixel of a patch [S1].
4.  **Compute Depth Smoothness Loss ($\mathcal{L}_{ds}$):** Calculate the smoothness of the expected depth within each patch [S1]. The loss encourages the world geometry to be piecewise smooth [S1].
    $$ \mathcal{L}_{ds} = \sum_{i,j} \sum_{r} \left( (d(r_{i,j}) - d(r_{i+1,j}))^2 + (d(r_{i,j}) - d(r_{i,j+1}))^2 \right) $$
    where $d(r_{i,j})$ is the expected depth of the ray through pixel $(i,j)$ of a patch from a randomly sampled unobserved viewpoint [S1].
5.  **Compute Color Regularization Loss ($\mathcal{L}_{NLL}$):** Use the Normalizing Flow model $\phi$ to estimate the likelihood of the rendered color patches [S1]. The model $\phi$ maps a patch $P_r$ (predicted RGB color patch with center pixel at $r$) to a vector in $\mathbb{R}^d$ where $d = S_{patch} \cdot S_{patch} \cdot 3$ [S1]. The loss is the negative log-likelihood under a Gaussian prior $p_z$ [S1]:
    $$ \mathcal{L}_{NLL} = - \sum_{r} \log p_z(\phi(P_r)) $$
    This regularizes the color of unobserved viewpoints to be consistent with natural image statistics [S2].
6.  **Optimize:** Minimize the total loss, which includes the standard photometric loss on observed views and the regularization losses $\mathcal{L}_{ds}$ and $\mathcal{L}_{NLL}$ on unobserved views [S1]. Gradients are backpropagated through the differentiable volume rendering process [G].

### Parameters
*   **Backbone:** Mip-NeRF [S1].
*   **Patch Size ($S_{patch}$):** Not given in the sources.
*   **Normalizing Flow Model:** RealNVP [S1].
*   **Training Dataset for Flow:** JFT-300M [S1].

### Edge Cases and Pitfalls
*   **Divergent Training:** Without sampled space annealing, NeRF may exhibit divergent behavior with high density at the ray origin during the initial training stages [S1].
*   **Sparse Views:** Standard NeRF training with sparse views leads to errors in estimated scene geometry and lower rendering quality [S2].

## Subtopics

### DiffNeRF
DiffNeRF is a regularization framework that uses differential geometry to improve robustness with sparse or inconsistent data [S1]. Unlike RegNeRF, which approximates gradients via finite differences on patch-based dataloaders, DiffNeRF uses automatic differentiation to compute depth gradients directly from the ray-based NeRF representation, allowing regularization of unseen views without specialized dataloader modifications [S1].

### [SS-NeRF](11958-ss-nerf.md)
SS-NeRF is a multi-task radiance field optimization method that simultaneously renders photorealistic images and predicts semantic and geometric properties. It distinguishes itself from RegNeRF by explicitly modeling direction-dependent and direction-independent position decoding to facilitate cross-task attention, enabling zero-shot segmentation and scene editing without requiring explicit 3D mesh supervision.

### Depth Regularization for Pose Estimation
This variant applies depth regularization on small patches rendered from cameras whose poses are jointly optimized with the 3D representation, supporting unposed input [S4]. It differs from RegNeRF, which uses ground-truth poses for observed views and samples patches from unobserved viewpoints [S4]. Omitting this depth regularization causes significant degradation in pose estimation accuracy, increasing mean relative rotation error from ~11.93° to ~29.21° across scenes [S4].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** RegNeRF outperforms models such as PixelNeRF, SRF, and MVSNeRF under sparse view conditions on DTU and LLFF datasets [S1]. It achieves performance comparable to models that require pretraining on DTU and fine-tuning per scene, while RegNeRF itself does not require pretraining [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Effective for sparse view synthesis; does not require pretraining; addresses geometric and color inconsistencies in unobserved views [S1, S2].
*   **Limitations:** Relies on the quality of the trained Normalizing Flow model; performance depends on the smoothness assumption of the scene geometry [S1][S3, unofficial].
*   **When to use/not:** Use when training NeRF with sparse input views to prevent geometric errors and divergent training behavior [S2]. Avoid when ground-truth poses are unavailable for all views, as the base method requires known poses for observed views [S4].

## Background
RegNeRF was proposed in December 2021 (published in CVPR 2022) by K. Gao et al. [S1]. It was developed to solve the problem of NeRF training with sparse input views, a limitation of the original NeRF method [S1]. The method builds on the Mip-NeRF backbone [S1]. It was tested on the DTU and LLFF datasets [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] A Brief Review on Differentiable Rendering: Recent Advances and Challenges, https://doi.org/10.3390/electronics13173546, fetched 2026-10-26
[S3] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
[S4] LU-NeRF: Scene and Pose Estimation by Synchronizing Local Unposed NeRFs, https://doi.org/10.1109/iccv51070.2023.01679, fetched 2026-10-26
