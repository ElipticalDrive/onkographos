# Training Objective for Fine Representation

Also called: Fine Representation Training Objective, Fine-stage Training Configuration

## Overview
This method defines the training loss configuration for the fine-stage representation in multi-stage radiance field reconstruction, such as Direct Voxel Grid Optimization [S2]. It sets itself apart from the coarse stage configuration by reusing the same loss types but applying a smaller weight to the regularization terms, which empirically leads to slightly better visual quality [S2].

## How it works
**Inputs and Outputs:** Not given in the sources.

**Data Structures:** Not given in the sources. The method specifies that the fine stage reuses the same training losses as the coarse stage [S2].

**Parameters:** The regularization weight for the fine stage is set smaller than the coarse stage weight [S2]. The exact numerical value is not given in the sources.

**Steps:** The procedure follows the coarse stage's loss computation pipeline, applying the reduced regularization weight during optimization [S2].

**Edge Cases and Pitfalls:** Not given in the sources.

## Subtopics

### [StyleGAN2-based Discriminator Integration](8938-stylegan2-based-discriminator-integration.md)
This method adapts a StyleGAN2 discriminator to evaluate NeRF-rendered images, configured for 64×64 RGB inputs. It sets itself apart from standard regression losses by adding perceptual adversarial constraints to the training objective. It should be chosen when perceptual fidelity and high-frequency detail are prioritized over raw pixel-wise metrics.

### [Test-Time Finetuning](12983-test-time-finetuning.md)
Test-Time Finetuning is a post-sampling optimization step that refines a sampled scene code by minimizing a combined loss of rendering fidelity and a diffusion prior, while keeping the model parameters frozen. It addresses the limitation where reconstruction guidance alone cannot strictly enforce rendering constraints towards faithful reconstruction. It sets itself apart from two-stage generative neural field methods by retaining the prior term during the optimization of the scene code, avoiding the biased and noisy scene codes that result from ignoring this term.

### Geometry-Aware Attention
A learnable module combining spatial (pixel) and geometric (camera) attention to regulate contributions from neighbours and reduce ghosting artifacts from remaining misalignments [S3]. It computes pixel attention weights $\psi_{pix}^{i} \in \mathbb{R}^{w \times h}$ using a module $\mathcal{A}_{pix}$ with two convolutional layers and sigmoid activation:
$$ \psi_{pix}^{i} = \mathcal{A}_{pix}(H^{f^{'}}_{i\rightarrow k}, I^{f}_{k}, D_{i\rightarrow k}, D_{k}) $$
where $H^{f^{'}}_{i\rightarrow k}$ are input features, $I^{f}_{k}$ is the novel view image, and $D_{i\rightarrow k}, D_{k}$ are depth maps [S3]. It computes camera attention weights $\psi_{cam}^{i} \in \mathbb{R}^1$ using a module $\mathcal{A}_{cam}$ with two fully connected layers and sigmoid activation:
$$ \psi_{cam}^{i} = \mathcal{A}_{cam}(\pi (R_{i}), \pi (R_{k}), \mathbf {t}_{i}, \mathbf {t}_{k}) $$
where $\pi(R)$ denotes Euler angles and $\mathbf{t}$ denotes camera positions [S3]. The final regulated features are:
$$ H^{f^{a}}_{i\rightarrow k} = \psi_{cam}^{i} \times \psi_{pix}^{i} \times H^{f^{'}}_{i\rightarrow k} $$
[S3].

### NeuRay Consistency Loss
A loss function enforcing consistency between hitting probabilities derived from the constructed radiance field and those decoded from the NeuRay visibility feature map [S4]. It samples points $p_i$ on a pseudo test ray and computes hitting probability $h_i$ from the radiance field [S4]. It decodes a distribution $t(z)$ from the NeuRay representation for the same ray and computes a new hitting probability $\tilde{h}_i = t(z_{i+1}) - t(z_i)$ [S4]. The consistency loss is the cross entropy between $\tilde{h}_i$ and $h_i$:
$$ \ell_{consist}=\frac {1}{K_t}\sum _{i=1}^{K_t} CE(\tilde{h}_i,h_i) $$
where $CE$ is the cross entropy loss function [S4].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Empirically, using smaller regularization weights in the fine stage leads to slightly better visual quality [S2].
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method originates from Direct Voxel Grid Optimization (DVG), which proposes a super-fast convergence approach for radiance field reconstruction by optimizing a voxel grid directly [S2]. The authors empirically found that applying the same regularization weights as the coarse stage to the fine stage hindered final visual quality, leading to the recommendation of smaller weights for the fine stage [S2].

## Sources
[S1] Direct Voxel Grid Optimization: Super-fast Convergence for Radiance Fields Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00538, fetched 2026-10-26
[S2] Direct Voxel Grid Optimization: Super-Fast Convergence ..., https://openaccess.thecvf.com/content/CVPR2022/papers/Sun_Direct_Voxel_Grid_Optimization_Super-Fast_Convergence_for_Radiance_Fields_Reconstruction_CVPR_2022_paper.pdf, fetched 2026-10-29
[S3] RoGUENeRF: A Robust Geometry-Consistent Universal Enhancer for NeRF, https://doi.org/10.1007/978-3-031-73254-6_4, fetched 2026-10-29
[S4] Neural Rays for Occlusion-aware Image-based Rendering, https://doi.org/10.1109/cvpr52688.2022.00767, fetched 2026-10-26
