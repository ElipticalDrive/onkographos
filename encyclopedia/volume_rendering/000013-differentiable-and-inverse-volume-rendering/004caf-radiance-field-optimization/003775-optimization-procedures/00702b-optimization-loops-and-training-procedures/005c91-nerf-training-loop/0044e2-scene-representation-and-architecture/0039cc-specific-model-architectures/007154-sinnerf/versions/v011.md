# SinNeRF

Also called: Sinusoidal NeRF

## Overview
SinNeRF reconstructs Neural Radiance Fields (NeRF) from a single input image, addressing the under-constrained nature of single-view 3D reconstruction [S1]. It distinguishes itself from single-view alternatives like [PixelNeRF](8661-pixelnerf.md) and [DietNeRF](8661-dietnerf.md) by integrating image warping for depth supervision, adversarial training for texture fidelity, and global perceptual features from a Vision Transformer (ViT) to constrain unobserved views [S1]. Unlike direct inverse optimization methods, it propagates pseudo-labels from limited data to guide the implicit inverse process [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A single reference image $I_{\text{ref}}$ with known camera intrinsics and pose [S1].
*   **Output:** A trained NeRF model ($F_\sigma, F_c$) capable of synthesizing novel views [S1].

**Data Structures:**
*   **NeRF Model:** Standard MLP architecture as defined in [Parent](8585-specific-model-architectures.md) [S4].
*   **Discriminator ($D$):** A CNN-based discriminator for patch-wise texture supervision [S1].
*   **Feature Extractor ($E$):** A pretrained Vision Transformer (ViT), specifically DINO-ViT [S4], used to extract global image features [S1].

**Numbered Steps:**
1.  **Reference Depth Generation:** Use the known camera intrinsics and pose of the reference image, along with image warping techniques, to generate a reference depth map $Z_{\text{ref}}$ for the unseen view [S1]. This serves as a geometric prior.
2.  **Patch Sampling:** During training, randomly sample two patches of rays: one from the reference view and one from a randomly sampled unseen view [S4].
    *   Patch sizes vary by dataset: $64 \times 64$ for NeRF Synthetic (Blender), $84 \times 63$ for LLFF, and $70 \times 56$ for DTU [S4].
    *   The stride for sampling patches starts at 6 and reduces by 2 every 10k iterations [S4].
3.  **Rendering:** Render the sampled patches using the current NeRF model to obtain predicted colors and depths [S1].
4.  **Feature Extraction:** Resize the rendered patches and the reference patches to $224 \times 224$ resolution to fit the DINO-ViT input [S4]. Extract global features from both the reference patch and the unseen patch using the pretrained ViT [S1].
5.  **Loss Computation:** Compute the total loss $\mathcal{L}$ as a weighted sum of:
    *   **Color Loss:** L2 loss between rendered and ground truth colors [S1].
    *   **Depth Loss:** Adversarial loss and perceptual loss using the generated depth map to constrain unobserved views [S3, unofficial].
    *   **Perceptual Loss:** L2 loss between the global features extracted from the reference patch and the unseen patch, enforcing a global structure prior [S1].
6.  **Optimization:** Update the NeRF MLPs and the Discriminator using the computed gradients [S4].

**Formulas:**
The total loss is:
$$
\mathcal{L} = \mathcal{L}_{\text{color}} + \lambda_1 \mathcal{L}_{\text{adv}} + \lambda_2 \mathcal{L}_{\text{perc}} + \lambda_3 \mathcal{L}_{\text{feat}}
$$
Where:
*   $\mathcal{L}_{\text{color}}$ is the pixel-wise color reconstruction loss [S1].
*   $\mathcal{L}_{\text{adv}}$ is the adversarial loss for depth consistency [S3, unofficial].
*   $\mathcal{L}_{\text{perc}}$ is the perceptual loss term [S3, unofficial].
*   $\mathcal{L}_{\text{feat}}$ is the L2 loss between ViT features of the reference and unseen patches [S1].
*   $\lambda_1, \lambda_2, \lambda_3$ are hyperparameters [S4]. Initially $\lambda_1=8, \lambda_2=0.1, \lambda_3=0$. $\lambda_2$ decreases linearly to 0, and $\lambda_3$ increases linearly to 0.1 during training [S4].

**Parameters:**
*   **Optimizer:** RAdam [S4].
*   **Learning Rate:** Initial $1e-3$ for MLPs, decayed by half every 10k iterations [S4].
*   **Discriminator LR:** 20% of the MLP's learning rate [S4].
*   **Input Resize:** $224 \times 224$ for ViT [S4].

**Edge Cases and Pitfalls:**
*   **Pseudo-label Confidence:** The method relies on pseudo-labels propagated from limited data [S2]. If the confidence of these pseudo-labels is not considered, geometric errors may be amplified in a self-reinforcing loop [S2].
*   **Local-Global Conflict:** The local nature of patch-based adversarial/perceptual losses may conflict with the global consistency required by the implicit NeRF representation, potentially slowing convergence [S2].

## Subtopics

### SinNeRF Implementation Configuration
This entry details the specific hyperparameters and hardware setup used in the original SinNeRF implementation [S4].
*   **Architecture:** Identical to the original NeRF paper [S4].
*   **Patch Sizes:** $64 \times 64$ (NeRF Synthetic), $84 \times 63$ (LLFF), $70 \times 56$ (DTU) [S4].
*   **Input Resize:** Rendered patches are resized to $224 \times 224$ for DINO-ViT [S4].
*   **Optimizer:** RAdam with initial LR $1e-3$, halved every 10k iterations [S4].
*   **Discriminator LR:** 20% of MLP LR [S4].
*   **Stride Schedule:** Starts at 6, reduces by 2 every 10k iterations [S4].
*   **Hardware:** NVIDIA RTX A6000 GPU [S4].

## Operating characteristics
*   **Time Complexity:** Training takes several hours per scene [S4].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Outperforms DS-NeRF, PixelNeRF, and DietNeRF on NeRF Synthetic, DTU, and LLFF Forward Facing datasets [S1].
*   **Strengths:** Effective at reconstructing complex scenes from a single image by leveraging multiple priors (depth, texture, global structure) [S1].
*   **Limitations:** Susceptible to geometric bias and error amplification due to reliance on pseudo-labels without confidence estimation [S2]. The local-global optimization conflict can slow convergence [S2].

## Background
SinNeRF was introduced in April 2022 [S1]. It was proposed to tackle the challenge of training Neural Radiance Fields on complex scenes from a single image, a problem where traditional NeRF optimization fails due to lack of multi-view constraints [S1]. The method builds upon the standard NeRF architecture [Parent] but augments the training loop with adversarial and perceptual losses derived from image warping and pretrained vision models [S1]. It is cited as a significant advancement in single-view 3D reconstruction, outperforming contemporaries like DS-NeRF and PixelNeRF [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Implicit vs. explicit a comparative survey on NeRF and 3DGS for large-scale aerial scene editing, https://link.springer.com/article/10.1007/s10791-026-10029-9, fetched 2026-10-26
[S3] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
[S4] SinNeRF: Training Neural Radiance Fields on Complex Scenes from a Single Image, https://doi.org/10.1007/978-3-031-20047-2_42, fetched 2026-10-26
