# CLIP-NeRF

Also called: CLIP-based shape and appearance mapper, CLIPNeRF

## Overview
CLIP-NeRF is a neural radiance field method that enables text- or image-driven editing of 3D scenes by extracting latent space displacements from user input via the CLIP model [S1]. It builds on [Specific Model Architectures](8585-specific-model-architectures.md) by introducing a disentangled conditional architecture with separate shape and appearance latent codes, allowing independent manipulation of geometry and texture [S4, S5]. Unlike Edit-NeRF, which requires per-edit optimization of latent codes, CLIP-NeRF uses learned mapper networks to project CLIP features directly into the latent space, achieving a speed-up of ~8–60x [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF representation (density $\sigma$ and color $\mathbf{c}$ networks), a user prompt (text string or reference image), and camera poses for rendering [S1].
*   **Output:** A modified NeRF representation that reflects the semantic changes described by the prompt [S1].

**Data Structures:**
1.  **Conditional NeRF:** Extends the standard MLPs with two latent codes: shape code $\mathbf{z}_s$ modulating geometry/density, and appearance code $\mathbf{z}_a$ modulating color/appearance [S1, S4].
2.  **Mapper Networks:** Two neural networks ($M_s$ and $M_a$) that map CLIP embeddings to latent displacements $\Delta \mathbf{z}_s$ and $\Delta \mathbf{z}_a$ [S1, S4].
3.  **Deformation Network:** An instance-specific network that applies spatial deformations based on $\Delta \mathbf{z}_s$ [S1, S5].

**Algorithm Steps:**
1.  **Encode Input:** Extract CLIP embeddings from the user's text or image input [S1, S4].
2.  **Map to Latent Displacements:** Pass the CLIP embeddings through the shape mapper $M_s$ and appearance mapper $M_a$ to obtain displacements $\Delta \mathbf{z}_s$ and $\Delta \mathbf{z}_a$ [S1, S4].
3.  **Apply Deformation (Shape):** For a ray origin $\mathbf{o}$ and direction $\mathbf{d}$, sample points $\mathbf{x}_i$ along the ray [G]. Apply a learned deformation network to modulate the shape using $\Delta \mathbf{z}_s$, producing deformed positions $\mathbf{x}'_i$ [S1, S5].
4.  **Render:** Query the NeRF networks using $\mathbf{x}'_i$, $\mathbf{d}$, and the modified latent codes to obtain density $\sigma_i$ and color $\mathbf{c}_i$ [S1, S5]. Compute pixel color via volumetric rendering:
    $$
    C(\mathbf{r}) = \sum_{i=1}^N c_i \alpha_i \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right), \quad \alpha_i = 1 - \exp(-\sigma_i \delta_i)
    $$
    [S5].
5.  **Optimization (Training Mappers):** Train the mappers to minimize a CLIP similarity loss [S4]. For text-driven editing, the loss aligns rendered images with target text while preserving source structure:
    $$
    L_{\text{dir}} = 1 - \text{sim}(\Delta I, \Delta T)
    $$
    where $\Delta I = E_{\text{img}}(I_{\text{target}}) - E_{\text{img}}(I_{\text{source}})$ and $\Delta T = E_{\text{txt}}(T_{\text{target}}) - E_{\text{txt}}(T_{\text{source}})$ [S4]. Apply progressive refinement by alternating between optimizing the foreground region and the full image [S3].

**Parameters:**
*   CLIP Model: ViT-B/32 [S6].
*   Latent code dimension: Not given in the sources.
*   Number of frequency bands $L$: Inherited from [Specific Model Architectures](8585-specific-model-architectures.md) [G].

**Edge Cases and Pitfalls:**
*   **Hard Boundary Segmentation:** The method relies on hard boundary segmentation to define the edit region, which can create color jumps or geometric seams at edit boundaries [S3].
*   **View Inconsistency:** Edits may appear photorealistic from one angle but degrade into a 'painted-on' effect from other views due to the domain gap between 2D generative priors and 3D physics [S3].

## Subtopics

### CLIP Conditioning
An augmentation where the model is conditioned on embeddings derived from text or single-image encodings obtained from CLIP ViT-B/32 using cross-attention layers [S6]. For training, random single training views are encoded by the frozen CLIP model to condition the denoiser [S6]. The cross-attention mechanism is adapted for the 3D U-Net, and the image encoder is not trained to preserve image-text correspondence [S6].

## Operating characteristics
*   **Speed:** Significantly faster than Edit-NeRF, with a speed-up factor of ~8–60x depending on the task, because it skips per-edit latent code optimization [S1].
*   **Memory:** Not given in the sources.
*   **Strengths:** Enables global deformation and shape operations with greater freedom than local editing methods; disentangled control of shape and appearance [S5].
*   **Limitations:** Relies on hard boundary segmentation which causes seams; potential for view-inconsistent artifacts [S3].

## Background
CLIP-NeRF was introduced in December 2021 as the pioneering CLIP-based NeRF editing method [S1, S4]. It was proposed by Wang et al. [S5] to address the limitations of Edit-NeRF, which had limited shape operation capabilities and slow iterative optimization [S5]. The method leverages the Contrastive Language–Image Pre-training (CLIP) model to extract latent space displacements, allowing for text- or image-driven 3D scene editing [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Implicit vs. explicit a comparative survey on NeRF and 3DGS for large-scale aerial scene editing, https://link.springer.com/article/10.1007/s10791-026-10029-9, fetched 2026-10-26
[S4] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S5] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
[S6] DiffRF: Rendering-Guided 3D Radiance Field Diffusion, https://doi.org/10.1109/cvpr52729.2023.00421, fetched 2026-10-26
