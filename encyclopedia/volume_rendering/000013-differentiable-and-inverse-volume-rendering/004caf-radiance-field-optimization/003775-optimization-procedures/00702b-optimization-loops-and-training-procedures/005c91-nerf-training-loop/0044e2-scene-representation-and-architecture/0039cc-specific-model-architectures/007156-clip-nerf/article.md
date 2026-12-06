# CLIP-NeRF

Also called: CLIP-based shape and appearance mapper, CLIPNeRF

## Overview
CLIP-NeRF is a neural radiance field method that enables text- and image-driven editing of 3D scenes by extracting latent space displacements from user input via the CLIP model [S1, S4, S5]. It builds on [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) by introducing a disentangled conditional NeRF architecture with separate shape and appearance codes, allowing independent manipulation of geometry and texture [S4, S5]. Unlike Edit-NeRF, which requires slow per-edit latent code optimization, CLIP-NeRF uses learned mappers to project CLIP features directly into the latent space, achieving a speed-up of ~8–60x [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF representing a scene, and user input in the form of text prompts or reference images [S1, S4].
*   **Output:** An edited NeRF representation where shape and/or appearance have been modified according to the input [S1, S5].

**Data Structures:**
The method relies on a conditional NeRF architecture with two distinct latent codes:
1.  **Shape Latent Code ($z_s$):** Controls the geometry/structure of the object [S1, S5].
2.  **Appearance Latent Code ($z_a$ or $z_c$):** Controls the texture/color of the object [S1, S5].
These codes condition the NeRF MLPs alongside position and view direction [S1, G].

**Network Components:**
1.  **Conditional NeRF:** Standard NeRF MLPs conditioned on $z_s$ and $z_a$ [S1].
2.  **Shape Mapper:** A network that maps CLIP features to a displacement in the shape latent space [S1, S4].
3.  **Appearance Mapper:** A network that maps CLIP features to a displacement in the appearance latent space [S1, S4].
4.  **Deformation Network (Instance-Specific Network):** A network that applies shape modulation to modify 3D coordinates based on the latent displacement [S1, S5].

**Steps:**
1.  **Feature Extraction:** Encode the user input (text or image) using a frozen CLIP model (ViT-B/32) to obtain text embeddings $E_{txt}$ or image embeddings $E_{img}$ [S4, S6].
2.  **Latent Displacement Calculation:** Compute the desired change in the input space: $\Delta T = E_{txt}(T_{target}) - E_{txt}(T_{source})$ for text, or $\Delta I = E_{img}(I_{target}) - E_{img}(I_{source})$ for images [S4]. Pass these displacements through the Shape and Appearance Mappers to obtain latent space displacements $\Delta z_s$ and $\Delta z_a$ [S1, S4].
3.  **Scene Modification:** Use the extracted latent space displacements to modify the scene's NeRF representation [S1].
4.  **Deformation:** Apply the learned deformation network to shape modulation, transforming coordinates based on the shape displacement [S5].
5.  **Volume Rendering:** Render the edited scene using the standard volume rendering equation with deformed coordinates and updated latent codes [S5]:
    $$ \hat{C}(r, z_s, z_a) = \sum_{i=1}^{N} T_i \alpha_i c_i $$
    where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$, $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$, $\sigma$ is density, $c$ is color, and $\delta$ is the distance between samples along ray $r$ [S5].

**Optimization (Training the Mappers):**
The Shape and Appearance mappers are optimized using a CLIP similarity loss to align rendered outputs with target features [S4]. The loss function is:
$$ L_{dir} = 1 - \text{sim}(\Delta I, \Delta T) $$
where $\text{sim}$ is the cosine similarity between the change in rendered image features and the change in target text/image features [S4].

**Parameters:**
*   **CLIP Model:** ViT-B/32 [S6].
*   **Deformation Network:** Instance-specific MLP [S1].

**Edge Cases and Pitfalls:**
*   **Hard Boundary Segmentation:** Progressive refinement alternates between optimizing foreground regions and the full image, but relies on hard boundary segmentation that creates color jumps or geometric seams at edit boundaries [S3].
*   **View Consistency:** Edits driven by 2D priors may degrade into view-inconsistent "painted-on" effects when viewed from different angles, particularly in aerial or large-scale scenes [S3].

## Subtopics

### CLIP Conditioning
An augmentation where the model is conditioned on embeddings derived from text or single-image encodings obtained from CLIP ViT-B/32 using cross-attention layers [S6]. For training, random single training views are encoded by the frozen CLIP model to condition the denoiser [S6]. The cross-attention mechanism is adapted for the 3D U-Net, and the image encoder is not trained to preserve image-text correspondence [S6].

## Operating characteristics
*   **Speed:** Significantly faster than Edit-NeRF, with a speed-up factor of ~8–60 depending on the task, because it skips the per-edit latent code optimization [S1].
*   **Complexity:** Adds the overhead of two mapper networks and a deformation network to the standard NeRF inference pipeline [S1].
*   **Strengths:** Enables global deformation and shape operations with greater freedom than previous methods; allows independent control of shape and appearance [S5].
*   **Limitations:** Relies on hard boundary segmentation in some variants, leading to seams; prone to view-inconsistency artifacts when 2D generative priors are applied to 3D scenes [S3].

## Background
Proposed in December 2021 [S1, S5]. It is the pioneering CLIP-based NeRF editing method, introducing the concept of a disentangled conditional NeRF with separate shape and appearance codes [S4]. It builds on the latent-conditioned NeRF framework and improves upon Edit-NeRF by using CLIP to extract latent space displacements directly, avoiding iterative optimization per edit [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Implicit vs. explicit a comparative survey on NeRF and 3DGS for large-scale aerial scene editing, https://link.springer.com/article/10.1007/s10791-026-10029-9, fetched 2026-10-26
[S4] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S5] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
[S6] DiffRF: Rendering-Guided 3D Radiance Field Diffusion, https://doi.org/10.1109/cvpr52729.2023.00421, fetched 2026-10-26
