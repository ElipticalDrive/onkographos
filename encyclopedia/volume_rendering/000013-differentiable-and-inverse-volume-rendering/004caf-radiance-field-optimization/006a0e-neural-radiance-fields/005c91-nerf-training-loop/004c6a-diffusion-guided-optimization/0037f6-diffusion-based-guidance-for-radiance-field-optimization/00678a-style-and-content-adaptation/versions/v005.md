# Style and Content Adaptation
## Overview
Style and Content Adaptation modifies a radiance field by incorporating external visual conditions—such as reference images—alongside text prompts to guide the optimization process [S1]. It distinguishes itself from pure text-based guidance by leveraging visual style references to constrain edits, ensuring edited regions match specific aesthetic targets [S1].
## Shared principles
The family integrates auxiliary conditions into the diffusion-based optimization loop [G]. The optimization minimizes a composite loss function that balances distillation loss (steering rendered images toward the diffusion prior) and constraint loss (enforcing stylistic or geometric consistency with the auxiliary input) [G]. Methods utilize priors from pretrained text-guided image inpainting models to facilitate the utilization of scene context and promote composition quality with the existing scene [S1].
## Subtopics

### [SKED](12268-sked.md)
[SKED](12268-sked.md) edits a NeRF scene using multi-view 2D sketches and a text prompt. It is distinguished by its explicit use of multi-view sketches as spatial priors to confine edits, contrasting with text-only guidance or single-view mask methods like [Single-Image Textual Inversion](19221-single-image-textual-inversion.md). It computes a silhouette loss to enforce geometric consistency with sketch masks and a preservation loss to prevent changes outside sketched regions.

### [Single-Image Textual Inversion](19221-single-image-textual-inversion.md)
[Single-Image Textual Inversion](19221-single-image-textual-inversion.md) is a technique to generate a custom prompt for a diffusion model by optimizing an embedding token $\langle e \rangle$ from a single input image prior to 3D reconstruction. It solves the problem of ill-posed single-view reconstruction by conditioning the diffusion model on a prompt that specifically describes the input object, enabling the generation of plausible novel views. Unlike generic text-to-image approaches, this method optimizes a learnable token embedding to match the input image, which greatly alleviates artifacts such as "floaters" (disconnected geometry near the camera) that occur without image-specific prompts.

### Style Adaptation via Diffusion Guidance
This variant uses a reference image as a condition alongside the text prompt to guide generation [S1]. As demonstrated in GO-NeRF, a reference image of a material (e.g., stone) guides the generation of objects (e.g., a stone chair) to closely resemble the visual characteristics of the reference, outperforming results generated without such a reference [S1].

## Background
The concept of using external conditions for radiance field editing emerged with methods like GO-NeRF, which introduced the use of pretrained text-guided image inpainting models to facilitate scene context utilization [S1]. The integration of multi-view sketches for spatially constrained editing was further refined in [SKED](12268-sked.md). The specific technique of optimizing token embeddings from single images to mitigate floaters was established in earlier diffusion-based 3D generation works [G].
## Sources
[S1] GO-NeRF: Generating Objects in Neural Radiance Fields for Virtual Reality Content Creation, https://doi.org/10.1109/tvcg.2025.3549558, fetched 2026-10-29
