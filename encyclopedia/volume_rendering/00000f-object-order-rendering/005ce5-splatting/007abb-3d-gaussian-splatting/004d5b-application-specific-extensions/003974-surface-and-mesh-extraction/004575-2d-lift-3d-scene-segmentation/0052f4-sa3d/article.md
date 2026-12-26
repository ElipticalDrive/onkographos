# SA3D

Also called: Self-Prompting 3D Segmentation, SAM-based 3D Extraction, Segment Anything in 3D with Radiance Fields, Self-prompting Strategy

## Overview
SA3D is a framework for 3D object segmentation within radiance fields (NeRF, TensoRF, 3D-GS) that leverages the Segment Anything Model (SAM) to generate initial 2D masks from text or point prompts in a single view [S1][S3]. It distinguishes itself by alternating between mask inverse rendering and cross-view self-prompting to iteratively refine the 3D mask until complete object segmentation is achieved, avoiding manual multi-view annotation [S1][S3]. It builds on [2D-Lift-3D Scene Segmentation](11513-2d-lift-3d-scene-segmentation.md) and differs from [Multi-View Semantic Segmentation Strategy](18471-multi-view-semantic-segmentation-strategy.md) by using self-generated cross-view prompts rather than external multi-view labels [G].

## How it works
**Inputs:** A pre-trained radiance field or 3D Gaussian Splatting scene representation, a single reference view image, user prompts (text or points) for the target object, and camera parameters for the reference and other available views [S1][S3].
**Outputs:** A complete 3D object mask, which can be augmented with an additional dimension to account for distinct objects [S1].
**Data Structures:** The framework operates on the underlying radiance field or 3D Gaussian primitives, maintaining a 3D mask that tracks segmentation confidence and object identity across views [S1].
**Steps:**
1. Generate an initial 2D mask in a single reference view using SAM with user prompts [S1][S3].
2. For text prompts, Grounding-DINO generates bounding boxes that serve as input prompts for SA3D [S1].
3. Alternate between mask inverse rendering and cross-view self-prompting across available training views [S1][S3].
4. Iteratively refine the 3D mask until complete object segmentation is achieved [S1][S3].
**Formulas:** The self-prompting strategy applies a confidence decay term based on 3D distance to handle depth jumps [S1]. The exact mathematical formulation is not provided in the sources [G].
**Parameters:** $n_p$ (number of self-prompting points) is empirically set to 3 for most situations, with larger values used for large-scale complex objects [S1]. An IoU-aware rejection threshold $\tau$ and a negative term coefficient $\lambda$ are also used, with optimal values typically around 0.5 and 0.3 respectively based on ablation studies [S1].
**Edge Cases and Pitfalls:** In scenes with large depth jumps (e.g., LLFF-trex), simple NMS causes inaccurate masks to bleed into the background [S1]. The confidence decay term prevents SAM from producing plausible but incorrect segmentations on these regions [S1].

## Subtopics

### Point’n Move
A method that combines interactive scene object manipulation with exposed region inpainting [S4, unofficial]. It uses a dual-stage self-prompting mask propagation process to transfer given 2D prompt points to 3D mask segmentation, resulting in a user-friendly editing experience [S4, unofficial]. It is chosen when interactive editing and inpainting are required alongside segmentation [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Rapid and efficient generation of object labels from text or point prompts [S1][S3]. Enables complete object segmentation without manual multi-view annotation [S1][S3].
*   **When to use:** When a single-view prompt is available and complete 3D segmentation is needed [S1][S3].

## Background
SA3D was introduced as a framework building upon SAM to advance 3D segmentation using radiance fields [S1]. It is part of a series of works leveraging 3DGS for semantic tasks, following methods like Feature 3DGS [53], SAGA [54], SAGD [55], and Gaussian Grouping [56] [S3].

## Sources
[S1] Segment Anything in 3D with Radiance Fields, https://doi.org/10.1007/s11263-025-02421-7, fetched 2026-10-26
[S3] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
