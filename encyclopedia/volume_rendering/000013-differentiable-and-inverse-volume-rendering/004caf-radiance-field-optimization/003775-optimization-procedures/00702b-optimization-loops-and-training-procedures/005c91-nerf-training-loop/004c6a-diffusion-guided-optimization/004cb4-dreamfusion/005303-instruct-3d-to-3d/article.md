# Instruct 3D-to-3D
## Overview
Instruct 3D-to-3D is a method for performing 3D-to-3D conversions guided by text instructions, enabling the editing of existing 3D scenes according to semantic prompts [S1]. It distinguishes itself from text-to-3D generation methods like [DreamFusion](12087-dreamfusion.md) by conditioning the optimization on an existing source scene rather than generating geometry from scratch, thereby preserving the underlying structure while modifying appearance and shape [S1].

## How it works
The method optimizes a target 3D representation to satisfy a text instruction while maintaining consistency with a source 3D scene [S1].

**Inputs and Outputs:**
*   **Input:** A source 3D scene (e.g., a pre-trained NeRF or 3DGS), a text instruction describing the desired modification, and a text-to-image diffusion model (specifically InstructPix2Pix) [S1].
*   **Output:** An optimized target 3D scene that reflects the text instruction [S1].

**Data Structures:**
*   **Source Scene:** The initial 3D representation (NeRF or 3DGS) [S1].
*   **Target Scene:** The differentiable 3D representation being optimized [S1].
*   **Diffusion Model:** InstructPix2Pix, conditioned on the source view and text prompt [S1].

**Steps:**
1.  **Conditional Integration:** Integrate the source 3D scene as a conditional input to the diffusion model [S1].
2.  **Optimization:** Utilize the Score Distillation Sampling (SDS) loss [89] to optimize the target scene [S1].
3.  **Dynamic Scaling:** Integrate dynamic scaling to effectively modify the scene's geometry [S1].

**Formulas:**
The core optimization relies on the standard SDS loss [G], defined as:
$$ \nabla_{\theta} \mathcal{L}_{SDS} = \mathbb{E}_{t, \epsilon} \left[ w(t) (\epsilon_\phi(x_t; y, t) - \epsilon) \frac{\partial x_0}{\partial \theta} \right] $$
Where:
*   $\theta$ are the parameters of the 3D representation [G].
*   $x_t$ is the noisy latent at timestep $t$ [G].
*   $\epsilon_\phi$ is the noise prediction from the diffusion model $\phi$ (InstructPix2Pix) [G].
*   $y$ is the conditional input (source view) [G].
*   $t$ is the diffusion timestep [G].
*   $\epsilon$ is the predicted noise [G].
*   $w(t)$ is the weighting function [G].

**Parameters:**
*   **Diffusion Model:** InstructPix2Pix [S1].
*   **Loss Function:** SDS loss [S1].
*   **Geometry Modifier:** Dynamic scaling [S1].

**Edge Cases and Pitfalls:**
*   **Geometry Consistency:** Dynamic scaling is integrated into the optimization pipeline to effectively modify scene geometry and prevent distortion of the source structure [S1].

## Subtopics

### Pix2Vex Reconstructor
A network translating images to a 3D model, based on a pix2pix convolutional and deconvolutional ResNet, outputting vertex offsets from a base model [S2, unofficial]. It predicts offsets from a base model (uniform sphere with predefined topology) rather than absolute coordinates to improve convergence smoothness [S2, unofficial]. It optionally predicts symmetry by splitting the model into four quarters, predicting shifts for one quarter, mirroring it, and predicting shifts for the mirrored quarter until all four are predicted [S2, unofficial]. It also predicts uniform translation and scaling values to reduce offset magnitude and improve stability [S2, unofficial]. Regularization is applied on the 3D mesh considering angles between normals, edge lengths, and curvature [S2, unofficial]. Input: Images. Internal State: Single representative image (from pix2pix component) [S2, unofficial]. Output: $3 \times \#vertices$ values from two fully connected layers, passed through a sigmoid layer, then linearly transformed to range $[-1, 1]$ [S2, unofficial].

### FaceCLIPNeRF
A text-based 3D facial alteration technique utilizing malleable NeRF [S3]. It manages facial distortion by instructing a scene manipulator to use hidden codes and adapt to depict different latent codes for scene manipulation using a Positional Conditional Anchor Combiner (PAC) [S3]. It successfully mirrors the visual characteristics of descriptive and emotionally charged texts, preserving the visual integrity and essence of 3D faces [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Allows for semantic editing of existing 3D content without requiring 3D training data or multi-view inputs for the edit itself [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** For 3D-to-3D conversions following text instructions, conditioning optimization on an existing source scene [S1].
*   **When not to use:** Not given in the sources.

## Background
Instruct 3D-to-3D is part of the broader field of 3D editing using diffusion models [S1]. It builds on the success of 2D image editing with InstructPix2Pix and adapts it to the 3D domain using SDS loss [S1]. The method was introduced in [146] (cited in [S1]) as a way to realize 3D-to-3D conversions following text instructions [S1].

## Sources
[S1] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S2] Pix2Vex: Image-to-Geometry Reconstruction using a Smooth Differentiable Renderer, https://doi.org/10.48550/arxiv.1903.11149, fetched 2026-10-26 (unofficial)
[S3] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
