# DyNeRF

Also called: Dynamic NeRF with Temporal Latent Codes

## Overview
DyNeRF represents dynamic volumetric video using a neural radiance field parameterized by temporal latent codes rather than direct time inputs [S2, unofficial]. It sets itself apart from its parent [Dynamic Scene Representation](13340-dynamic-scene-representation.md) and sibling [Neural Rendering of Variable Scenes](12734-neural-rendering-of-variable-scenes.md) by encoding scene motion and appearance changes into learned latent vectors, which significantly boosts training speed and image quality through hierarchical training and ray importance sampling [S2, unofficial]. Unlike deformation-based methods that rely on explicit coordinate warping, DyNeRF uses a single shared MLP structure that tends to lose high-frequency details [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Spatial coordinates $\mathbf{x}$ and a temporal latent code $\mathbf{z}_t$ associated with the query time $t$ [S1][S2, unofficial]. The model does not use raw time as a direct input; instead, it relies on learned latent vectors to encode motion and appearance changes [S2, unofficial].
*   **Output:** Density $\sigma$ and color $\mathbf{c}$ parameters for the radiance field at the queried frame [S1].

**Data Structures:**
*   **Temporal Latent Codes:** A learnable set of vectors $\{\mathbf{z}_t\}$, one per training frame or time step [S2, unofficial]. Exact size and initialization are not given in the sources [G].
*   **Shared MLP:** A neural network that takes spatial coordinates and temporal embeddings as input [S1]. Architecture details (layer sizes, activation functions) are not given in the sources [G].

**Steps:**
1.  **Latent Code Assignment:** For a query at time $t$, retrieve the corresponding temporal latent code $\mathbf{z}_t$ [S2, unofficial].
2.  **Network Evaluation:** Pass the spatial coordinate and temporal latent code through the shared MLP to predict density and color [S1].
3.  **Rendering:** Perform standard volume rendering integration along the ray using the predicted parameters [G].
4.  **Optimization:** Jointly optimize the MLP weights and the temporal latent codes $\mathbf{z}_t$ using a hierarchical training scheme and ray importance sampling [S2, unofficial].

**Formulas:**
The radiance field is queried as:
$$
\mathbf{V}(\mathbf{x}, t) = \text{MLP}(\mathbf{x}, \mathbf{z}_t)
$$
where $\mathbf{z}_t$ is the temporal latent code for time $t$ [S2, unofficial].

The rendering integration step remains:
$$
C(r) = \sum_{i=1}^{N} T_i \left( 1 - \exp(-\sigma_i \delta_i) \right) c_i
$$
with $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ [G].

**Parameters:**
*   **Hierarchical Training:** Not given in the sources [G].
*   **Ray Importance Sampling:** Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **High-Frequency Loss:** The single shared MLP structure tends to lose details in high-frequency regions of the image [S1].
*   **Code Availability:** The original DyNeRF code was not released, requiring re-implementation for comparison [S1].

## Subtopics

### [Decomposed Spatiotemporal Representation](7525-decomposed-spatiotemporal-representation.md)
Decomposed Spatiotemporal Representation is a method for modeling dynamic scenes by categorizing volumetric space into static, deforming, and new areas, assigning each category a specialized neural field to optimize temporal consistency and computational efficiency. It sets itself apart from its parent [DyNeRF](7274-dynerf.md) and sibling [Dynamic Field Blending](9485-dynamic-field-blending.md) by explicitly separating the scene representation into three distinct semantic categories with dedicated feature fields, rather than relying on a single unified field with temporal embeddings or linear blending of opacity and radiance terms. Choose this variant when temporal consistency and computational efficiency are prioritized over high-frequency detail retention.

### FDRF
FDRF is a method that uses time-aware voxel features to represent scenes and simulates rough motion trajectories with a small coordinate deformation network [S3]. It enhances time information in the radiation network and significantly accelerates the optimization of dynamic radiation fields while maintaining high rendering quality [S3]. It employs a multi-distance interpolation method to model both small and large motions effectively [S3].

## Operating characteristics
*   **Performance:** On the T-LESS dataset, DyNeRF achieves a PSNR of 30.87, SSIM of 0.943, and LPIPS of 0.118 [S1].
*   **Speed:** Rendering time is 5195 milliseconds per frame, significantly slower than the proposed Dynamic MLP Maps (33 ms) and Neural Volumes (73 ms) [S1].
*   **Storage:** Storage requirement is 12 MB [S1].
*   **Strengths:** Compact and expressive representation; boosted training speed and image quality via hierarchical training and ray importance sampling [S2, unofficial].
*   **Limitations:** Loses details in high-frequency regions due to the single shared MLP structure [S1].

## Background
DyNeRF was introduced as a baseline method for representing volumetric video with a NeRF-like MLP [S1]. It was cited in comparisons with Neural Volumes, C-NeRF, and D-NeRF [S1]. The method was noted for not releasing its code, necessitating re-implementation by later researchers [S1].

## Sources
[S1] Representing Volumetric Videos as Dynamic MLP Maps, https://arxiv.org/abs/2304.06717, fetched 2026-10-29
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
[S3] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
