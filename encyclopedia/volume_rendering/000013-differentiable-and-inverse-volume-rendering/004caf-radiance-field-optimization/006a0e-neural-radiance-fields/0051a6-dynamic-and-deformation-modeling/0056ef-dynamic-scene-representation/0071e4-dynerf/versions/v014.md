# DyNeRF

Also called: Dynamic NeRF with Temporal Latent Codes

## Overview
DyNeRF represents dynamic volumetric video using a neural radiance field parameterized by temporal latent codes rather than direct time inputs [S2, unofficial]. It solves the problem of modeling complex scene motion and appearance changes compactly by learning latent codes that capture intricate details of moving objects and textures [S2, unofficial]. Unlike its sibling [Neural Rendering of Variable Scenes](12734-neural-rendering-of-variable-scenes.md) which may use explicit variable scene parameters, or D-NeRF which decomposes scenes into static canonical space and deformation fields, DyNeRF relies on a single shared MLP structure conditioned on spatial coordinates and learned temporal embeddings [S1]. This approach differs from [Decomposed Spatiotemporal Representation](7525-decomposed-spatiotemporal-representation.md) by not explicitly separating the scene into static, deforming, and new areas with dedicated fields [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of multi-view images of a dynamic scene with known camera poses and timestamps.
*   **Output:** A neural radiance field that predicts density ($\sigma$) and view-dependent radiance ($c$) for any 3D point $x$ and viewing direction $d$ at a specific time $t$ [G].

**Data Structures:**
1.  **Temporal Latent Codes:** A set of learned vectors, one per video frame or time segment [S2, unofficial]. Let $L_t$ be the latent code for time $t$ [S2, unofficial]. The size is not explicitly defined in the sources but is implied to be a fixed-dimensional vector [S2, unofficial].
2.  **Neural Radiance Field (MLP):** A Multi-Layer Perceptron that takes spatial coordinates and the temporal latent code as input [S1][S2, unofficial].

**Method Steps:**
1.  **Temporal Embedding via Latent Codes:** Instead of encoding time $t$ directly into the MLP input (e.g., via positional encoding), DyNeRF learns a set of latent codes $L_t$ for the temporal dimension [S2, unofficial]. Each code $L_t$ captures the specific motion and appearance state of the scene at time $t$ [S2, unofficial].
2.  **Feature Concatenation:** For a query point $x$ at time $t$ and viewing direction $d$, the spatial coordinate $x$, direction $d$, and the corresponding temporal latent code $L_t$ are concatenated [G].
3.  **Radiance Field Prediction:** The concatenated vector is passed through the shared MLP to predict density $\sigma$ and color $c$ [S1]. The MLP structure is shared across all time steps, which is a noted limitation regarding high-frequency detail preservation [S1].
4.  **Hierarchical Training:** The method employs a hierarchical training scheme to boost training speed and image quality [S2, unofficial].
5.  **Ray Importance Sampling:** Ray importance sampling is used during training to focus computational resources on relevant parts of the ray, further enhancing efficiency and quality [S2, unofficial].

**Formulas:**
The volume rendering equation remains standard:
$$
C(r) = \int_{t_n}^{t_f} T(t) \sigma(r(t)) c(r(t), d) dt
$$
where $T(t) = \exp\left(-\int_{t_n}^{t} \sigma(r(s)) ds\right)$ [G].
The density and color are predicted by the MLP:
$$
(\sigma, c) = \text{MLP}(x, L_t)
$$
where $x$ is the 3D position and $L_t$ is the temporal latent code for time $t$ [S2, unofficial].

**Parameters:**
*   **Latent Code Dimension:** Not given in the sources [S2, unofficial].
*   **MLP Architecture:** Not given in the sources [S1].
*   **Hierarchical Levels:** Not given in the sources [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **High-Frequency Detail Loss:** The single shared MLP structure tends to lose details in high-frequency regions of the image [S1].
*   **Complex Motion:** While effective, the shared structure may struggle with extremely complex scene motions compared to deformation-based methods like D-NeRF [S1].

## Subtopics

### [Decomposed Spatiotemporal Representation](7525-decomposed-spatiotemporal-representation.md)
Decomposed Spatiotemporal Representation is a method for modeling dynamic scenes by categorizing volumetric space into static, deforming, and new areas, assigning each category a specialized neural field to optimize temporal consistency and computational efficiency. It sets itself apart from its parent [DyNeRF](7274-dynerf.md) and sibling [Dynamic Field Blending](9485-dynamic-field-blending.md) by explicitly separating the scene representation into three distinct semantic categories with dedicated feature fields, rather than relying on a single unified field with temporal embeddings or linear blending of opacity/radiance terms.

### FDRF
FDRF (Time-Aware Voxel Features with Deformation) is a method that uses time-aware voxel features to represent scenes and simulates rough motion trajectories with a small coordinate deformation network [S3]. It enhances time information in the radiation network and significantly accelerates the optimization of dynamic radiation fields while maintaining high rendering quality [S3]. It employs a multi-distance interpolation method to model both small and large motions effectively, sweeping movements by interpolating features from voxels at various distances [S3].

## Operating characteristics
*   **Time Complexity:** Rendering computation is far higher than static NeRF synthesis, making rendering speed a major difficulty [S3]. Training is accelerated by hierarchical training and ray importance sampling [S2, unofficial].
*   **Memory Complexity:** Storage is compact compared to voxel-based methods but larger than static NeRF due to the latent codes [S1]. Table 3 in [S1] shows DyNeRF storage at 12 MB on a specific dataset, compared to 658 MB for Neural Volumes and 1019 MB for C-NeRF.
*   **Performance:** On the dataset in [S1], DyNeRF achieves a PSNR of 30.87, SSIM of 0.943, and LPIPS of 0.118. Rendering time is 5195 milliseconds per frame [S1].
*   **Strengths:** Compact representation, good training speed due to hierarchical sampling, effective for complex dynamic scenes [S2, unofficial].
*   **Limitations:** Loses high-frequency details due to shared MLP structure [S1]. Rendering time is significantly higher than static NeRF [S1].

## Background
DyNeRF was introduced as a baseline method for representing volumetric video with a NeRF-like MLP [S1]. It was cited in [S1] as reference [28]. The method was re-implemented for comparison in [S1] because the original authors did not release the code [S1]. It is discussed in the context of dynamic scene reconstruction and neural rendering [S2, unofficial][S3].

## Sources
[S1] Representing Volumetric Videos as Dynamic MLP Maps, https://arxiv.org/abs/2304.06717, fetched 2026-10-29
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
[S3] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
