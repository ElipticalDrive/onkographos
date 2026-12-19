# Depth and Geometry Priors
## Overview
Depth and Geometry Priors are optimization techniques that incorporate explicit geometric information—such as depth maps, surface normals, or occupancy estimates—into the training of neural radiance fields to resolve the inherent ambiguity of monocular view synthesis [S1][S2, unofficial]. Unlike standard NeRF which relies solely on photometric consistency, these methods use geometric supervision to handle sparse input configurations and improve surface reconstruction quality [S1][S2, unofficial].

## Shared principles
Methods in this family enforce geometric consistency through three primary mechanisms [S1][S2, unofficial][S3].
1.  **Geometric Loss Formulation:** A geometric loss term is added to the photometric loss to supervise depth or surface properties [S2, unofficial]. Common formulations include depth L1/L2 loss weighted by uncertainty [S1][S2, unofficial], and surface normal consistency derived from the gradient of an implicit function $f$ as $n(r) = \nabla f(o + d(r)v)$ [S3].
2.  **Guided Sampling:** Geometric priors restrict the sampling interval along the ray, such as using dense depth maps to guide sample placement [S2, unofficial] or narrowing the interval around a root-found surface intersection during optimization [S3].
3.  **Uncertainty Modeling:** Methods handle noisy priors by using predicted uncertainty to weight geometric losses [S2, unofficial] or by employing ambiguity-aware distributions to capture inherent monocular depth estimation ambiguities [S1].

## Subtopics

### [Ambiguity-Aware Depth Estimates](16981-ambiguity-aware-depth-estimates.md)
A technique for learning a multimodal distribution of depth estimates conditioned on a single input image, using an implicit generative model to capture inherent ambiguities in monocular depth estimation such as non-opaque surfaces and albedo-shading confusion. Unlike GANs which optimize for similarity to a single ground truth, this method uses conditional Implicit Maximum Likelihood Estimation (cIMLE) to prevent mode collapse by enforcing that all ground truth points are explained by at least one generated sample. Choose this when dealing with highly ambiguous monocular inputs where a single depth estimate is insufficient.

### [Mip-NeRF RGB-D](18129-mip-nerf-rgb-d.md)
Mip-NeRF RGB-D is a neural scene representation method that reconstructs 3D scenes from multi-view RGB-D data by combining the conical frustum sampling of Mip-NeRF with explicit depth supervision. It solves the geometric inaccuracy and slow convergence of standard NeRF by using depth information for local sampling and geometric loss, reducing training time by 3–5 times compared to standard NeRF. Unlike DS-NeRF which relies on sparse point clouds and reprojection errors, Mip-NeRF RGB-D uses dense RGB-D frames and explicitly models depth uncertainty to improve photometry and geometry. Choose this when high-quality dense RGB-D data is available and fast convergence is required.

### [UNISURF](20328-unisurf.md)
UNISURF is a hybrid neural representation that unifies volume rendering (radiance fields) and surface rendering (implicit surfaces) to achieve high-quality geometry and sharp textures without requiring mask supervision. It improves upon standard NeRF by replacing the density function with an occupancy network, offering a more robust representation of surface geometry. Unlike pure surface rendering which requires mask supervision and suffers from blurry texture mapping, UNISURF provides high-quality novel views and sharp colors by leveraging volume rendering in early optimization stages and surface rendering in later stages. Choose this when explicit mesh extraction and sharp surface details are prioritized over volumetric appearance.

### SparseNeRF
**Definition:** A method addressing the problem of synthesizing new views from finite perspectives by extracting depth priors from pre-trained depth models or rough depth maps captured by consumer-grade depth sensors [S1].
**Steps:** Introduces local depth ordering and spatial continuity constraints to extract robust depth priors from rough depth maps [S1].
**Pitfalls:** Relies on pre-trained depth models or depth maps captured by consumer-grade sensors, the accuracy and quality of which can be limited by real-world conditions [S1].

### Depth-Guided NeRF Training
**Definition:** A method using a multistage pipeline for depth supervision to guide NeRF sample placement [S2, unofficial]. It applies a pretrained sparse-to-dense depth completion network to sparse structure-from-motion depth estimates to guide sample placement and supervise NeRF depth [S2, unofficial].
**Steps:** Finetune a single-view depth estimation network on sparse multiview stereo depth estimates; use the resulting dense depth maps to guide NeRF sample placement; apply a pretrained sparse-to-dense depth completion network to sparse structure-from-motion depth estimates; use depth (along with predicted uncertainty) to guide sample placement; supervise the depth produced by NeRF [S2, unofficial].

### NeRF with Depth Completion Guidance
**Definition:** Applies a pretrained sparse-to-dense depth completion network to sparse structure-from-motion depth estimates to guide sample placement and supervise NeRF depth [S2, unofficial].
**Steps:** Apply a pretrained sparse-to-dense depth completion network to sparse structure-from-motion depth estimates; use the resulting depth and predicted uncertainty to guide sample placement; use the resulting depth and predicted uncertainty to supervise the depth produced by NeRF [S2, unofficial].

### SDF-induced Volume Rendering
**Definition:** A rendering approach where surface normals are derived from the gradient of an implicit Signed Distance Field (SDF) function to guide volume integration [S3].
**Formulas:** The surface normal $n(r)$ at the intersection point is calculated as:
$$ n(r) = \nabla f(o + d(r)v) $$
where $o$ is the ray origin, $d(r)$ is the distance to the surface, $v$ is the viewing direction, and $\nabla f$ is the gradient of the SDF [S3].

## Background
Early works utilized sparse point clouds from Structure-from-Motion (SfM) as weak supervision for depth [S2, unofficial]. Subsequent methods advanced this by using dense depth maps from Multi-View Stereo (MVS) or single-view depth estimators to guide sampling and provide dense geometric loss [S2, unofficial]. The approach has expanded to include ambiguity-aware depth estimation for monocular inputs [S1] and hybrid surface-volume representations like UNISURF [S3].

## Sources
[S1] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
