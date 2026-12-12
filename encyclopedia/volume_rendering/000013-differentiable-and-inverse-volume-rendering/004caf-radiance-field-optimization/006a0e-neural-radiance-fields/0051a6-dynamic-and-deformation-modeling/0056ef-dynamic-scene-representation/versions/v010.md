# Dynamic Scene Representation
Also called: /BC$+DE?F, Dynamic Radiance Fields
## Overview
Dynamic Scene Representation refers to 4D representations of dynamic scenes created by training radiance field models using successive video frames as input [S1]. It addresses the problem of rendering novel views of scenes that change over time, specifically handling temporary occlusions and increasing temporal homogeneity by reinforcing spatial information with temporal redundancy [S1].

## Shared principles
Builds on [Neural Radiance Fields](4972-neural-radiance-fields.md). All methods in this family rely on the differentiability of the forward rendering operator and the propagation of gradients through the integration steps [G]. The core mechanism is the evaluation of the volume rendering equation and the computation of gradients with respect to scene parameters (density, geometry, transfer functions, camera poses) [G].

## Subtopics

### [DyNeRF](7274-dynerf.md)
DyNeRF represents dynamic volumetric video using a neural radiance field parameterized by temporal latent codes rather than direct time inputs. It solves the problem of modeling complex scene motion and appearance changes compactly by learning latent codes that capture intricate details of moving objects and textures. Unlike its sibling [Neural Rendering of Variable Scenes](12734-neural-rendering-of-variable-scenes.md) which may use explicit variable scene parameters, or D-NeRF which decomposes scenes into static canonical space and deformation fields, DyNeRF relies on a single shared MLP structure conditioned on spatial coordinates and learned temporal embeddings. This approach differs from [Decomposed Spatiotemporal Representation](7525-decomposed-spatiotemporal-representation.md) by not explicitly separating the scene into static, deforming, and new areas with dedicated fields.

### [Neural Rendering of Variable Scenes](12734-neural-rendering-of-variable-scenes.md)
Neural Rendering of Variable Scenes is a method that explicitly incorporates scene variation into the training phase by encoding predefined dynamic elements into a structured vector representation. Builds on [Neural Radiance Fields](4972-neural-radiance-fields.md). Unlike techniques that constrain learning to a single manifold within these parameters, these approaches learn a surface radiance field capable of handling all permutations of the specified scene variables. This distinguishes them from neural irradiance volume (NIV) methods, which do not explicitly model higher-order interactions between dynamic objects and the static scene and often achieve comparable or lower rendering error for a fixed model size as the number of variables increases.

### [Explicit 4D Gaussian Splatting](14584-explicit-4d-gaussian-splatting.md)
Explicit 4D Gaussian Splatting (Ex4DGS) is a dynamic scene rendering method that achieves memory efficiency and high rendering speeds by explicitly sampling Gaussian positions and rotations at sparse keyframes and interpolating them over time. It distinguishes itself from sibling methods like [GauFRe](15458-gaussian-deformation-field-gaufre.md) and [LGS](15777-light-weight-4d-gaussian-splatting-lgs.md) by avoiding continuous trajectory functions or neural deformation fields; instead, it relies on explicit keyframe storage and polynomial/quaternion interpolation, while automatically classifying Gaussians into static and dynamic categories to minimize storage overhead.

### [Gaussian Deformation Field (GauFRe)](15458-gaussian-deformation-field-gaufre.md)
Gaussian Deformation Field (GauFRe) is a dynamic scene representation that augments 3D Gaussian Splatting with a time-conditioned forward-warping deformation field. Unlike Neural Radiance Fields (NeRFs) which typically use backward warps to query canonical space from spatio-temporal coordinates, GauFRe stores Gaussians in a canonical space and uses a neural field to output deformed attributes for each time step $t$. It distinguishes itself by explicitly modeling non-rigid deformations (including scaling) and separating the scene into static and deformable Gaussian sets to prevent capacity waste and noise in static regions.

### [Light-weight 4D Gaussian Splatting (LGS)](15777-light-weight-4d-gaussian-splatting-lgs.md)
Light-weight 4D Gaussian Splatting (LGS) is a method for efficient reconstruction and real-time rendering of dynamic scenes, specifically designed for surgical endoscopy. It addresses the high memory consumption and computational cost of standard 4D Gaussian Splatting by combining three compression techniques: Deformation-Aware Pruning (DAP), Gaussian-Attribute Pruning (GAP), and Feature Field Condensation (FFC). Unlike sibling methods that may rely on heavy neural deformation fields or uncompressed Gaussian attributes, LGS achieves a model size comparable to NeRF-based methods (e.g., 15x smaller than EndoGaussian) while maintaining rendering speeds exceeding 180 FPS.

### Generalizable Dynamic Neural Radiance Field
A neural radiance field that takes transformed 3D location, view direction, and aggregated features as input to predict volume density and color [S3].

### LEV
LEV is a method that uses a level-based or hierarchical structure to accelerate neural field evaluation in dynamic 3D human reconstruction, specifically targeting the optimization of dynamic scene representation [S2, unofficial]. LEV is compared against base methods, showing differences in representation efficiency and dynamic scene handling [S2, unofficial].

### GHIC$+DE?F
GHIC$+DE?F is a method variant used in dynamic scene representation, compared with /BC$+DE?F [S2, unofficial]. GHIC$+DE?F is compared against /BC$+DE?F, with differences in how they handle dynamic scene representation and acceleration [S2, unofficial].

## Background
The integration of the temporal dimension in a radiance field-based volumetric representation offers two benefits: it increases temporal homogeneity, reinforcing spatial information with temporal redundancy, and it addresses temporary occluded areas [S1]. Deformation-based approaches achieve this by dividing the dynamic radiance field into a spatial radiance field and a dynamic deformation field, ensuring all temporal instants respect morphologically consistent changes [S1]. Similar proposals have been published for dynamic 3D Gaussian Splatting [S1]. The base method /BC$+DE?F is used in acceleration approaches for neural radiance fields [S2, unofficial].

## Sources
[S1] ADVANCEMENTS IN RADIANCE FIELD TECHNIQUES FOR VOLUMETRIC VIDEO GENERATION: A TECHNICAL OVERVIEW, https://hal.science/hal-05049100v1, fetched 2026-10-26
[S2] Acceleration Approach for Neural Radiance Field in Dynamic 3D Human Reconstruction, https://doi.org/10.19678/j.issn.1000-3428.0069317, fetched 2026-10-27 (unofficial)
[S3] HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs, https://doi.org/10.1109/cvpr52688.2022.00759, fetched 2026-10-26
