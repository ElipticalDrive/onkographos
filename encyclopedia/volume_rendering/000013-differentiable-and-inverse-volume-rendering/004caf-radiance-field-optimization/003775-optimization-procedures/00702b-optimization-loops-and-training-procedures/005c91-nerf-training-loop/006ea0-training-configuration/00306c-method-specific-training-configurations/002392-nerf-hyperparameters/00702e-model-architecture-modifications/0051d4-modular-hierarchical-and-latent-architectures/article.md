# Modular, Hierarchical, and Latent Architectures
## Overview
This family extends the canonical NeRF representation by conditioning the radiance field on auxiliary signals such as latent codes, ambient dimensions, or hierarchical indices, enabling the modeling of dynamic, multi-scale, or semantically structured scenes [S1][S2, unofficial][S3]. Unlike standard NeRFs that assume a static, single-scale scene, these architectures decouple spatial geometry from appearance or structural context using modular networks, discrete latent spaces, or hyper-dimensional mappings [S1][S3].

## Shared principles
All methods in this family retain the core volume rendering equation and the baseline NeRF architecture [Parent](3065-nerf-hyperparameters.md) [G].

## Subtopics

### [HyperNeRF](13906-hypernerf.md)
HyperNeRF is a method for modeling non-rigidly deforming scenes with topological variations (e.g., mouth opening/closing, peeling) by extending the canonical NeRF input space to include higher-dimensional ambient coordinates. It addresses the limitation of continuous deformation fields, which cannot model discontinuities required for topological changes, by treating each observation frame as a non-planar slice through a hyperdimensional radiance field. Unlike strictly deformation-based approaches like Nerfies, HyperNeRF sacrifices hard spatial correspondences to allow topology changes, achieving lower error rates in interpolation and novel-view synthesis for such scenes.

### [Strata-NeRF](14015-strata-nerf.md)
Strata-NeRF is a neural radiance field method designed to implicitly capture scenes with multiple hierarchical levels (stratified scenes) by conditioning the radiance field on Vector Quantized (VQ) latent representations. Unlike standard continuous NeRFs that produce artifacts when trained on images from multiple structural levels jointly, Strata-NeRF uses discrete latent codes to model sudden changes and discontinuities in scene structure, such as the transition between exterior and interior environments. It builds on the Mip-NeRF 360 architecture [Parent](3065-nerf-hyperparameters.md) but replaces the monolithic continuous representation with a modular approach involving a Latent Generator and a Latent Router.

### Strata-NeRF Architecture
Strata-NeRF variants explore the impact of the Latent Router (LR) and Latent Generator (LG) design [S1]. Disabling the second router in LR (D1), disabling the first router in LR (D2), removing the LR and directly concatenating the generated embedding with positional encoding (D3), or replacing the VQ-VAE with a VAE in the LG (D4) were evaluated [S1]. Using two parallel dense layers in the Latent Router outperforms individual dense layers [S1]. The full Latent Router architecture is superior to direct concatenation or VAE substitution [S1].

### MoFaNeRF
MoFaNeRF is a generalized model to represent faces under different views, expressions, and illumination, conditioning the NeRF MLP on parameters controlling shape, expression, albedo, and illumination [S2, unofficial]. It requires a refinement network (2D network) to improve the coarse results of volumetric rendering based on the conditioned NeRF MLP [S2, unofficial].

### AE-NeRF
AE-NeRF introduces a global-local attribute consistency loss and a swapped-attribute classification loss to enhance disentanglement [S3]. It applies a GAN-based stage-wise training approach to elevate performance [S3].

## Background
Not given in the sources.

## Sources
[S1] Strata-NeRF : Neural Radiance Fields for Stratified Scenes, https://arxiv.org/abs/2308.10337v1, fetched 2026-10-26
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
