# Specific Model Architectures and Extensions

Also called: Vanilla NeRF, Original NeRF

## Overview
This family covers the foundational Neural Radiance Field (NeRF) architecture, which represents a scene as a single MLP mapping 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ to color $\mathbf{c}$ and density $\sigma$ [S2, unofficial]. Unlike partitioning methods that divide space into voxels or grids, it maintains a global, implicit representation where geometry emerges solely from high-density regions in the learned field [S2, unofficial]. The core innovation is the joint prediction of volumetric density and view-dependent color from 6D coordinates, enabling photorealistic novel view synthesis through differentiable volume rendering [S2, unofficial].

## Shared principles
All methods in this family share the principles defined in [Scene Representation and Architecture](11368-scene-representation-and-architecture.md).

## Subtopics

### [Mip-NeRF 360](3306-mip-nerf-360.md)
Extends neural radiance field quality to unbounded, 360-degree real-world scenes by combining anti-aliased cone-casting with a non-linear scene contraction parameterization. It solves aliasing and infinite space ambiguity, mapping infinite 3D space into a bounded domain to allocate MLP capacity effectively.

### [NeRF-FF](8669-nerf-ff.md)
A preprocessing strategy that mitigates reconstruction degradation from out-of-focus (defocus blurred) regions by estimating binary image masks based on "Focus Frustums". It operates as a static preprocessing stage, making it compatible with runtime-optimized NeRF variants like Instant-NGP.

### [Drone-NeRF](8972-drone-nerf.md)
Reconstructs large-scale 3D scenes from aerial drone imagery using block-parallel training and appearance embeddings to handle varying camera exposure. It specifically mitigates vertical-face shadow artifacts through an expanded bounding box merging process.

## Background
The original NeRF architecture was introduced by Mildenhall et al. in 2020 [S2, unofficial]. It established the paradigm of representing scenes as continuous volumetric functions optimized via differentiable volume rendering [S2, unofficial]. The method relies on three key innovations: volume rendering as a differentiable scene-encoding mechanism, positional encoding to overcome MLP spectral bias, and hierarchical sampling [S2, unofficial]. Vanilla NeRF typically requires 1–2 days of training on a V100 GPU and achieves a PSNR of 25.4 on the Mip-NeRF 360 benchmark [S2, unofficial]. Modern descendants have significantly reduced training times to seconds or minutes and increased render speeds, but the core architectural principle of mapping 6D coordinates to density and color remains foundational [S2, unofficial].

## Sources
[S1] facebookresearch/NSVF, https://github.com/facebookresearch/NSVF, fetched 2026-10-27 (unofficial)
[S2] NeRF — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-NeRF_SOTA_Updated.html, fetched 2026-10-29 (unofficial)
