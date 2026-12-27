# Generalizable Radiance Fields

## Overview
Generalizable Radiance Fields are radiance field representations that infer scene geometry and appearance from a set of input images without performing per-scene optimization [S1]. Unlike standard NeRF which requires iterative gradient descent for each new scene, this family uses a learned prior from a large-scale dataset to predict scene properties directly from multi-view inputs [S1].

## Shared principles
All methods in this family aim to learn a generalizable representation from a large-scale dataset that can be fine-tuned for unseen objects or scenes [S1]. This is achieved by learning generalizable geometric priors from source images [S1]. Such priors are obtained using feature volumes [S1] or a transformer-based attention module to aggregate source view information [S1]. The core distinction from [Radiance-field optimization](44-radiance-field-optimization.md) is the reliance on a learned data prior rather than per-scene optimization [S1].

## Subtopics

### [NeRF-SDP](8554-nerf-sdp.md)
An efficient generalizable neural radiance field that achieves high-fidelity novel view synthesis with sparse sampling points by incorporating scene depth perception via geometry feature extraction and a depth-encoded ray transformer. It solves the problem of balancing rendering speed and quality in generalizable NeRFs, where existing methods either rely on complex networks leading to inefficient rendering or use simpler networks and fewer sampling points leading to artifacts. It differs from its siblings, such as IBRNet, by explicitly using monocular depth estimation to extract geometry features during the feature extraction stage and employing a depth-encoded ray transformer to infer volume density, thereby maintaining quality with fewer sampling points.

### [IBRNet](9383-ibrnet.md)
IBRNet is a feedforward neural network method for novel view synthesis that generalizes to unseen scenes without per-scene optimization. It differs from standard NeRF and siblings like [NeRF-SDP](8554-nerf-sdp.md) by replacing iterative volume rendering optimization with a CNN-based feature extraction and a Ray Transformer that predicts density directly from multi-view features. It builds on [Generalizable Radiance Fields](9480-generalizable-radiance-fields.md) by using a data prior learned from a large dataset to bypass scene-specific training.

### [2D-3D Hybrid Feature Grid](13643-2d-3d-hybrid-feature-grid.md)
The 2D-3D Hybrid Feature Grid is a scene representation architecture that combines 2D feature planes (tri-planes) and a 3D voxel grid to improve reconstruction quality while maintaining compact parameter counts. It addresses the trade-off between the geometric expressiveness of 3D voxels and the computational efficiency of 2D planes. Compared to a pure 2D tri-plane representation and a pure 3D voxel representation, the hybrid grid achieves superior compactness and quality, using fewer parameters to reach higher PSNR and SSIM scores.

### [Instant-NeRF](21892-instant-nerf.md)
Instant-NeRF is a multi-resolution feature voxel grid-based radiance field that enables rendering of higher-quality radiance with faster rendering speeds compared to standard MLP-based NeRFs. It differs from its parent [Generalizable Radiance Fields](9480-generalizable-radiance-fields.md) by focusing on efficient spatial encoding for rapid optimization and rendering rather than generalization from large datasets.

#### Generalizable Radiance Fields via Feature Volumes
- [S1] A generalizable approach aiming to learn a representation from a large-scale dataset that can be fine-tuned for unseen objects, using feature volumes to obtain generalizable geometric priors.

## Background
The concept emerged as a response to the computational bottleneck of standard NeRF, which requires long per-scene optimization [S1]. Early generalizable methods focused on learning geometric priors from large-scale datasets to enable fine-tuning for unseen objects [S1]. Techniques evolved from using explicit feature volumes [YYTK21, RWZ∗ 23, LLW∗ 22] to transformer-based attention modules [LHC24, NKH∗ 24, ZZL∗ 24] for aggregating source view information [S1]. Recent trends also incorporate deep multiview stereo (MVS) strategies into NeRF [CXZ∗ 21b] and 3D Gaussian Splatting pipelines [CXZ∗ 24] to enhance robustness [S1].

## Sources
[S1] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
