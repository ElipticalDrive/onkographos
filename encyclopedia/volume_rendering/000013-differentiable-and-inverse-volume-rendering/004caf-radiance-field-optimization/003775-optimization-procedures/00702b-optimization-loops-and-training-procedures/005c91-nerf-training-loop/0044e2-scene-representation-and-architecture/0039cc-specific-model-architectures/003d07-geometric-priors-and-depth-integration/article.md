# Geometric Priors and Depth Integration
## Overview
Geometric Priors and Depth Integration refers to a family of NeRF variants that improve reconstruction quality, particularly under sparse input conditions, by incorporating explicit geometric constraints—such as depth maps, epipolar geometry, or signed distance fields—into the optimization loop [G]. Unlike standard NeRF, which relies solely on implicit volume rendering and photometric consistency, these methods use auxiliary geometric signals to regularize the density field, mitigate lighting artifacts, and enable direct mesh extraction [G].

## Shared principles
Shared principles for this family are detailed in [Specific Model Architectures](8585-specific-model-architectures.md) [G].

## Subtopics

### [SfMNeRF](8664-sfmnerf.md)
Integrates Structure-from-Motion (SfM) constraints, including matched SIFT features and epipolar geometry, into the training loop. It uses a pyramidal optimization strategy to handle large pixel motions and avoid local minima in sparse view settings.

### [DASNeRF](8668-dasnerf.md)
Combines monocular depth estimation priors (DepthAnythingV2) with dynamic optimal sampling. It enforces depth ordering fidelity and structural consistency to mitigate lighting impacts and sparse-view artifacts while retaining standard density-based rendering.

### [GeoNeRF](8710-geonerf.md)
Explicitly separates geometric reasoning from rendering. It uses a pretrained Feature Pyramid Network (FPN) and a cascading 3D cost volume constructed via plane sweeping, refined by a Transformer and AutoEncoder, to infer geometry and appearance without per-scene optimization.

### [Neural RGB-D Surface Reconstruction](11352-neural-rgb-d-surface-reconstruction.md)
Replaces the density field with a Truncated Signed Distance Field (TSDF) for geometry and a volumetric radiance field for appearance. This enables the extraction of clean, metric triangle meshes from noisy RGB-D data by predicting hard boundaries between occupied and free space.

### [DINER](11354-diner.md)
Uses dense predicted depth maps to guide implicit geometry estimation. It conditions the neural radiance field on the deviation between sample locations and estimated depth, allowing high-quality reconstruction from views with high relative disparity where sparse landmarks fail.

### [Volume Rendering Prior (VRPrior)](14662-volume-rendering-prior-vrprior.md)
Replaces handcrafted UDF-to-density mappings with a learned neural network $f_w$ that incorporates 3D context from neighboring points along a ray. It uses a multi-scale receptive field to handle bias and outliers, enabling robust generalization to unseen scenes without RGB supervision during prior training.

### [Geometric Structure Constraint](16347-geometric-structure-constraint.md)
Integrates Normal Smoothness and Bilateral Edge-Aware constraints directly into the NeRF optimization process. It unifies physical imaging and geometric constraints to guide density field learning and improve elevation estimates under complex satellite imaging conditions.

## Background
The family originates from the need to address the limitations of standard NeRF in sparse-view scenarios, where photometric consistency alone is insufficient to resolve geometry, leading to artifacts and local minima [G]. Early works like [SfMNeRF](8664-sfmnerf.md) introduced explicit 3D constraints from computer vision pipelines, while later methods like [Neural RGB-D Surface Reconstruction](11352-neural-rgb-d-surface-reconstruction.md) explored hybrid representations for direct mesh extraction [G]. The integration of monocular depth priors (e.g., [DASNeRF](8668-dasnerf.md), [DINER](11354-diner.md)) and learned geometric priors ([VRPrior](14662-volume-rendering-prior-vrprior.md)) reflects a broader trend in differentiable rendering towards leveraging external geometric signals for robustness and generalization [G].

## Sources
Not given in the sources.
