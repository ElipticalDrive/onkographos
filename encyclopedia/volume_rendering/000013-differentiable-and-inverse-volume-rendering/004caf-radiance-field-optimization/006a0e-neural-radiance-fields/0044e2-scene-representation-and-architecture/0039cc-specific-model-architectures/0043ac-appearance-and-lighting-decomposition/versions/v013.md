# Appearance and Lighting Decomposition


## Overview
Appearance and Lighting Decomposition methods extend standard neural radiance fields by explicitly decoupling view-independent geometric and material properties from view-dependent lighting effects [S1, S2][S3, unofficial]. This decomposition enables intrinsic scene analysis, allowing for novel view synthesis with relighting capabilities and robust handling of varying illumination conditions [S1][S3, unofficial]. Unlike standard NeRF, which models outgoing radiance as a monolithic function of position and view direction, these methods structure the output to separate reflectance from illumination, often using physically-based rendering principles or explicit latent embeddings to disentangle these factors [S1, S2][S3, unofficial].

## Shared principles
All methods in this family build on [Specific Model Architectures](8585-specific-model-architectures.md) [G]. While the specific decomposition varies, the core principle is the decoupling of view-independent geometric/material features from view-dependent lighting effects [G].

**Input Representation:**
Raw coordinates $\mathbf{x}$ and viewing/lighting directions $\mathbf{d}$ are mapped to a higher-dimensional space using positional encoding $\gamma(\cdot)$ to mitigate spectral bias [G].
$$
\gamma(\mathbf{x}) = (\sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{L-1} \pi \mathbf{x}), \cos(2^{L-1} \pi \mathbf{x}))
$$
where $L$ is the number of frequency bands [G].

**Network Topology:**
The canonical implementation uses coupled Multi-Layer Perceptrons (MLPs) modified to output intermediate physical properties rather than raw color [G].
1. **Geometry/Structure Network:** Takes $\gamma(\mathbf{x})$ as input. It typically consists of hidden layers with ReLU activations and skip connections [G]. It outputs signed distance field (SDF) values, normals, shading, and reflectance [G].
2. **Appearance/Lighting Network:** Takes the latent features, $\gamma(\mathbf{x})$, and $\mathbf{d}$ (or derived directions) as input. It computes the final color $\mathbf{c}$ by combining material properties with lighting models (e.g., light position, shading functions) [G].

**Rendering Integration:**
During training, rays are sampled at points $\mathbf{x}_i$ [G]. The MLPs predict $\sigma_i$ and material properties [G]. The pixel color $C(\mathbf{r})$ is computed via volumetric rendering:
$$
C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
$$
where $\delta_i$ is the distance between samples [G]. The color $\mathbf{c}_i$ is derived from the decomposed components specific to the child method [G].

## Subtopics

### [DE-NeRF](8677-de-nerf.md)
DE-NeRF models rapidly moving and deforming scenes by combining sparse RGB frames with high-speed asynchronous event camera data. It jointly optimizes camera poses and radiance fields while decomposing the scene into geometric, diffuse, and specular components to enable relighting and appearance editing.

### [NeRFLight](9113-nerflight.md)
NeRFLight is a grid-based neural radiance field architecture that achieves real-time view synthesis with a significantly reduced memory footprint compared to standard grid-based methods like Instant-NGP or KiloNeRF. It solves the trade-off between rendering speed and model size by splitting the 3D scene volume into $N$ distinct spatial regions, each utilizing a separate density decoder but sharing a single, compact feature grid. Unlike Instant-NGP, which relies on multiresolution hash grids that can suffer from rendering speed losses due to multiple linear interpolations, NeRFLight avoids hash grids entirely and uses multiple density decoders to handle feature collisions, ensuring high frame rates.

### [Neural Light Field Representations](9273-neural-light-field-representations.md)
Neural Light Field Representations are a family of scene representation methods that model appearance and lighting to enable novel view synthesis and intrinsic decomposition [G]. They differ from standard NeRF by explicitly decoupling view-independent geometry/material properties from view-dependent lighting effects, often using direct ray-to-color mapping or progressive network connectivity to improve training stability and rendering speed [G].

### [Anisotropic Neural Representation Learning](9475-anisotropic-neural-representation-learning.md)
Anisotropic Neural Representation Learning (ANRL) is a method for neural volume rendering that models volumetric density and latent features as view-dependent functions using spherical harmonics (SH) to eliminate directional ambiguity. Unlike standard NeRF which assumes isotropic point-sampled features, ANRL replaces the initial MLP output with SH coefficients, allowing the representation to capture anisotropy directly without shape-based sampling parameterization. This approach improves reconstruction quality in scenes with complex lighting or reflective surfaces while maintaining rendering efficiency.

### [Ref-NeRF](10843-ref-nerf.md)
Ref-NeRF is a neural radiance field method that improves the representation of specular reflections by replacing NeRF’s parameterization of view-dependent outgoing radiance with a representation of reflected radiance, structured using spatially-varying scene properties. It decomposes outgoing radiance into explicit diffuse and specular components, using the reflection of the viewing vector about the local normal vector as input to the directional network, which allows for smoother interpolation of glossy and reflective appearances compared to standard NeRF. Unlike its siblings [DE-NeRF](8677-de-nerf.md) and [NeRFLight](9113-nerflight.md), Ref-NeRF does not disentangle incoming light from reflectance properties, meaning it cannot be used for relighting, but it enables intuitive material editing due to its structured output.

### [Convex Combination Color Decoder](11505-convex-combination-color-decoder.md)
The Convex Combination Color Decoder decomposes view-dependent appearance into a view-dependent base component and a glossy reflection component, weighted by a geometry-derived coefficient. It addresses the modeling of specular highlights and environment reflections in neural radiance fields by feeding reflection features into the color decoder at every sample point along a ray, rather than only in image space, which aids convergence when geometry is initially fuzzy. It differs from standard NeRF color decoders by explicitly separating the view-dependent term from a reflection term that utilizes a pre-computed reflection feature $\bar{\mathbf{f}}$.

### [Unified Decompositional and Compositional NeRF Framework](14397-unified-decompositional-and-compositional-nerf-framework.md)
This method solves the problem of disentangling foreground objects from background environments in a radiance field to enable editable novel view synthesis, where foreground objects can be removed or replaced without corrupting the background. It sets itself apart from sibling methods like [Ref-NeRF](10843-ref-nerf.md) by explicitly modeling separate background and object radiance fields that are composited via a differentiable one-hot gating mechanism, rather than relying solely on view-dependent lighting models or anisotropic scattering.

#### NeRF-A
- **Definition:** A NeRF variant using appearance embeddings (NeRF-A) without transient embeddings for handling varying camera conditions [S1].
- **Steps:** Train the model with the left half side of the images in the training set and test novel view synthesis on the right half side [S1]. Interpolate between appearance embeddings assigned to brighter and darker images for controllable rendering [S1].
- **Metrics:** Quantitative results on classroom image: PSNR 23.52, SSIM 0.907, LPIPS 0.247 [S1].

#### MGNet Training Scheme
- **Steps:** Train the material-geometry module first to predict albedo, normal, roughness, metallic, and depth, because the lighting network depends on these properties (e.g., SSRT depends on depth, MLP decoder depends on GBuffers) [S2]. Train the lighting module second, using the re-rendering loss [S2].
- **Formulas:** The total loss for MGNet is a weighted combination: $L_{MGNet} = \lambda_a L_{albedo} + \lambda_n L_{normal} + \lambda_m L_{material} + \lambda_d L_{depth}$ [S2]. The total loss for LightNet is: $L_{LightNet} = L_{light} + \lambda_r L_{re-render}$ [S2].
- **Parameters:** $L_{light}$ is the HDR supervision loss function proposed by [Mildenhall et al. 2021] [S2]. $L_{re-render}$ is an $L_2$ loss between the re-rendered image and the original image [S2].
- **Pitfalls:** Li et al. [2020]'s rendering layer causes significant artifacts on glossy surfaces [S2].
- **Comparison:** Unlike Li et al. [2020] which discretizes the incident hemisphere to approximate integration, this method leverages differentiable Monte Carlo [S2].

#### NeROIC
- **Definition:** A technique using a multi-stage pipeline to recover a relightable NeRF-like model from images of an object captured under multiple unconstrained lighting environments [S3, unofficial]. A method that recovers NeRF-like relightable models of large-scale buildings and historical sites [S3, unofficial].
- **Steps:** First stage: recovers geometry while explaining appearance variations due to lighting with latent appearance embeddings [S3, unofficial]. Second stage: extracts normal vectors from this recovered geometry [S3, unofficial]. Third stage: estimates BRDF properties and a spherical harmonic representation of lighting [S3, unofficial]. Decomposes scenes into diffuse albedo, surface normals, a spherical harmonics representation of lighting, and shadows, which can be combined to relight the scene under novel environment illumination [S3, unofficial].
- **Parameters:** Assumes a Lambertian model [S3, unofficial].

## Background
The concept of decomposing radiance fields into intrinsic components originates from the broader field of inverse rendering, which seeks to recover scene properties like geometry, material, and lighting from images [S2][S3, unofficial]. Early neural rendering approaches like NeRF [Parent] modeled radiance as a single function, limiting their ability to edit materials or relight scenes. Subsequent works introduced appearance embeddings to handle varying illumination and exposure levels [S1], while others leveraged differentiable Monte Carlo integration to improve lighting prediction on glossy surfaces [S2]. Multi-stage pipelines have been developed to recover relightable NeRF-like models from unconstrained lighting environments, decomposing scenes into diffuse albedo, surface normals, and spherical harmonic lighting representations [S3, unofficial]. Recent frameworks also address the disentanglement of foreground and background for editable synthesis [Unified Decompositional and Compositional NeRF Framework](14397-unified-decompositional-and-compositional-nerf-framework.md).

## Sources
[S1] HDR-Plenoxels: Self-Calibrating High Dynamic Range Radiance Fields, https://doi.org/10.1007/978-3-031-19824-3_23, fetched 2026-10-26
[S2] Learning-based Inverse Rendering of Complex Indoor Scenes with Differentiable Monte Carlo Raytracing, https://doi.org/10.1145/3550469.3555407, fetched 2026-10-26
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
