# Appearance and Lighting Decomposition
## Overview
Appearance and Lighting Decomposition refers to a family of neural radiance field architectures that explicitly disentangle scene geometry, material properties (such as diffuse albedo, roughness, and specular tint), and lighting conditions (such as environment maps or direct illumination) from observed images [G]. Unlike standard NeRF variants that model view-dependent color as a monolithic function of position and viewing direction, these methods decompose the rendering equation into physically interpretable components, enabling relighting, appearance editing, and robust handling of complex lighting variations [G]. This family is distinguished from its siblings by its focus on physical property estimation rather than just view synthesis accuracy, often incorporating regularizers or specific network heads to enforce material-lighting separation [G].

## Shared principles
All methods in this family build on the mechanism of mapping 6D input coordinates (3D position $\mathbf{x}$ and 2D viewing direction $\mathbf{d}$) to 4D output values (density $\sigma$ and color $\mathbf{c}$) using a differentiable neural network [G]. This allows the radiance field to be optimized through the volumetric rendering integral [G].

**Input Representation:**
Raw coordinates $\mathbf{x}$ and $\mathbf{d}$ are rarely used directly due to the spectral bias of MLPs, which struggle to fit high-frequency details [G]. They are mapped to a higher-dimensional space using positional encoding $\gamma(\cdot)$ [G]. For a coordinate $\mathbf{x}$, the encoding includes the original value and sinusoidal functions at increasing frequencies:
$$
\gamma(\mathbf{x}) = (\sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{L-1} \pi \mathbf{x}), \cos(2^{L-1} \pi \mathbf{x}))
$$
where $L$ is the number of frequency bands [G].

**Network Topology:**
The canonical implementation uses two coupled Multi-Layer Perceptrons (MLPs): a density network $F_\sigma$ and a color network $F_c$ [G].
1.  **Density Network:** Takes the encoded position $\gamma(\mathbf{x})$ as input. It consists of $L$ hidden layers with ReLU activations and skip connections from the input to every 4th layer to preserve low-frequency information [G]. The output is the density $\sigma$.
2.  **Color Network:** Takes the encoded position $\gamma(\mathbf{x})$, the raw viewing direction $\mathbf{d}$, and the intermediate feature vector from the density network (usually the output of the last hidden layer before the density head) as input. It predicts the color $\mathbf{c}$ using a final ReLU or sigmoid activation [G].

**Rendering Integration:**
During training, rays are sampled at points $\mathbf{x}_i$ along the ray. The MLPs predict $\sigma_i$ and $\mathbf{c}_i$. The pixel color $C(\mathbf{r})$ is computed via volumetric rendering:
$$
C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
$$
and $\delta_i$ is the distance between samples [G].

## Subtopics

### [DE-NeRF](8677-de-nerf.md)
DE-NeRF models rapidly moving and deforming scenes by combining RGB and event camera data. It explicitly decomposes the scene into geometric, diffuse, and specular components to enable relighting and appearance editing. Unlike standard static NeRF variants, it jointly optimizes camera poses and radiance fields, leveraging the high-speed, asynchronous nature of event cameras to capture visual changes alongside sparse RGB frames.

### [NeRFLight](9113-nerflight.md)
NeRFLight reduces model size and increases rendering speed by splitting the density field volume into $N$ regions, each with a different decoder, but sharing a single common feature grid. This forces features to learn a compact representation valid for different parts of the scene, reducing memory footprint while maintaining real-time performance. Unlike Instant-NGP, NeRFLight avoids multiresolution hash-grids and half-precision storage, instead using multiple density decoders to handle feature collisions, thereby avoiding the rendering speed loss caused by multiple linear interpolations in hash-grids. Unlike KiloNeRF, NeRFLight does not bake a large number of MLPs, achieving an 8x reduction in total features compared to separate grids per region.

### [Neural Light Field Representations](9273-neural-light-field-representations.md)
Neural Light Field Representations map camera rays directly to RGB color values, bypassing the volumetric ray-marching and alpha-composition steps required by Neural Radiance Fields (NeRF). Unlike NeRF, which requires multiple forward passes per ray to aggregate radiance, these methods achieve novel view synthesis with a single forward pass per ray, enabling rendering speeds that are orders of magnitude faster. While standard implementations often use shallow networks, efficient variants employ deep residual MLPs trained via knowledge distillation from a pre-trained NeRF teacher to maintain high visual fidelity.

### [Anisotropic Neural Representation Learning](9475-anisotropic-neural-representation-learning.md)
Anisotropic Neural Representation Learning models volumetric density and latent features as view-dependent functions using spherical harmonics (SH) to eliminate directional ambiguity in neural rendering, replacing the isotropic point-sampled features of standard NeRF. Unlike Mip-NeRF which samples cones to approximate pre-filtered representations, this method modifies the MLP to predict view-dependent SH coefficients directly, avoiding the need for shape-based sampling parameterization. It is designed to be a plug-and-play sub-model that can replace the first MLP in various NeRF-based frameworks to alleviate ambiguity and improve rendering quality.

### [Ref-NeRF](10843-ref-nerf.md)
Ref-NeRF improves the representation of specular reflections by replacing NeRF's parameterization of view-dependent outgoing radiance with a representation of reflected radiance. It structures this function using spatially-varying scene properties, specifically diffuse color, specular color, roughness, and surface normals, to enable smooth interpolation of glossy and reflective appearances. Unlike standard NeRF, which struggles with reflections due to foggy geometry and noisy normals, Ref-NeRF introduces a volume density regularizer to concentrate density around surfaces and uses Integrated Directional Encoding (IDE) to handle view-dependent effects.

### [Convex Combination Color Decoder](11505-convex-combination-color-decoder.md)
The Convex Combination Color Decoder is a specific neural network architecture for predicting view-dependent color in differentiable volume rendering, designed to disentangle diffuse appearance from glossy reflections. It solves the problem of modeling complex lighting interactions, such as specular highlights and environment reflections, which standard NeRF color decoders often fail to capture accurately. It sets itself apart from its siblings by explicitly computing a convex combination of a view-dependent diffuse component and a reflection component, weighted by a geometry-derived coefficient, rather than relying on a single monolithic MLP to predict color from viewing direction.

### [Unified Decompositional and Compositional NeRF Framework](14397-unified-decompositional-and-compositional-nerf-framework.md)
This method addresses the problem of disentangling foreground objects from background environments in a radiance field to enable editable novel view synthesis. It sets itself apart from sibling methods like [DE-NeRF](8677-de-nerf.md) and [Ref-NeRF](10843-ref-nerf.md) by explicitly modeling a unified framework that jointly optimizes separate background and object radiance fields, using 3D one-hot density regularization and Gumbel-Softmax activation to prevent background collapse, while employing residual radiance composition for fine-stage refinement.

### NeRF-A
- **Definition:** A NeRF variant using appearance embeddings (NeRF-A) without transient embeddings for handling varying camera conditions [S1].
- **Steps:** Train the model with the left half side of the images in the training set and test novel view synthesis on the right half side [S1]. Interpolate between appearance embeddings assigned to brighter and darker images for controllable rendering [S1].
- **Metrics:** Quantitative results on classroom image: PSNR 23.52, SSIM 0.907, LPIPS 0.247 [S1].

### MGNet Training Scheme
- **Steps:** Train the material-geometry module first to predict albedo, normal, roughness, metallic, and depth, because the lighting network depends on these properties (e.g., SSRT depends on depth, MLP decoder depends on GBuffers) [S2]. Train the lighting module second, using the re-rendering loss [S2].
- **Formulas:** The total loss for MGNet is a weighted combination: $L_{MGNet} = \lambda_a L_{albedo} + \lambda_n L_{normal} + \lambda_m L_{material} + \lambda_d L_{depth}$ [S2]. The total loss for LightNet is: $L_{LightNet} = L_{light} + \lambda_r L_{re-render}$ [S2].
- **Parameters:** $L_{light}$ is the HDR supervision loss function proposed by [Mildenhall et al. 2021]. $L_{re-render}$ is an $L_2$ loss between the re-rendered image and the original image [S2].
- **Pitfalls:** Li et al. [2020]'s rendering layer causes significant artifacts on glossy surfaces [S2].
- **Comparison:** Unlike Li et al. [2020] which discretizes the incident hemisphere to approximate integration, this method leverages differentiable Monte Carlo [S2].

### NeROIC
- **Definition:** A technique using a multi-stage pipeline to recover a relightable NeRF-like model from images of an object captured under multiple unconstrained lighting environments. A method that recovers NeRF-like relightable models of large-scale buildings and historical sites [S3, unofficial].
- **Steps:** First stage: recovers geometry while explaining appearance variations due to lighting with latent appearance embeddings [S3, unofficial]. Second stage: extracts normal vectors from this recovered geometry [S3, unofficial]. Third stage: estimates BRDF properties and a spherical harmonic representation of lighting [S3, unofficial]. Decomposes scenes into diffuse albedo, surface normals, a spherical harmonics representation of lighting, and shadows, which can be combined to relight the scene under novel environment illumination [S3, unofficial].
- **Parameters:** Assumes a Lambertian model [S3, unofficial].

## Background
The decomposition of appearance and lighting in neural rendering emerged as a response to the limitations of standard NeRF, which models color as a monolithic function of position and view direction, making it difficult to disentangle material properties from lighting conditions [G].

## Sources
[S1] HDR-Plenoxels: Self-Calibrating High Dynamic Range Radiance Fields, https://doi.org/10.1007/978-3-031-19824-3_23, fetched 2026-10-26
[S2] Learning-based Inverse Rendering of Complex Indoor Scenes with Differentiable Monte Carlo Raytracing, https://doi.org/10.1145/3550469.3555407, fetched 2026-10-26
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
