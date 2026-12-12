# Scene Representation and Architecture

Also called: NeRF (Original), Original NeRF, Scene Representation Networks

## Overview
Scene Representation and Architecture defines the foundational mechanism for Neural Radiance Fields (NeRF), mapping 6D input coordinates (3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$) to 4D output values (volume density $\sigma$ and color $\mathbf{c}$) using a differentiable neural network [G]. This mapping enables the radiance field to be optimized through the volumetric rendering integral, allowing for photorealistic novel view synthesis [G]. It sets itself apart from its siblings by establishing the global, implicit representation where geometry emerges solely from high-density regions in the learned field, whereas siblings like [Specific Model Architectures](8585-specific-model-architectures.md) address specific limitations such as semantic editing or computational efficiency, and [Scene Representation and Partitioning](9444-scene-representation-and-partitioning.md) decomposes the scene into multiple smaller representations [G].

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
1.  **Density Network:** Takes the encoded position $\gamma(\mathbf{x})$ as input [G]. It consists of $L$ hidden layers with ReLU activations and skip connections from the input to every 4th layer to preserve low-frequency information [G]. The output is the density $\sigma$.
2.  **Color Network:** Takes the encoded position $\gamma(\mathbf{x})$, the raw viewing direction $\mathbf{d}$, and the intermediate feature vector from the density network (usually the output of the last hidden layer before the density head) as input [G]. It predicts the color $\mathbf{c}$ using a final ReLU or sigmoid activation [G].

**Rendering Integration:**
During training, rays are sampled at points $\mathbf{x}_i$ along the ray [G]. The MLPs predict $\sigma_i$ and $\mathbf{c}_i$ [G]. The pixel color $C(\mathbf{r})$ is computed via volumetric rendering:
$$
C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
$$
and $\delta_i$ is the distance between samples [G].

## Subtopics

### [Specific Model Architectures](8585-specific-model-architectures.md)
Addresses specific limitations such as single-view ambiguity, semantic editing, computational efficiency, dynamic scene modeling, and physical material decomposition by introducing conditional latent codes, hybrid explicit-implicit representations, diffusion-based priors, or multi-scale feature grids, rather than relying solely on the standard coupled density/color MLPs [G].

### [Scene Representation and Partitioning](9444-scene-representation-and-partitioning.md)
Decomposes the scene into multiple, smaller representations (submodules, blocks, or fields) that are optimized and queried independently to enable parallel training, reduce memory footprint, or handle dynamic content, differing from siblings by focusing on the structural decomposition of the scene space rather than the internal topology of the neural network itself [G].

### [Specific Model Architectures and Extensions](10278-specific-model-architectures-and-extensions.md)
Covers the foundational NeRF architecture, which represents a scene as a single MLP mapping 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ to color $\mathbf{c}$ and density $\sigma$, maintaining a global, implicit representation where geometry emerges solely from high-density regions in the learned field.

### [NeRFReN](11981-nerfren.md)
Separates the radiance field into transmitted and reflected components to render reflective surfaces, explicitly modeling the reflection fraction $\beta$ derived from the transmitted geometry to separate reflection artifacts from physical entities.

### [AR-NeRF](12493-ar-nerf.md)
Employs an aperture camera model instead of a pinhole camera model to represent defocus effects and viewpoint changes in a unified manner, enabling fully unsupervised learning of depth and defocus effects from single natural images by jointly leveraging defocus and viewpoint cues without explicit supervision or pretrained models.

### [Neural Implicit Surfaces with PBR](13481-neural-implicit-surfaces-with-pbr.md)
Integrates a signed distance function (SDF) with a physically-based rendering (PBR) material model to achieve accurate scene representation, specifically separating specular and diffuse reflections by deriving smooth surface normals from the SDF gradient rather than optimizing them directly, and by using a precomputed BRDF LUT for specular calculation.

### [Human and Avatar Modeling](18785-human-and-avatar-modeling.md)
Addresses the reconstruction and novel-view synthesis of dynamic human subjects by explicitly incorporating parametric body models (e.g., SMPL) or latent codes to handle articulation and deformation, rather than treating the human as a static volume [G].

### Surface-aware density formulation
- **Definition:** A method to extract high-quality surfaces from NeRF by modeling geometry as a distance function or occupancy field and converting its output to density using a probability density function [S2].
- **Steps:** Incorporate an eikonal term to encourage geometric consistency, enforcing that the gradient norm of the learned SDF is equal to one [S2].
- **Formula:** Density distribution: $\Phi_S(x) = \frac{se^{-sx}}{1+e^{-sx}}$, where s is a scaling parameter and x is the SDF or occupancy value [S2].

### NELF
- **Definition:** A neural volumetric rendering framework modeling scene appearance using light transport vectors, enabling realistic relighting and view synthesis of human portraits from only five input images [S3].
- **Steps:** A UNet-style CNN extracts per-view features [S3]. An MLP regresses volume density and transport vectors [S3]. Environment maps are estimated to disentangle lighting [S3]. Trained on synthetic data and adapted to real images via a domain adaptation module [S3].

### Nerfacto Pipeline
- **Definition:** The default baseline model in Nerfstudio, integrating several advances from recent NeRF literature into a single, efficient pipeline for in-the-wild reconstruction [S4, unofficial].
- **Steps:** Combine a hash-grid encoding for compact and expressive scene representation [S4, unofficial]. Use Mip-NeRF 360 proposal sampling for efficient ray sampling [S4, unofficial]. Apply distortion loss from Mip-NeRF 360 to stabilize convergence [S4, unofficial]. Apply scene contraction to handle unbounded scenes [S4, unofficial]. Apply camera poses refinement [S4, unofficial]. Apply appearance embeddings to account for illumination variations across input images [S4, unofficial].

### Active Scout Mutual Information Objective
- **Steps:** Scene Uncertainty: Use bootstrapped training datasets to build an ensemble of NeRFs {ξ_k}_{k=1}^2 [S5]. Distribution p(ξ|y_past) ≈ δ_{ξ1}(ξ)/2 + δ_{ξ2}(ξ)/2 [S5]. Target Detection Information Gain: Likelihood p(y_future,detect | x_future, θ_t) is a Bernoulli random variable with parameter 0.95 [S5]. Calculate I(y_future,detect; y_past) for each target [S5]. Policy: Sample 10 scout distributions φ ≡ p(x_future | y_past) [S5]. Each distribution represented by 10 particles centered around a waypoint in 3D space [S5]. Instead of argmax, use multinomial sampling of waypoints based on I values to break greedy local minima [S5].
- **Formula:** Objective: Maximize I(y_future; y_past) = I(y_future,rgb; y_past) + I(y_future,depth; y_past) + λ Σ_{i=1}^m I(y_future,detect; y_past). λ=10 trades off target tracking vs scene learning [S5]. Variance calculation for Gaussian assumption: var(y_rgb) = ∫_{d0}^d ds p(s)σ(x(s))(c(x(s)) - y_rgb)^2 [S5]. Similar expression for depth variance. Used to calculate likelihood p(y_future,rgb | ξ) [S5].

## Background
It established the paradigm of representing a scene as a continuous volumetric function parameterized by a neural network, which maps 6D coordinates to density and color [G]. The training process typically requires convergence over 100,000 to 300,000 iterations, with each batch processing scale amounting to 192 points/pixel multiplied by 4,096 pixels, necessitating 786,432 MLP queries per iteration [S1, unofficial]. Utilizing a single NVIDIA V100 GPU, the training duration typically requires approximately 1 to 2 days [S1, unofficial]. For rendering, the number of rays per image is set to 762k, requiring 150 to 200 million ray marching and MLP network computations to render a single frame, taking 30s on an NVIDIA V100 GPU [S1, unofficial]. The architecture uses 64 points per ray for coarse scenes and 128 points per ray for fine scenes, totaling 192 ray marching points [S1, unofficial]. The MLP network encodes the 3D coordinate vector into a 60-dimensional vector and processes it through 8 FC layers (where the 5th layer requires re-inputting the 60-dimensional vector), with each layer having 256 channels [S1, unofficial].

## Sources
[S1] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S2] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S3] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S4] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S5] Active Scout: Multi-Target Tracking Using Neural Radiance Fields in Dense Urban Environments, https://doi.org/10.1109/iros58592.2024.10802565, fetched 2026-10-26
