# BRDF and Relighting Extensions

Also called: Physically-based 3D Gaussian Splatting, Inverse Rendering with Gaussians, Relightable 3D Gaussian

## Overview
BRDF and Relighting Extensions modify the standard 3D Gaussian Splatting [2812-3d-gaussian-splatting.md] rendering pipeline to support physically based rendering (PBR) and dynamic relighting [G]. Standard 3DGS bakes lighting into view-dependent spherical harmonic coefficients, limiting performance on reflective surfaces and preventing novel illumination [S1, unofficial][S2, unofficial]. These extensions decompose geometry, material, and lighting, allowing for the synthesis of dynamic specular shading and the regression of physical attributes or light reflection weights [S1, unofficial][S2, unofficial]. They address the limitation of emission-absorption models by assigning per-Gaussian physical attributes (albedo, roughness, normal) and evaluating BRDFs at render time [S1, unofficial][S2, unofficial].

## How it works
The method retains the core 3D Gaussian primitive representation [2812-3d-gaussian-splatting.md] but replaces the standard RGB opacity/color attributes with physical parameters [G]. The rendering pipeline is often deferred to handle complex lighting integrations [S2, unofficial].

**Inputs and Outputs:**
*   **Inputs:** A set of $M$ 3D Gaussians $\mathcal{G} = \{G_i\}_{i=1}^M$ with geometric parameters ($\mathbf{p}_i, \mathbf{R}_i, \mathbf{S}_i$) and physical attributes (albedo $\mathbf{a}_i$, roughness $\alpha_i$, normal $\mathbf{n}_i$, metalness $m_i$) [G]. An environment map or light source definition is required for relighting [G].
*   **Outputs:** A rendered image with correct specular reflections under the specified illumination [G].

**Data Structures:**
Each Gaussian $G_i$ stores:
*   $\mathbf{p}_i \in \mathbb{R}^3$: Position.
*   $\mathbf{R}_i \in \mathbb{R}^{3 \times 3}$: Rotation.
*   $\mathbf{S}_i \in \mathbb{R}^{3 \times 3}$: Scale.
*   $\mathbf{a}_i \in \mathbb{R}^3$: Albedo (base color), clamped to $[0, 1]$ [S2, unofficial].
*   $\alpha_i \in \mathbb{R}$: Roughness, scaled/shifted to $[0.09, 1]$ to prevent exceedingly strong specular reflectance [S2, unofficial].
*   $m_i \in \mathbb{R}$: Metalness, clamped to $[0, 1]$ [S2, unofficial].
*   $\mathbf{n}_i \in \mathbb{R}^3$: Surface normal, derived from the Gaussian covariance or optimized directly [G].
*   Optional: Indirect illumination coefficients (e.g., SH coefficients) [S2, unofficial].

**Rendering Steps:**
1.  **Projection:** Transform 3D Gaussians into camera space. Compute the projected 2D covariance $\mathbf{\hat{\Sigma}}_i$ using the Jacobian $J$ of the affine projection approximation and the rotation part $W$ of the extrinsic matrix:
    $$ \mathbf{\hat{\Sigma}}_i = J W \mathbf{\Sigma}_i W^T J^T $$
    where $\mathbf{\Sigma}_i = \mathbf{R}_i \mathbf{S}_i \mathbf{S}_i^\top \mathbf{R}_i^\top$ [G].
2.  **Rasterization:** Sort Gaussians by depth. For each pixel, accumulate contributions from overlapping Gaussians using alpha blending [G].
3.  **BRDF Evaluation:** For each Gaussian $G_i$ contributing to a pixel, evaluate the BRDF.
    *   If physical attributes are available, use a simplified Disney principle-based BRDF model [S1, unofficial].
    *   Calculate the Normal Distribution Function (NDF) $D$, Fresnel term $F$, and Geometry term $G$ using Neilf's formula [S1, unofficial].
    *   The reflected radiance $L_o$ is computed by integrating the incident light $L_i$ over the hemisphere $\Omega$:
        $$ L_o(\mathbf{x}, \mathbf{v}) = \int_\Omega f_r(\mathbf{x}, \mathbf{v}, \mathbf{l}) L_i(\mathbf{l}) (\mathbf{n} \cdot \mathbf{l}) d\mathbf{l} $$
        where $f_r$ is the BRDF derived from $\mathbf{a}_i, \alpha_i, m_i$ [S1, unofficial][S2, unofficial].
    *   If physical attributes are lacking, use MLPs or LSTMs to regress a light reflection weight directly from incident and outgoing directions [S1, unofficial].
4.  **Lighting Integration:**
    *   **Direct Lighting:** Sample light directions. Use Fibonacci sampling for random incoming light during training [S2, unofficial]. For relighting, adopt Multiple Importance Sampling (MIS) by casting equal amounts of light importance rays and GGX importance rays [S2, unofficial].
    *   **Indirect Lighting:** Store indirect illumination as SH coefficients [S2, unofficial].
5.  **Denoising:** Apply a non-parametric bilateral denoiser to the PBR result to cope with low samples per point (spp), enabling real-time rendering [S2, unofficial].

**Parameters:**
*   **Roughness Range:** $[0.09, 1]$ [S2, unofficial].
*   **Samples per Pixel (spp):** 64 spp used for real-time rendering with denoiser, compared to 1,024 spp for voxel grid-based methods [S2, unofficial].
*   **Training Steps:** PBR training typically runs for 10k steps, taking approximately 30 minutes on an NVIDIA RTX 4090 [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Highlight Loss:** Direct training of reflection weights without physical constraints may lead to a loss of highlight information [S1, unofficial].
*   **Mitigation:** Apply a brightening operation to training images: multiply pixels with gray values surpassing a threshold by a brightness coefficient [S1, unofficial].
*   **Geometry Degeneration:** Imperfect surface mesh quality and large gradients in HDR space during PBR training can cause dramatic position shifts in some vertices, impairing visibility [S2, unofficial].

## Subtopics

### [3D Gaussian Splatting with BRDF Embedding](1174-3d-gaussian-splatting-with-brdf-embedding.md)
Extends 3DGS by embedding physically based rendering parameters into each Gaussian primitive, enabling per-point BRDF evaluation and dynamic relighting. It addresses the limitation of standard 3DGS, which uses an emission-absorption model that bakes lighting conditions into spherical harmonics coefficients, thereby limiting performance on highly reflective surfaces and preventing relighting. It is distinguished from sibling methods like [GaussianShader](8013-gaussianshader-material-model.md) by its specific embedding of incident lighting alongside material properties.

### [3D Gaussian Splatting with Reflection and Relighting](5873-3d-gaussian-splatting-with-reflection-and-relighting.md)
Extends 3DGS by incorporating classical PBR concepts to address limitations with highly reflective surfaces and enable relighting under novel illumination. Unlike standard 3DGS, which bakes lighting into spherical harmonics via an emission-absorption model, this approach decomposes geometry, material, and lighting, allowing for dynamic specular shading synthesis. It distinguishes itself from NeRF-based PBR methods by leveraging the Gaussian kernel’s natural normal estimation, avoiding the time-consuming training and slow rendering speeds associated with gradient-based normal estimation in volumetric representations.

### [Relightable 3D Gaussian](6001-relightable-3d-gaussian.md)
A rendering method that extends 3D Gaussian Splatting by assigning per-Gaussian BRDF parameters (albedo, roughness, normal) and precomputed visibility for shadows. It differs from standard 3D Gaussian Splatting by enabling dynamic relighting, setting it apart from siblings like [3D Gaussian Splatting with BRDF Embedding](1174-3d-gaussian-splatting-with-brdf-embedding.md) and [Inverse Rendering with Gaussians (GS-IR / GIR)](6153-inverse-rendering-with-gaussians-gs-ir-gir.md).

### [Inverse Rendering with Gaussians (GS-IR / GIR)](6153-inverse-rendering-with-gaussians-gs-ir-gir.md)
Employs 3DGS inverse rendering techniques to accurately estimate details such as material properties and lighting conditions. It solves the problem of recovering physically plausible scene parameters (geometry, BRDF, illumination) from images by jointly optimizing Gaussian geometry and an environment light probe. What sets it apart from its siblings is its use of a split-sum approximation to handle indirect light, allowing it to model inter-reflections more accurately than methods relying solely on simplified direct-light equations or learned light approximations.

### [GaussianShader Material Model](8013-gaussianshader-material-model.md)
Enhances 3DGS by incorporating trainable material parameters—diffuse color, specular intensity, roughness, and surface normal—alongside a global environment map to enable PBR. It distinguishes itself from standard 3DGS by binding these material properties directly to the Gaussian kernels, allowing for the accurate modeling of specular reflections and complex lighting interactions that standard opacity-based splatting cannot capture.

### [BRDF-SMAE](12538-brdf-smae.md)
A method for spatially varying BRDF decomposition that encodes a single BRDF per point in a neural volume, enabling the representation of complex material variations across a scene. It distinguishes itself from sibling methods like [3D Gaussian Splatting with BRDF Embedding](1174-3d-gaussian-splatting-with-brdf-embedding.md) by explicitly enforcing a smooth latent space through an auto-encoder architecture, rather than storing raw or embedded parameters directly. This approach solves the problem of noisy or inconsistent material estimation by ensuring that nearby points with similar appearances share similar latent representations.

### Deferred Rendering Pipeline for Phys3DGS
A rendering pipeline used to train PBR parameters, involving multiple importance sampling for light rays and post-processing denoising [S2, unofficial]. Light sampling uses Fibonacci sampling for random incoming light during training. For relighting, it adopts NVDiffrecMC’s multiple importance sampling by casting an equal amount of light importance rays and GGX importance rays [S2, unofficial]. A non-parametric bilateral denoiser is applied to the PBR result to cope with low samples per point (spp), enabling real-time rendering [S2, unofficial]. It uses 64 spp for real-time rendering with denoiser, compared to 1,024 spp for voxel grid-based methods [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering is real-time capable with denoising (64 spp) [S2, unofficial]. Training PBR parameters takes approximately 30 minutes for 10k steps on an NVIDIA RTX 4090 [S2, unofficial].
*   **Memory Complexity:** Increases due to the storage of additional per-Gaussian attributes (albedo, roughness, normal, metalness, indirect SH coefficients) compared to standard 3DGS [S2, unofficial].
*   **Strengths:** Enables dynamic relighting and accurate specular reflections; leverages natural normal estimation from Gaussians, avoiding slow volumetric gradient estimation; real-time rendering with denoising [S2, unofficial].
*   **Limitations:** Sensitive to geometry degeneration during PBR training in HDR space [S2, unofficial]; direct training of reflection weights without physical constraints can lose highlight information [S1, unofficial].
*   **When to Use:** When dynamic relighting, physically accurate materials, or inverse rendering (material/light recovery) is required [G].
*   **When Not to Use:** When only novel view synthesis under fixed lighting is needed, or when computational resources for PBR training are insufficient [G].

## Background
Originating from the need to overcome the lighting-baked limitations of standard 3D Gaussian Splatting [2812-3d-gaussian-splatting.md], these extensions integrate concepts from physically based rendering and inverse rendering [G]. Key developments include Phys3DGS [S2, unofficial] and STensoRRF [S1, unofficial], which adapt Gaussian primitives to store and evaluate BRDFs or regression weights. The field has evolved to include split-sum approximations for indirect lighting [S2, unofficial] and deferred rendering pipelines for stable PBR training [S2, unofficial].

## Sources
[S1] STensoRRF:Tensorial able Relighting Radiance Field for Single-Tensor Scene Representation, https://doi.org/10.20944/preprints202401.1085.v1, fetched 2026-10-30 (unofficial)
[S2] Phys3DGS: Physically-based 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2409.10335, fetched 2026-10-26 (unofficial)
