# Neural Relighting


## Overview
Neural Relighting uses neural networks to approximate light transport properties, such as visibility, albedo, and shadowing, to enable the relighting of 3D scenes or objects under new lighting conditions [S1, S2][S3, unofficial]. It addresses the challenge of generating photorealistic images with novel illumination from limited input data, such as single images or multi-view captures, by learning implicit representations of scene appearance and lighting [S1, S4].

## Shared principles
All methods in this family share the core mechanism of evaluating visibility or illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume, based on a light source direction $\mathbf{l}$ or environment [G].

1.  **Visibility/Transmittance Evaluation:** The fundamental operation is determining how much light reaches $\mathbf{p}$ from a source [G]. This involves integrating the extinction coefficient $\sigma_t(\mathbf{x})$ along a path from the source to $\mathbf{p}$ (or vice versa) [G]. The transmittance $T$ is calculated as:
    $$ T = \exp\left(-\int_{\mathbf{p}_{source}}^{\mathbf{p}} \sigma_t(\mathbf{x}) \, d\mathbf{x}\right) $$
    In discrete implementations, this integral is approximated by summing $\sigma_t \cdot \Delta s$ over samples along the ray [G].

2.  **Local Shading Models:** For surface-like appearance in volumes, normals are approximated from the volume gradient $\mathbf{g} = \nabla V$ [G]. Usually, a simple absorption and emission model is used because it is relatively cheap to evaluate and gives good enough results [G].

3.  **Shadowing Approximation:** Shadows are computed by testing occlusion along the direction to the light source [G].

4.  **Ambient Occlusion:** Indirect illumination is approximated by integrating over the hemisphere or using simplified models (e.g., upward ray for sky light) [G]. The ambient contribution $L_{ambient}$ is often modulated by a shadowing factor based on local density:
    $$ L_{ambient} = L_{sky} \cdot \exp(-D_{up}) \cdot AO_{factor} $$
    where $D_{up}$ is the integrated density along an upward ray [G].

## Subtopics

### [Sun-aligned Relighting TensoRF](12275-sun-aligned-relighting-tensorf.md)
SR-TensoRF is a method for outdoor scene relighting and novel view synthesis that eliminates the need for environment maps by using sun direction as a direct input for shadow generation, leveraging TensoRF's efficiency and adding a cubemap for unbounded scenes. It sets itself apart from its sibling [Neural Reflectance and Visibility Fields](22509-neural-reflectance-and-visibility-fields.md) and parent [Neural Relighting](19893-neural-relighting.md) by explicitly disentangling albedo, shadow, and tone, and by replacing the environment map dependency of methods like NeRF-OSR with a direct sun-direction input and a learned cubemap background.

### [Neural Reflectance and Visibility Fields](22509-neural-reflectance-and-visibility-fields.md)
Neural Reflectance and Visibility Fields trains a Multi-Layer Perceptron (MLP) to approximate light source visibility for any input 3D position and 2D incident light direction. It enables the recovery of a scene's relighting model from images with pronounced shadows and self-occlusion effects. The visible light MLP requires only one query per incident light direction.

### RelightNet Baseline
- [S1] A single-image based relighting framework used to produce intrinsic decomposition results, including shading and albedo.

### Neural Lighting Estimation for AR
- [S2] A technique for AR that infers ambient lighting from monocular images in real-time to render synthetic content with photometric accuracy relative to the physical world.
- [S2] Infer ambient lighting from monocular images in real-time, typically by predicting Spherical Harmonics (SH) coefficients.
- [S2] Apply the estimated ambient lighting to render synthetic content.
- [S2] Render cast shadows and specular highlights of virtual objects with perfect photometric accuracy relative to the physical world.
- [S2] Lighting Representation: Spherical Harmonics (SH) coefficients.
- [S2] Referenced in [12, 16].

### Neural Direct-Illumination Renderer
- [S3, unofficial] Renderer that renders direct illumination images of any geometric shape with opaque materials under distant lighting.
- [S3, unofficial] 1. Input screen-space buffer (material, geometric shape, and lighting) into CNN network. 2. CNN learns mapping from pixel buffer to rendered image. 3. NDR predicts shadow map. 4. Combine shadow map with irradiance map to render image.
- [S3, unofficial] Screen-space buffer inputs: Material, Geometric shape, Lighting. Outputs: Shadow map, Irradiance map, Rendered image.

### Multi-Light Reconstruction Benefits
- [S4] Multi-light input enables more accurate reconstructions of lighting compared to single-light input.
- [S4] Single-light novel view synthesis results are slightly better than multi-light results because the single-light model is specifically trained on and can overfit to the same single lighting.
- [S4] Multi-light models achieve better reconstruction and rendering quality under novel lighting conditions compared to single-light models.
- [S4] Multi-light reconstruction recovers more details in normal maps and better shading- and artifact-free albedo maps.
- [S4] Multi-light settings help solve color ambiguity between environmental lighting and object materials.

### General Multi-Light Capture
- [S4] Create three lighting conditions by rendering objects with three unrelated environment maps.
- [S4] Optimize the three lighting conditions separately in the later training process.

## Background
The family draws from inverse rendering and neural radiance fields to decouple scene geometry, material properties, and lighting [S1][S3, unofficial]. Early approaches focused on single-image relighting using intrinsic image decomposition [S1]. Subsequent work extended to multi-view and large-scale urban scenes, leveraging tensor factorizations like TensoRF for efficiency and incorporating learned cubemaps to handle unbounded environments [S1]. Applications include augmented reality, where ambient lighting is inferred from monocular images to render synthetic content with photometric accuracy [S2], and multi-light reconstruction for high-fidelity 3D asset creation [S4].

## Sources
[S1] UrbanIR: Large-Scale Urban Scene Inverse Rendering from a Single Video, https://doi.org/10.1109/3dv66043.2025.00052, fetched 2026-10-30
[S2] Review of Key Technologies and Application Scenarios of Neural Rendering, https://doi.org/10.54254/2755-2721/2026.36116, fetched 2026-10-26
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S4] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
