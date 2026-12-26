# Mesh-based Initialization


## Overview
Mesh-based initialization converts a polygonal mesh into 3D Gaussian splats to provide a geometric prior for optimization or rendering. It leverages the explicit nature of Gaussians to support user-guided generation [S1] or scene-level inverse rendering [S2], differing from volumetric or learning-based siblings by deriving positions directly from continuous surface geometry.

## Shared principles
The core mechanism initializes Gaussian positions on or near a proxy mesh surface [S1, S2]. Orientation and scale are typically aligned with local surface geometry to represent the surface as flat or slightly thickened primitives [G]. This approach exploits the explicit nature of 3D Gaussian Splatting, allowing direct integration with existing mesh processing pipelines [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Not given in the sources.
```

## Subtopics

### [Gaussian-Centric Binding](19104-gaussian-centric-binding.md)
A training-free strategy for associating 3D Gaussians with a proxy mesh to enable deformation transfer, eliminating the need for retraining and reducing sensitivity to mesh topology defects. Unlike mesh-centric strategies that require an "initialization-then-training" workflow with geometric constraints, this method leverages existing training camera rays to bind Gaussians directly to mesh faces via spatial association. It is chosen when unified manipulation of mesh and 3DGS is required without retraining costs or topological sensitivity. [Gaussian-Centric Binding](19104-gaussian-centric-binding.md)

### User-Guided Generation Initialization
- **Definition**: A technique for initializing 3D Gaussian Splatting from user-provided 3D shapes to guide text-to-3D generation, leveraging the explicit nature of Gaussians [S1].
- **Step**: Generate initial points by uniformly sampling points on the surface of the provided user mesh [S1].
- **Parameter**: Set the position learning rate to a relatively small value to better preserve the user's desired geometric shape during optimization [S1].
- **Comparison**: Outperforms Latent-NeRF and Fantasia3D in both geometry and texture quality while mostly maintaining the user-provided geometric prior [S1].

### GeoSplatting with Existing Mesh Initialization
- **Definition**: An extension to GeoSplatting that initializes the optimization process with an existing triangle mesh (e.g., from NeuS or GOF) instead of building geometry from scratch, circumventing isosurface resolution limits and mask dependencies [S2].
- **Step**: Extract a triangle mesh from multi-view images using methods like NeuS or GOF [S2]. Convert the initial mesh into Gaussian points via MGadapter [S2]. Follow the remaining steps of the standard GeoSplatting pipeline [S2]. Refine the initial mesh through gradients derived from 3DGS rendering, leveraging the differentiable nature of MGadapter [S2].
- **Pitfall**: This two-stage extension is not applicable to specular objects because surface reconstruction methods lack effective PBR modeling, leading to noisy meshes that GeoSplatting cannot rectify [S2].
- **Comparison**: Unlike the standard pipeline which uses isosurfaces (limited by resolution and mask dependencies), this method extends applicability to scene-level inverse rendering and avoids those specific limitations [S2].

### Mesh-to-Splat Conversion Pipeline
- **Definition**: A pipeline that loads a polygonal mesh and converts it into a set of 3D Gaussian splats for rendering [S3, unofficial].
- **Step**: Invoke `mesh_to_splat(mesh, params.options, progress_callback)` to generate the Gaussian point cloud [S3, unofficial]. Iterate over output targets and save each generated splat using `saveSplat` with `RadExportMode::Stream` and SSOG options [S3, unofficial].
- **Pitfall**: If the input file is not a mesh, or if `mesh_to_splat` returns an error, log the failure and abort the pipeline [S3, unofficial].

## Background
Mesh-based initialization has emerged as a critical component in advanced Gaussian Splatting applications where geometric priors are valuable [G]. It was notably adopted in works such as G SGEN for user-guided text-to-3D generation [S1] and GeoSplatting for physically-based inverse rendering [S2]. The approach allows for the integration of traditional computer graphics assets (meshes) with differentiable rendering frameworks, enabling hybrid workflows [G].

## Sources
[S1] Text-to-3D using Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.02022, fetched 2026-10-26
[S2] GeoSplatting: Towards Geometry Guided Gaussian Splatting for Physically-Based Inverse Rendering, https://doi.org/10.1109/ICCV51701.2025.02692, fetched 2026-10-30
[S3] MrNeRF/LichtFeld-Studio, https://github.com/MrNeRF/LichtFeld-Studio, fetched 2026-10-27 (unofficial)
