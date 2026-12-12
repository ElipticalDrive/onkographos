# Lighting, Shadowing & Relighting
## Overview
This family defines methods for computing illumination, self-shadowing, and material appearance for 3D Gaussian Splatting primitives [G]. It addresses the limitation of standard 3DGS, which uses view-dependent spherical harmonics for color, by introducing physically based shading, deferred material buffers, and explicit light-space shadowing [G]. It differs from sibling methods by decoupling geometry optimization from material learning (Ref-Gaussian) or explicitly rasterizing in light space for accurate self-occlusion (T_light), rather than relying on simplified view-space approximations [G].
## Shared principles
See [Shading and Lighting Models](11924-shading-and-lighting-models.md) for shared principles.
## Subtopics

### [Ref-Gaussian Deferred Surfel Rendering with Split-Sum IBL](4464-ref-gaussian-deferred-surfel-rendering-with-split-sum-ibl.md)
A physically based rendering method for novel view synthesis and relighting of reflective objects using 2D Gaussian primitives. It solves blurred reflective details and inaccurate material representation inherent in per-Gaussian shading by employing a deferred surfel rendering pipeline with split-sum image-based lighting. Unlike siblings that use simplified shading functions or integrated diffuse lighting, it decouples geometry optimization from material learning, using spherical harmonics for diffuse fitting and a deferred pass to preserve high-frequency specular reflections. Choose it when accurate PBR relighting and high-frequency speculars are required.

### [3D Gaussian Splatting Self-Shadowing (T_light)](4487-3d-gaussian-splatting-self-shadowing-t-light.md)
Calculates the self-shadowing transmittance $T_{light}$ for each 3D Gaussian primitive along a directional sun direction, representing the 'front occlusion transmittance' to model self-shadowing effects in volume rendering. It sets itself apart from sibling methods by explicitly rasterizing in light space to accumulate front-to-back occlusion, rather than relying solely on view-space depth sorting or voxel-based approximations. Choose it when physically plausible self-shadowing for volumetric or dense scenes is needed.

### [Light Space Rasterization for T_light](4489-light-space-rasterization-for-t-light.md)
Computes $T_{light}$, the front-facing occlusion transmittance for each 3D Gaussian along a directional sun direction, enabling physically plausible relighting of volume clouds. It differs from voxel-based fallbacks by providing full continuous gradients and zero expansion by default, avoiding the discretization artifacts and parameter sensitivity associated with grid-based shadowing. Choose it when continuous gradients and zero expansion are required for light-space shadowing.

## Background
Originating from extensions to 3D Gaussian Splatting for physically based rendering and realistic lighting, these methods address the lack of explicit material and shadow modeling in the original 3DGS framework [G]. Ref-Gaussian introduces deferred rendering for reflective objects, while T_light methods enable self-shadowing for volumetric or dense scenes [G].
## Sources
Not given in the sources.
