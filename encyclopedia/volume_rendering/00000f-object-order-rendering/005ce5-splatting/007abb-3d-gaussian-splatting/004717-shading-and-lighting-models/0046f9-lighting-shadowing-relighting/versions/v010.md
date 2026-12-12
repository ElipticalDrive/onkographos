# Lighting, Shadowing & Relighting


## Overview
This family defines methods for computing physically accurate illumination, self-shadowing, and relighting for 3D Gaussian Splatting primitives. It addresses the limitation of standard Gaussian Splatting, which typically relies on pre-computed spherical harmonics (SH) for color, making dynamic relighting and accurate self-shadowing structurally impossible [4489-light-space-rasterization-for-t-light.md]. The family distinguishes itself by decoupling material properties from lighting calculations, either through deferred surfel rendering with split-sum integration [4464-ref-gaussian-deferred-surfel-rendering-with-split-sum-ibl.md] or via dedicated light-space rasterization passes for transmittance [4487-3d-gaussian-splatting-self-shadowing-t-light.md].

## Shared principles
All methods in this family operate on 3D Gaussian primitives defined by mean position $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$ (or scale/orientation), opacity $o$, and color/material attributes. The core mechanism involves projecting these 3D primitives into screen space or light space using the Extended WARP (EWA) splatting approximation [11894-lighting-shadowing-relighting.md].

1.  **Projection:** Gaussians are transformed from world space to camera/light space. The 3D covariance $\boldsymbol{\Sigma}$ is projected to 2D screen space $\boldsymbol{\Sigma}_{2D}$ using the Jacobian of the projection transformation [G].
2.  **Rasterization:** The 2D Gaussian is rasterized as an elliptical splat. The alpha value at pixel $(x,y)$ is computed as:
    $$
    \alpha(x,y) = o \cdot \exp\left(-\frac{1}{2} \mathbf{d}^T \boldsymbol{\Sigma}_{2D}^{-1} \mathbf{d}\right)
    $$
    where $\mathbf{d} = [x - \mu_x, y - \mu_y]^T$ [G].
3.  **Sorting:** For correct alpha blending and occlusion, splats must be sorted back-to-front relative to the viewer or light source [Parent].
4.  **Attribute Accumulation:** Material attributes (normals, roughness, etc.) or shadowing factors are accumulated per-pixel using alpha-weighted blending or transmittance accumulation [11894-lighting-shadowing-relighting.md].

## Subtopics

### [Ref-Gaussian Deferred Surfel Rendering with Split-Sum IBL](4464-ref-gaussian-deferred-surfel-rendering-with-split-sum-ibl.md)
A physically based rendering (PBR) method for novel view synthesis and relighting. It solves the problem of blurred reflective details by employing a deferred surfel rendering pipeline. Unlike sibling methods that use simplified shading functions, it decouples geometry from material attributes, accumulating PBR parameters (normal, roughness, reflectance, albedo) in a G-buffer before computing lighting via split-sum environment map integration. Choose this for reflective objects requiring accurate specular highlights and dynamic environment lighting.

### [3D Gaussian Splatting Self-Shadowing (T_light)](4487-3d-gaussian-splatting-self-shadowing-t-light.md)
Calculates self-shadowing transmittance $T_{light}$ for each 3D Gaussian primitive along the sun direction. It differs from siblings by computing transmittance via a dedicated narrow FOV perspective camera rasterization pass that traverses Gaussians in depth order, recording accumulated front transmittance weighted by energy. Choose this for volumetric clouds or scenes requiring accurate self-shadowing from a directional light source.

### [Light Space Rasterization for T_light](4489-light-space-rasterization-for-t-light.md)
Computes front-facing occlusion transmittance for 3D Gaussian primitives along a directional sun direction. It solves the problem of accurate, differentiable shadowing for volumetric clouds, enabling held-out sun relighting. It is distinguished by using a light-space rasterization pass with a narrow FOV perspective camera to approximate parallel rays, providing full continuous gradients and zero expansion by default. Choose this when differentiable shadow gradients are required for training or optimization.

## Background
The methods originate from the need to extend 3D Gaussian Splatting beyond static, emission-based rendering. Standard Gaussian Splatting uses spherical harmonics to encode color, which cannot be easily relit [4489-light-space-rasterization-for-t-light.md]. Ref-Gaussian introduces deferred shading to handle reflections [4464-ref-gaussian-deferred-surfel-rendering-with-split-sum-ibl.md]. Self-shadowing methods like $T_{light}$ were developed to handle occlusion in volumetric representations, moving away from voxel caches to rasterization-based approaches for better gradient continuity [4487-3d-gaussian-splatting-self-shadowing-t-light.md].

