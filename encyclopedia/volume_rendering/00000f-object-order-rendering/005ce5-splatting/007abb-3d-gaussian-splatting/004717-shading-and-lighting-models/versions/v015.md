# Shading and Lighting Models
## Overview
This family defines how illumination, material properties, and opacity are computed for 3D Gaussian primitives during the rendering pass [G]. It addresses the limitation of standard 3D Gaussian Splatting, which typically relies on pre-computed spherical harmonics for color, making dynamic relighting and accurate self-shadowing structurally impossible [G]. The methods differ in their approach to handling light transport: some provide anti-aliased forward shading approximations [3459-analytic-splatting-forward-shading.md], others define robust transparency and blending compositing [9274-transparency-and-blending-models.md], and others decouple material properties from lighting calculations for deferred or light-space rendering [11894-lighting-shadowing-relighting.md].

## Shared principles
All methods operate on 3D Gaussian primitives defined by mean position $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$, opacity $o$, and color/material attributes [G]. The core mechanism projects these 3D primitives into screen or light space using the Extended WARP (EWA) splatting approximation [G].
1. **Projection:** Gaussians are transformed from world space to camera/light space. The 3D covariance $\boldsymbol{\Sigma}$ is projected to 2D screen space $\boldsymbol{\Sigma}_{2D}$ using the Jacobian of the projection transformation [G].
2. **Rasterization:** The 2D Gaussian is rasterized as an elliptical splat. The alpha value at pixel $(x,y)$ is computed as:
$$
\alpha(x,y) = o \cdot \exp\left(-\frac{1}{2} \mathbf{d}^T \boldsymbol{\Sigma}_{2D}^{-1} \mathbf{d}\right)
$$
where $\mathbf{d} = [x - \mu_x, y - \mu_y]^T$ [G].
3. **Sorting:** For correct alpha blending and occlusion, splats must be sorted back-to-front relative to the viewer or light source [Parent].
4. **Attribute Accumulation:** Material attributes (normals, roughness, etc.) or shadowing factors are accumulated per-pixel using alpha-weighted blending or transmittance accumulation [G].

## Subtopics

### [Analytic-Splatting Forward Shading](3459-analytic-splatting-forward-shading.md)
Computes the 2D Gaussian signal response for a pixel by performing eigendecomposition on the projected covariance matrix, rotating the coordinate system to decouple axes, and applying a conditioned logistic function to approximate the pixel area integral of the Gaussian CDF. It differs from vanilla 3D Gaussian Splatting by providing an anti-aliased approximation of the pixel coverage integral rather than sampling the Gaussian at the pixel center, and it differs from Mip-Splatting by using an analytic integration of the Gaussian CDF instead of pre-filtering the covariance matrix. Choose it when high-quality anti-aliasing is required without pre-filtering artifacts.

### [Transparency and Blending Models](9274-transparency-and-blending-models.md)
Defines how 3D Gaussian primitives are composited into a final image by resolving opacity and color accumulation. It solves the problem of correct alpha blending and transmittance calculation in differentiable Gaussian Splatting, where standard EWA splatting approximations can lead to artifacts or incorrect physical modeling [Parent]. The methods differ in their approach to depth ordering: some retain near-to-far sorting for physical accuracy [4440-analytic-transmittance-3dgs.md], others use hybrid depth-peeling for stability [3294-hybrid-transparency.md], and others employ order-independent techniques to bypass sorting entirely [7562-sparseoit-rasterizer.md]. Choose it when accurate transparency or complex occlusion is needed.

### [Lighting, Shadowing & Relighting](11894-lighting-shadowing-relighting.md)
Defines methods for computing physically accurate illumination, self-shadowing, and relighting for 3D Gaussian Splatting primitives. It addresses the limitation of standard Gaussian Splatting, which typically relies on pre-computed spherical harmonics (SH) for color, making dynamic relighting and accurate self-shadowing structurally impossible [4489-light-space-rasterization-for-t-light.md]. The family distinguishes itself by decoupling material properties from lighting calculations, either through deferred surfel rendering with split-sum integration [4464-ref-gaussian-deferred-surfel-rendering-with-split-sum-ibl.md] or via dedicated light-space rasterization passes for transmittance [4487-3d-gaussian-splatting-self-shadowing-t-light.md]. Choose it when dynamic lighting or accurate self-shadowing is required.

## Background
Origin: The standard 3D Gaussian Splatting method [Parent] uses spherical harmonics for view-dependent color, which prevents dynamic lighting changes [G]. Subsequent works in this family, such as those addressing relighting [11894-lighting-shadowing-relighting.md] and analytic shading [3459-analytic-splatting-forward-shading.md], emerged to enable physically based rendering and dynamic illumination within the Gaussian Splatting framework [G].

## Sources
