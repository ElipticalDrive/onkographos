# Shading and Lighting Models


## Overview
This family defines how 3D Gaussian primitives are shaded, illuminated, and composited into a final image [G]. It addresses the limitation of standard 3D Gaussian Splatting, which uses view-dependent spherical harmonics for color, by introducing physically based shading, deferred material buffers, and explicit light-space shadowing [G]. It differs from sibling methods by decoupling geometry optimization from material learning or explicitly rasterizing in light space for accurate self-occlusion, rather than relying on simplified view-space approximations [G].

## Shared principles
All methods in this family operate on 3D Gaussian primitives defined by mean position $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$ (or scale/orientation), opacity $o$, and color/material attributes [G]. The core mechanism involves projecting these 3D primitives into screen space or light space using the Extended WARP (EWA) splatting approximation [G].

1.  **Projection:** Gaussians are transformed from world space to camera/light space [G]. The 3D covariance $\boldsymbol{\Sigma}$ is projected to 2D screen space $\boldsymbol{\Sigma}_{2D}$ using the Jacobian of the projection transformation [G].
2.  **Rasterization:** The 2D Gaussian is rasterized as an elliptical splat [G]. The alpha value at pixel $(x,y)$ is computed as:
    $$
    \alpha(x,y) = o \cdot \exp\left(-\frac{1}{2} \mathbf{d}^T \boldsymbol{\Sigma}_{2D}^{-1} \mathbf{d}\right)
    $$
    where $\mathbf{d} = [x - \mu_x, y - \mu_y]^T$ [G].
3.  **Sorting:** For correct alpha blending and occlusion, splats must be sorted back-to-front relative to the viewer or light source [G].
4.  **Attribute Accumulation:** Material attributes (normals, roughness, etc.) or shadowing factors are accumulated per-pixel using alpha-weighted blending or transmittance accumulation [G].

## Subtopics

### [Analytic-Splatting Forward Shading](3459-analytic-splatting-forward-shading.md)
Computes the 2D Gaussian signal response for a pixel by performing eigendecomposition on the projected covariance matrix, rotating the coordinate system to decouple axes, and applying a conditioned logistic function to approximate the pixel area integral of the Gaussian CDF [G]. It differs from vanilla 3D Gaussian Splatting by providing an anti-aliased approximation of the pixel coverage integral rather than sampling the Gaussian at the pixel center, and it differs from Mip-Splatting by using an analytic integration of the Gaussian CDF instead of pre-filtering the covariance matrix [G].

### [Transparency and Blending Models](9274-transparency-and-blending-models.md)
Defines how 3D Gaussian primitives are composited into a final image by resolving opacity and color accumulation [G]. It solves the problem of correct alpha blending and transmittance calculation in differentiable Gaussian Splatting, where standard EWA splatting approximations can lead to artifacts or incorrect physical modeling [3D Gaussian Splatting](2812-3d-gaussian-splatting.md). The methods differ in their approach to depth ordering: some retain near-to-far sorting for physical accuracy [Analytic Transmittance 3DGS](4440-analytic-transmittance-3dgs.md), others use hybrid depth-peeling for stability [Hybrid Transparency](3294-hybrid-transparency.md), and others employ order-independent techniques to bypass sorting entirely [SparseOIT Rasterizer](7562-sparseoit-rasterizer.md).

### [Lighting, Shadowing & Relighting](11894-lighting-shadowing-relighting.md)
Defines methods for computing illumination, self-shadowing, and material appearance for 3D Gaussian Splatting primitives [G]. It addresses the limitation of standard 3DGS, which uses view-dependent spherical harmonics for color, by introducing physically based shading, deferred material buffers, and explicit light-space shadowing [G]. It differs from sibling methods by decoupling geometry optimization from material learning (Ref-Gaussian) or explicitly rasterizing in light space for accurate self-occlusion (T_light), rather than relying on simplified view-space approximations [G].

## Background
Not given in the sources.

## Sources
