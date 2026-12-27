# Transparency and Blending Models


## Overview
This family defines how 3D Gaussian primitives are composited into a final image by resolving opacity and color accumulation [G]. It solves the problem of correct alpha blending and transmittance calculation in differentiable Gaussian Splatting, where standard EWA splatting approximations can lead to artifacts or incorrect physical modeling [Shading and Lighting Models](11924-shading-and-lighting-models.md). The methods differ in their approach to depth ordering: some retain near-to-far sorting for physical accuracy [Analytic Transmittance 3DGS](4440-analytic-transmittance-3dgs.md), others use hybrid depth-peeling for stability [Hybrid Transparency](3294-hybrid-transparency.md), and others employ order-independent techniques to bypass sorting entirely [SparseOIT Rasterizer](7562-sparseoit-rasterizer.md).

## Shared principles
All methods in this family operate on 3D Gaussian primitives defined by mean position $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$ (or scale/orientation), opacity $o$, and color/material attributes [G]. The core mechanism involves projecting these 3D primitives into screen space or light space using the Extended WARP (EWA) splatting approximation [G].
1. **Projection:** Gaussians are transformed from world space to camera/light space [G].
2. **Rasterization:** The 2D Gaussian is rasterized as an elliptical splat [G].
3. **Sorting:** For correct alpha blending and occlusion, splats must be sorted back-to-front relative to the viewer or light source [Shading and Lighting Models](11924-shading-and-lighting-models.md).
4. **Attribute Accumulation:** Material attributes (normals, roughness, etc.) or shadowing factors are accumulated per-pixel using alpha-weighted blending or transmittance accumulation [G].

## Subtopics

### [Hybrid Transparency](3294-hybrid-transparency.md)
Hybrid Transparency mitigates popping artifacts in 3D Gaussian Splatting by combining depth-ordered alpha blending for the foremost $K$ fragments (the 'core') with order-independent accumulation for the remaining fragments (the 'tail') [3294-hybrid-transparency.md]. Unlike standard 3DGS which uses approximate view-space depth sorting, or StopThePop which employs expensive hierarchical sorting, Hybrid Transparency guarantees correct depth ordering only for the critical front-most contributions while using fast, unsorted blending for the rest [3294-hybrid-transparency.md]. This approach maintains real-time performance and temporal stability, particularly in VR applications, without the overhead of global presorting or ray tracing [3294-hybrid-transparency.md].

### [Analytic Transmittance 3DGS](4440-analytic-transmittance-3dgs.md)
Analytic Transmittance 3DGS replaces the approximate alpha computation of standard 3D Gaussian Splatting (3DGS) with an analytic integration of the volume rendering equation along the camera ray [4440-analytic-transmittance-3dgs.md]. It computes physically accurate transmittance and opacity values without projecting 3D Gaussians to 2D splats, thereby avoiding the linearization and self-occlusion approximations inherent in EWA splatting [4440-analytic-transmittance-3dgs.md]. Unlike Hybrid Transparency which mixes depth peeling with splatting, or SparseOIT Rasterizer which uses order-independent transparency techniques, this method retains the near-to-far sorting of 3DGS but derives exact $\alpha$ values via 1D Gaussian integration, enabling better representation of opaque surfaces and tomography compatibility [4440-analytic-transmittance-3dgs.md].

### [SparseOIT Rasterizer](7562-sparseoit-rasterizer.md)
The SparseOIT Rasterizer computes a weighted blended order-independent transparency (OIT) image and a pre-rendered image simultaneously, eliminating the need for depth sorting of Gaussians [7562-sparseoit-rasterizer.md]. It differs from standard 3DGS rasterization, which requires sorting by distance to camera to correctly accumulate transmittance, by using a blend-and-normalize (BAN) function to approximate correct transparency blending without explicit depth ordering [7562-sparseoit-rasterizer.md]. This approach builds on Transparency and Blending Models and serves as the foundation for Weighted Order-Independent Transparency for 3DGS [7562-sparseoit-rasterizer.md].

## Background
The family originates from the need to improve the visual quality and physical correctness of 3D Gaussian Splatting [Shading and Lighting Models](11924-shading-and-lighting-models.md). Standard 3DGS relies on EWA splatting which approximates volume rendering [G]. Subsequent works introduced analytic integration for better opacity [Analytic Transmittance 3DGS](4440-analytic-transmittance-3dgs.md), hybrid sorting for stability [Hybrid Transparency](3294-hybrid-transparency.md), and OIT for sorting elimination [SparseOIT Rasterizer](7562-sparseoit-rasterizer.md).

## Sources
