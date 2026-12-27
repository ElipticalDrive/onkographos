# Rendering and Lighting Pipelines
## Overview
This family defines extensions to the 3D Gaussian Splatting rendering pipeline to support advanced effects such as order-independent transparency, explicit geometry, volumetric lighting, inverse rendering, and physically-based dynamic relighting [G]. While standard 3DGS uses view-dependent spherical harmonic colors and simple alpha blending, these methods diverge by introducing physical parameters (extinction, albedo), explicit primitives (polyhedra), or multi-stage training to decouple geometry from lighting [G].

## Shared principles
All extensions retain the core 3D Gaussian primitive representation and geometric projection pipeline defined in [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) [G]. However, the attribute representation and loss functions diverge significantly from the standard RGB opacity/color model [G]. Standard 3DGS uses view-dependent color $\mathbf{c}_i(\mathbf{d})$ [G]. In radiative and domain-specific variants, this is replaced by view-independent scalar attributes or feature vectors [G].

## Subtopics

### [Duplex-GS](1988-duplex-gs.md)
A dual-hierarchy rendering framework that eliminates popping and transparency artifacts while reducing sorting overhead. It combines alpha-blending with a reformulated Weighted-Sum Rendering (WSR) strategy to achieve real-time order-independent transparency, using cell-level transmittance decay to reintroduce physical constraints and enable early termination.

### [LinPrim Differentiable Rendering Pipeline](2195-linprim-differentiable-rendering-pipeline.md)
A differentiable pipeline that replaces 2D Gaussian kernels with convex polyhedral primitives (octahedra) to enable explicit volumetric rendering via ray-triangle intersections. It computes opacity based on ray path length through the primitive's geometry, allowing gradients to be backpropagated directly through intersection calculations.

### [GsplatVolumeLighting](2203-gsplatvolumelighting.md)
A volume lighting and occlusion technique that ray-marches through a 3D density texture to compute transmittance for shadow and volume occlusion, combined with per-light attenuation and diffuse shading. It extends the standard pipeline by allowing splats to cast and receive shadows from a defined density volume.

### [NeILF Rendering and Loss Calculation](2920-neilf-rendering-and-loss-calculation.md)
A differentiable pipeline that decomposes scene appearance into physically-based diffuse, specular, and ambient components using a Blinn-Phong model. It enables inverse rendering by optimizing material properties and lighting conditions from multi-view images, depth, and normal constraints.

### [4DGS-Volume-Cloud Two-Stage Relighting](4101-4dgs-volume-cloud-two-stage-relighting.md)
A two-stage pipeline for physically parameterized volume clouds designed for real-time dynamic relighting with arbitrary sun directions. Stage 1 trains physical parameters (extinction, albedo) under a single sun direction, while Stage 2 freezes these parameters and trains a global environment network to add sky atmospheric scattering.

### Opacity to Alpha Conversion
Implements a code-level extraction and conversion loop for alpha values to ensure correct opacity handling during the rendering pass [S1, unofficial].

### Alpha Blending for Non-Pinhole Cameras
Adapts the projection strategy for non-pinhole camera models, and after obtaining the 2D Gaussian function values via the adapted projection, performs alpha blending to generate the final image using the standard compositing logic [S2].

## Background
The standard 3D Gaussian Splatting pipeline originates from foundational work on analytic alpha blending and 2D Gaussian projection [G]. Subsequent research has adapted the rendering loop to support specialized domains, including order-independent transparency, explicit geometric primitives, volumetric lighting, inverse rendering, and physically-based dynamic relighting [G]. These extensions are primarily deployed in real-time interactive applications, game engines, and inverse rendering pipelines where standard RGB splatting is insufficient [G].

## Sources
[S1] JSplat, https://github.com/javagl/JSplat, fetched 2026-10-30 (unofficial)
[S2] On the Error Analysis of 3D Gaussian Splatting and an Optimal Projection Strategy, https://doi.org/10.1007/978-3-031-72643-9_15, fetched 2026-10-29
