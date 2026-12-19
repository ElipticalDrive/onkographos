# Precomputed Radiance Transfer
Also called: PRT

## Overview
Precomputed Radiance Transfer (PRT) is a family of rendering techniques that accelerate the evaluation of the radiative transfer equation by precomputing light transport information [G]. It solves the problem of expensive real-time lighting integration by storing transfer functions, flux fields, or neural representations that are queried at runtime [G]. The family encompasses methods ranging from modular cell-based transfer [1249-modular-transfer.md] and baked lighting caches [2169-precomputed-lighting-baking.md] to basis-function reconstructions [14304-real-time-prt-reconstruction-via-zh-rotation.md] and neural emission fields [19209-neural-emission-field.md] [G].

## Shared principles
All methods in this family share the goal of approximating the integral of the radiative transfer equation for multiple scattering orders without solving it iteratively per frame [G]. They typically rely on one or more of the following mechanisms:
1. **Spatial Discretization:** The volume is discretized into a structured grid (voxels, froxels) or a hierarchical structure (octrees, light volumes) to allow efficient spatial queries and interpolation [G].
2. **Precomputation or Caching:** Lighting information (attenuation, visibility, or flux) is precomputed offline or updated incrementally per frame, stored in textures or data structures, and queried at runtime [G].
3. **Dimensionality Reduction:** Directional information is compressed using basis functions (e.g., Spherical Harmonics) or approximated using geometric primitives (e.g., cones, light volumes with blur widths) to reduce the cost of evaluating the scattering integral [G].
4. **Temporal Stability:** Many methods incorporate temporal accumulation (e.g., TAA reprojection) to stabilize noise and reduce per-frame computational load [G].

## Subtopics

### [Modular Transfer](1249-modular-transfer.md)
Modular Transfer (MFT) is a precomputation-based rendering technique for volumetric media with repeated structures, designed to approximate high-order multiple scattering efficiently. It solves the problem of rendering complex, optically thick media with anisotropic scattering by splitting light transport paths into components that are precomputed offline and computed at runtime, making path integrals separable via isotropy and diffuser events. Unlike its sibling [Precomputed Lighting (Baking)](2169-precomputed-lighting-baking.md) which typically bakes lighting into textures or lightmaps, MFT precomputes flux transfer matrices between voxels and patches to handle the "curse of dimensionality" inherent in general light transport by using flux instead of light fields.

### [Precomputed Lighting (Baking)](2169-precomputed-lighting-baking.md)
Precomputed Lighting (Baking) is a volume rendering optimization technique that accelerates the evaluation of the radiative transfer equation by pre-calculating the lighting term ($L_i$) and storing it within the voxel grid, thereby allowing the renderer to skip expensive lighting evaluations during the primary ray-marching pass. Unlike [Precomputed Radiance Transfer](13182-precomputed-radiance-transfer.md), which separates geometry/material response from lighting via transfer functions to support arbitrary dynamic lighting, baking typically ties the precomputed data to specific static light sources and scene configurations, requiring re-baking if the lighting or simulation changes. It is distinguished from [Hybrid Preshading with Postclassification](2171-hybrid-preshading-with-postclassification.md) by its focus on caching the radiance integral itself rather than decoupling classification from shading, and from [Pre-computation](2330-pre-computation.md) by its broader scope of caching direct and indirect intensities rather than just intermediate radiance variables and their derivatives.

### [Real-time PRT Reconstruction via ZH Rotation](14304-real-time-prt-reconstruction-via-zh-rotation.md)
This method reconstructs lighting in real-time by rotating precomputed Precomputed Radiance Transfer (PRT) values, stored in the Zernike Harmonic (ZH) basis, to match the local surface frame, projecting them back into the Spherical Harmonic (SH) basis, and computing the dot product with the lighting environment projected into SH. It sets itself apart from standard PRT by enabling per-pixel rotation of the transfer function on the GPU, allowing for dynamic surface orientations without the prohibitive cost of per-sample SH rotation.

### [Volumetric Fur Rendering with LDPRT](14320-volumetric-fur-rendering-with-ldprt.md)
This method renders realistic microgeometry (specifically fur) with global lighting effects, such as self-shadowing, at real-time frame rates by combining a volumetric fur model with Local, Deformable Precomputed Radiance Transfer (LDPRT). It solves the problem of capturing microgeometric self-shadowing in a volumetric fur model by precomputing light attenuation to each voxel in the fur volume and rendering the volume using shell textures. Unlike general participating media methods, it specifically models the microgeometry of fur hairs using a multi-layered shell approach and defers the conversion of illuminance to luminous exitance to the reconstruction phase, allowing for heterogeneous lighting models.

### [Neural Emission Field](19209-neural-emission-field.md)
Neural Emission Field (NEF) is a precomputed neural representation that eliminates runtime integration for direct illumination from complex, non-trivial emitters by absorbing the receiver-side shading integral into an offline training phase. Unlike proxy methods like [Modular Transfer](1249-modular-transfer.md) or [Precomputed Lighting (Baking)](2169-precomputed-lighting-baking.md) that require runtime integration, and sampling-based approaches like [Real-time PRT Reconstruction via ZH Rotation](14304-real-time-prt-reconstruction-via-zh-rotation.md) or [ReSTIR](21183-ros-gs.md) that incur per-frame sampling costs, NEF reduces shading to a single neural network evaluation per pixel with a cost independent of emitter geometric complexity.

### [PRTGaussian](19768-prtgaussian.md)
PRTGaussian is a real-time relightable novel-view synthesis method that combines 3D Gaussian Splatting for explicit scene representation with Precomputed Radiance Transfer (PRT) for appearance modeling. It solves the problem of efficient, high-quality relighting from multi-view One-Light-At-A-Time (OLAT) data by decoupling geometry and light transport. Unlike implicit representations like NeRF or field-based methods like NRHints, PRTGaussian uses an explicit Gaussian representation that allows for significantly faster training and rendering speeds while maintaining high visual fidelity. It is specifically designed for diffuse materials, approximating light transport using high-order spherical harmonics to balance detail and computational efficiency.

### [ROS-GS](21183-ros-gs.md)
ROS-GS is a two-stage pipeline for efficiently reconstructing relightable outdoor scenes from multi-view images captured under unconstrained lighting conditions, decomposing geometry, texture, and lighting using Gaussian Splatting. It differs from its siblings by explicitly separating high-frequency directional sunlight (modeled via Spherical Gaussians) from low-frequency ambient illumination (modeled via Spherical Harmonics) and using deferred shading to resolve normal variance artifacts inherent in Gaussian splatting, whereas methods like [PRTGaussian](19768-prtgaussian.md) typically bake lighting into per-Gaussian coefficients without explicit directional sun modeling.

#### Modular Cell PRT
Utilize modular cells to precompute transfer, stitching multiple unit cells together and warping them to approximate scene geometry [S1, unofficial]. Radiance is propagated first to cell borders acting as interfaces, then to neighboring cells using precomputed models [S1, unofficial].

## Background
The family includes methods that precompute light transport to accelerate rendering [G]. A notable approach utilizes modular cells to precompute transfer, stitching multiple unit cells together and warping them to approximate scene geometry [S1, unofficial]. This method allows for querying lighting at any location in 3D space and provides consistent lighting between static and dynamic geometry, though it can suffer from high runtime costs if not optimized [S1, unofficial].

## Sources
[S1] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
