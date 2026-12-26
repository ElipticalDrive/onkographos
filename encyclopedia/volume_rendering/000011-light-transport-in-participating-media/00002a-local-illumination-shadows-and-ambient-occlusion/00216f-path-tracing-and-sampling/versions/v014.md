# Path Tracing and Sampling

Also called: パストレーシング

## Overview
Path Tracing and Sampling is a family of Monte Carlo methods for estimating light transport by stochastically sampling light paths that connect a pixel on the camera sensor to an emitter [G]. It solves the rendering equation by accumulating radiance through throughput vectors updated at each surface or volume interaction [G]. It sets itself apart from sibling methods like [Volumetric Path Tracing](1863-volumetric-path-tracing.md) by serving as the foundational unidirectional framework that can be extended with specific volume sampling strategies or surface shading models, rather than being a specialized volume-only integrator [G].

## Shared principles
All methods in this family share the core definitions, mechanisms, and mathematical foundations described in [Light transport in participating media](32-light-transport-in-participating-media.md) [G].

## Subtopics

### [Single Scattering Volume Rendering with Ray Marching](1532-single-scattering-volume-rendering-with-ray-marching.md)
Computes radiance along a camera ray by numerically integrating in-scattering from participating media assuming light scatters only once. It sets itself apart by introducing phase functions to model directional scattering changes and handling multiple light sources with varying density, unlike screen-space god-ray techniques. Choose it when rendering realistic light shafts and volumetric density without the computational cost of multiple scattering.

### [Sphere Light Sampling with Multiple Strategies](2207-sphere-light-sampling-with-multiple-strategies.md)
Calculates direct illumination from a spherical light source using Monte Carlo integration with various sampling strategies. It sets itself apart by supporting multiple sampling modes (e.g., Importance Solid Angle, Importance Surface Area) tailored to sphere lights. Choose it when shading points require accurate direct illumination from spherical light sources.

### [Explicit Path Tracing with Russian Roulette](2209-explicit-path-tracing-with-russian-roulette.md)
Simulates light transport by tracing rays from the camera into a scene, accumulating color contributions from surface interactions until a maximum bounce count or probabilistic termination is met. It sets itself apart by using material albedo to decide path survival and cosine-weighted hemisphere sampling for diffuse bounces. Choose it for surface shading with explicit bounce limits and probabilistic termination.

### [Unidirectional Path Tracing](2558-unidirectional-path-tracing.md)
Estimates light transport by tracing sequences of connected rays from the camera into the scene, handling both surface scattering and volumetric interactions. It sets itself apart as the foundational unidirectional framework that can be extended with specific volume sampling strategies or surface shading models, rather than being a specialized volume-only integrator. Choose it as the base integrator for general path tracing applications.

### [Path Tracing Extension with MIS](3291-path-tracing-extension-with-mis.md)
Extends rays by marching them through sparse voxels, shading intersections using albedo and normal, and generating new ray directions using Multiple Importance Sampling between sun disk and cosine-weighted hemisphere sampling. It sets itself apart by decoupling the accumulation buffer from the pixel grid, enabling spatial averaging of radiance estimates across hash buckets. Choose it for sparse voxel path tracing with MIS.

### [Path Tracing with Volume Interaction](3320-path-tracing-with-volume-interaction.md)
Handles both surface and participating media intersections within a single unified framework, using Russian Roulette for path termination and a power heuristic for light sampling. It sets itself apart by dynamically deciding at each volume intersection whether to treat the interaction as a surface or isotropic scattering based on local density gradients, supporting multiple scattering. Choose it for complex volumetric effects without requiring separate rendering passes for solids and media.

### [Motion Blur](6441-motion-blur.md)
Simulates the integration of radiance over a finite shutter interval. It sets itself apart by sampling a different time instance per ray in path tracing, resulting in natural motion blur compared to static rendering. Choose it when rendering motion blur in path tracing.

### [Differentiable Shadow Kernel Sampling via Normal Distribution](8431-differentiable-shadow-kernel-sampling-via-normal-distributio.md)
Enables differentiable path tracing by importance sampling shadow offsets using a Normal distribution kernel in parameter space. It sets itself apart by analytically deriving an Inverse CDF to sample offsets that respect the probabilistic structure of the kernel. Choose it for differentiable rendering with soft shadows.

### [IADDF Path Tracing](9294-iaddf-path-tracing.md)
Solves the classical rendering equation using Intrinsic Appearance Models driven by Probabilistic Directed Distance Fields. It traces rays backwards from the eye to light sources, utilizing the DDF to find surface intersections and material/illumination fields to compute radiance. It sets itself apart by treating geometry, appearance, and illumination as unified differentiable fields within a stochastic path tracing framework. Choose it for differentiable rendering with implicit fields.

### [Transmitted Caustic Estimation via Local Space Path Tracing](14540-transmitted-caustic-estimation-via-local-space-path-tracing.md)
Provides an unbiased estimator for transmitted caustics through glass panels characterized by surface perturbations, bubbles, and heterogeneous refractive index. It sets itself apart by transforming path endpoints into a local panel space to estimate caustics, unlike bidirectional methods. Choose it for efficient caustic sampling in complex, non-planar glass geometries.

### Tree-based Edge Sampling for Secondary Visibility
Samples edges for secondary visibility (shadow, reflection, global illumination) where the viewpoint is a shading point, analogous to many-lights sampling [S2]. It sets itself apart by building a tree data structure over geometric edges and rejecting nodes containing only non-silhouette edges during traversal [S2]. Choose it for efficient secondary visibility sampling [S2].

### Light Transport via Path Reversibility and Density Sampling
Calculates shading values for points in a scene by computing the probability of light rays from a source reaching the point and the probability of camera rays intersecting that point, leveraging light path reversibility [S3]. It sets itself apart by selecting high-density points and applying the same sampling procedure from both the light source and camera origin to compute shading vectors [S3]. Choose it for shading-guided synthesis [S3].

## Background
Path tracing originated in 1986 when James Kajiya introduced the "Rendering Equation," proposing a framework to uniformly describe natural light transport [S1, unofficial]. Kajiya treated light reflection as Monte Carlo integration based on probability distributions, comprehensively solving complex indirect lighting, soft shadows, and color bleeding [S1, unofficial]. It was improved in the 1990s by Eric Veach and others, increasing its practicality [S1, unofficial]. From the late 2000s, it became the standard method in major renderers such as Pixar's RenderMan, Blender Cycles, and Arnold [S1, unofficial]. Recently, NVIDIA's AI denoising technologies have made real-time applications realistic [S1, unofficial]. It is used as a pillar of physically based rendering (PBR) [S1, unofficial].

## Sources
[S1] 3Dレンダリング方式についてchatGPTに聞いてみた｜ほねぷー, https://note.com/honepoo/n/nc610518091f7, fetched 2026-10-30 (unofficial)
[S2] Physics-based differentiable rendering, https://doi.org/10.1145/3388769.3407454, fetched 2026-10-29
[S3] NeRF Synthesis with Shading Guidance, https://link.springer.com/chapter/10.1007/978-981-99-9666-7_16, fetched 2026-10-26
