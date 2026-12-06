# Gaussian and Primitive-Based Representations


## Overview
Gaussian and Primitive-Based Representations replace the global continuous volumetric field of standard NeRF with explicit, differentiable geometric primitives (Gaussians, quadrics, or points) to improve rendering speed and geometric interpretability [G]. Unlike implicit methods that require dense ray sampling, these methods leverage explicit structures to avoid empty space sampling and enable real-time rasterization or efficient local aggregation [G].

## Shared principles

## Subtopics

### [Differentiable Primitive Assembly](13657-differentiable-primitive-assembly.md)
DPA models 3D shapes as an explicit assembly of learnable quadric primitives, utilizing differentiable set-theoretic operations (intersection and union) to compute occupancy [13657-differentiable-primitive-assembly.md]. It distinguishes itself from sibling methods like Gaussian Splatting by using algebraic primitive intersections rather than rasterization, and from Point-NeRF by using structured convex hulls rather than point-based density fields [13657-differentiable-primitive-assembly.md]. Choose this method when compact shape abstraction and test-time adaptation are required.

### [Viewing Direction Gaussian Splatting](14273-viewing-direction-gaussian-splatting.md)
VDGS is a hybrid neural rendering method that combines the explicit geometric representation of 3D Gaussian Splatting (GS) with the view-dependent appearance modeling of Neural Radiance Fields (NeRF) [14273-viewing-direction-gaussian-splatting.md]. It solves the limitation of classical GS, where color and opacity are static per primitive, by using a neural network to modulate opacity (and optionally color) based on the viewing direction, thereby accurately rendering specular reflections, transparency, and glass without increasing training time significantly [14273-viewing-direction-gaussian-splatting.md]. Unlike classical GS, VDGS achieves NeRF-quality view-dependent effects while maintaining the fast training and inference speeds of Gaussian rasterization [14273-viewing-direction-gaussian-splatting.md].

### [Point-NeRF Representation](15538-point-nerf-representation.md)
Point-NeRF is a method that represents a continuous volumetric radiance field using an explicit neural point cloud, avoiding the computational cost of ray sampling in empty space by leveraging classical point clouds that approximate scene geometry [15538-point-nerf-representation.md]. It differs from its sibling [Differentiable Primitive Assembly](13657-differentiable-primitive-assembly.md) by using inverse-distance weighted aggregation of local feature vectors rather than set-theoretic operations, and from [Viewing Direction Gaussian Splatting](14273-viewing-direction-gaussian-splatting.md) by relying on MLP-based regression of density and radiance from point neighborhoods rather than analytic Gaussian splatting [15538-point-nerf-representation.md]. Choose this method when explicit geometry approximation is preferred over dense ray marching.

### [Frequency-Modulated Point Cloud Rendering](15903-frequency-modulated-point-cloud-rendering.md)
Frequency-Modulated Point Cloud Rendering is a pipeline that renders scenes using an explicit point cloud representation enhanced by an Adaptive Frequency Net (AFNet) to modulate implicit radiance signals with local texture frequency encoding [15903-frequency-modulated-point-cloud-rendering.md]. It solves the problem of high-frequency detail reconstruction in point cloud rendering, where standard MLPs suffer from spectral bias towards low-frequency signals [15903-frequency-modulated-point-cloud-rendering.md]. Unlike its siblings, it explicitly predicts per-point frequency and phase parameters via a hypernetwork to adaptively activate features, enabling real-time rendering (39.27 FPS on NeRF-Synthetic) and direct point cloud editing [15903-frequency-modulated-point-cloud-rendering.md]. It is 1700x faster than NeRF and 37x faster than CCNeRF [15903-frequency-modulated-point-cloud-rendering.md].

### GARF
#### definition
- GARF uses Gaussian activations as an effective alternative to positional encoding in NeRF, in conjunction with bundle adjustment for pose estimation [S1].
- It successfully recovers scene representations from unknown camera poses, even in challenging scenes with low-textured regions, making it suitable for real-world applications [S1].

#### step
- Uses Gaussian activations instead of positional encoding [S1].
- Performs bundle adjustment for pose estimation [S1].

#### number
- Successfully recovers scene representations from unknown camera poses in challenging scenes with low-textured regions [S1].

## Background
The shift from implicit to explicit representations in radiance fields emerged to address the computational bottlenecks of volume rendering and the lack of explicit geometric control in standard NeRF [G]. While early NeRF variants relied on dense MLPs, methods like Gaussian Splatting and Point-NeRF introduced explicit primitives to enable real-time rendering [G]. Differentiable Primitive Assembly (DPA) further explored explicit shape abstraction using quadrics [13657-differentiable-primitive-assembly.md]. GARF (April 2022) introduced Gaussian activations as an alternative to positional encoding, specifically targeting pose estimation from unknown camera poses [S1]. These methods collectively form a family of explicit or primitive-based radiance fields that prioritize geometric interpretability and rendering efficiency over the purely implicit continuity of standard NeRF [G].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
