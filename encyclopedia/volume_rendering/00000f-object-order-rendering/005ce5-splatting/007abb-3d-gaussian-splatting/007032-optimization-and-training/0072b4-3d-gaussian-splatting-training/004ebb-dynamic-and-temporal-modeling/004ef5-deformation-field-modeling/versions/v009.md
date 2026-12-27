# Deformation Field Modeling

Also called: Dynamic Deformation, Canonical Space Warping, Time-Dependent Coordinate Mapping

## Overview
Deformation Field Modeling addresses the problem of reconstructing and rendering dynamic scenes from static image or video sequences by explicitly modeling the temporal evolution of geometry and appearance [G]. It solves the limitation of static radiance fields by mapping dynamic, time-varying coordinates to a static canonical space where the radiance field is defined [G]. What sets this approach apart from siblings like [Dynamic Object Embedding in Static Scenes](8796-dynamic-object-embedding-in-static-scenes.md) (which isolates motion to specific objects) or [Dynamic 3D Gaussian Splatting](9168-dynamic-3d-gaussian-splatting-katsumata-et-al.md) (which uses explicit parametric functions) is its reliance on a learned implicit function (typically an MLP) to predict continuous displacement vectors or feature transformations, allowing for complex, non-rigid, and global deformations without assuming a specific motion prior [S1].

## Shared principles
The methods in this family share the core mechanisms detailed in [Dynamic and Temporal Modeling](9265-dynamic-and-temporal-modeling.md).

## Subtopics

### [Dynamic Object Embedding in Static Scenes](8796-dynamic-object-embedding-in-static-scenes.md)
This method integrates dynamic advertising objects into static NeRF scenes by ensuring perspective consistency through spatial alignment and joint rendering with alpha blending. It addresses the high computational cost of traditional dynamic NeRFs (e.g., DyNeRF), which require over 100M parameters and independent models per time step, by using a static NeRF for static areas and a lightweight deformation field for dynamic regions. Unlike siblings like Dynamic 3D Gaussian Splatting which may model global dynamics, this approach isolates motion to specific objects, reducing parameters by 95%.

### [Dynamic 3D Gaussian Splatting (Katsumata et al.)](9168-dynamic-3d-gaussian-splatting-katsumata-et-al.md)
Dynamic 3D Gaussian Splatting models dynamic scenes by keeping Gaussian properties (scale, opacity, spherical harmonics) unchanged over time while parameterizing position and orientation as continuous functions of time. It distinguishes itself from implicit deformation networks by using explicit, time-independent Fourier series for position and linear functions for rotation, ensuring temporal continuity and reducing overfitting.

### [Deformation Network (Dynamic)](16182-deformation-network-dynamic.md)
The Deformation Network (Dynamic) models temporal dynamics in 3D Gaussian Splatting by predicting time-dependent deformations for Gaussian attributes. It sets itself apart from sibling methods like Dynamic Object Embedding by applying explicit displacement fields to the Gaussian parameters rather than relying on static scene embeddings or separate dynamic object tracking.

### NeRF with Deformation Fields (Nerfies)
- [S1] A NeRF model built using a deformation field to improve performance in the presence of non-rigid transformations (dynamic scenes).
- [S1] Introduce an additional MLP that maps input observation frame coordinates to deformed canonical coordinates.
- [S1] Add elastic regularization, background regularization, and coarse-to-fine deformation regularization by adaptive masking the positional encoding.

## Background
The concept of deformation fields for dynamic scenes originated with the introduction of Nerfies by Park et al. in November 2020 [S1]. Nerfies introduced an additional MLP to map input observation frame coordinates to deformed canonical coordinates, enabling the reconstruction of non-rigid transformations that baseline NeRFs failed to handle [S1]. This was followed by concurrent work like NerFace (December 2020) and subsequent extensions like HyperNeRF (June 2021) [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
