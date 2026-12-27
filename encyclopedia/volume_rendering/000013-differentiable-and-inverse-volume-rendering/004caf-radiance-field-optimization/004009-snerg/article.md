# SNeRG
Also called: Deferred Shading NeRF, SNeRG (Deferred Shading NeRF), Sparse Neural Radiance Fields with View-dependent Effects

## Overview
SNeRG reduces the computational cost of Neural Radiance Fields (NeRF) by decomposing the radiance field into a deferred shading model, limiting Multilayer Perceptron (MLP) evaluations to one per ray [S1]. Unlike standard NeRF which queries view-dependent color for every sample, SNeRG caches diffuse colors and uses a small network for view-dependent effects, enabling real-time rendering [S2, unofficial].

## How it works
**Inputs:** Camera poses, intrinsics, and training images [G].
**Outputs:** Rendered images and an optimized scene representation [G].

**Data Structures:**
1. **Sparse 3D Grid:** Stores density ($\sigma$) and diffuse color ($c_d$) at voxel centers, using a hash map or sparse array for memory efficiency [S1].
2. **3D Texture Atlas:** Caches baked diffuse colors for fast lookup [S2, unofficial].
3. **Feature Vectors ($f$):** Stored per voxel or interpolated, used to modulate view-dependent effects [S1].
4. **Small Network:** A lightweight MLP that takes spatial and directional inputs to output view-dependent color [S2, unofficial].

**Steps:**
1. **Ray Marching:** For each pixel, cast a ray through the scene and use the sparse 3D grid to quickly locate surface boundaries and skip empty space [S2, unofficial].
2. **Sample Query:** For each sample point $x$ along the ray, query its eight neighbors on a low-resolution 3D grid and project $x$ onto three axis-aligned planes to query four neighbors on each high-resolution 2D grid [S1]. Trilinearly interpolate density $\sigma$, diffuse color $c_d$, and feature vectors $f$ from these neighbors [S1].
3. **Deferred Shading:** Compute transmittance $T$ and accumulated density using standard volume rendering integration [G]. The base color is the interpolated diffuse color $c_d$ [S1]. Pass position $x$, features $f$, and view direction $v$ to the small network to compute the final view-dependent color $c$ [G].
4. **Rendering:** Composite the final pixel color using the accumulated transmittance and the view-dependent color $c$ [G].
5. **Optimization:** Minimize the difference between rendered and ground truth images [G]. Apply a sparsity loss to reduce the VRAM usage of sparse voxels [S2, unofficial].

**Formulas:**
The radiance field is decomposed into density $\sigma$, diffuse color $c_d$, and features $f$ [S1].
The final color $C(r)$ for a ray $r$ is:
$$ C(r) = \sum_{i=1}^{N} T_i (1 - e^{-\sigma_i \delta_i}) c_i $$
where $T_i = e^{-\sum_{j=1}^{i-1} \sigma_j \delta_j}$, $\delta_i = x_{i+1} - x_i$ is the distance between adjacent samples, and $c_i$ is the view-dependent color computed by the small network [S1].

**Parameters:**
* Grid resolution: Low-resolution 3D grid for density/color, high-resolution 2D projections for spatial queries [S1].
* Network size: Small MLP for view-dependent effects [S2, unofficial].

**Edge Cases:**
* Sparse grid boundaries require careful handling to avoid artifacts [S2, unofficial].

## Subtopics

### Hierarchical Grid Optimization
Uses hierarchical structures for adaptive resolution; chosen when scene complexity varies significantly across space.

### 3D Gaussian Splatting
Uses explicit Gaussians instead of implicit fields; chosen for rasterization-based real-time rendering.

### VDN-NeRF
View-dependent networks; chosen when explicit view modulation is preferred.

### Planar Reflection-Aware NeRF
Handles reflections; chosen for scenes with glossy or mirror surfaces.

### General Radiance Field (GRF)
Unified representation; chosen for multi-modal scene modeling.

### Neural Illumination Fields (NeIF)
Models lighting separately; chosen for relighting and material editing.

### NeRF-XL Joint Training
Large-scale training; chosen for city-scale or massive datasets.

### Geometry Pseudo Label via Image Warping
Uses warping for geometry; chosen for self-supervised depth estimation.

### Canonical Neural Radiance Field for X-ray Tomography
X-ray specific; chosen for medical or industrial volumetric imaging.

## Operating characteristics
* Time complexity is reduced compared to standard NeRF due to fewer MLP evaluations [S1].
* Memory complexity is reduced via sparse voxels and caching [S2, unofficial].
* Enables real-time view synthesis [S2, unofficial].
* Strengths include fast rendering and memory efficiency [S1][S2, unofficial].
* When to use: real-time applications and large scenes [S2, unofficial].
* When not to use: high-fidelity offline rendering where maximum detail is required [G].

## Background
SNeRG was introduced by Hedman et al. in "Baking Neural Radiance Fields for Real-Time View Synthesis" (ICCV 2021) [S1]. It builds on the original NeRF work which parameterized a radiance field using an MLP [S1]. The method addresses the high computational cost of NeRF by decomposing the radiance field and using deferred shading [S1].

## Sources
[S1] MERF: Memory-Efficient Radiance Fields for Real-time View Synthesis in Unbounded Scenes, https://doi.org/10.1145/3592426, fetched 2026-10-26
[S2] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
