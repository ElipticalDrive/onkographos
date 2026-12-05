# View-Dependent Representations

Also called: ASG

## Overview
View-dependent representations model the directional variation of radiance at a point, solving the problem of rendering correct colors from arbitrary camera viewpoints [G]. This family differs from directionally invariant RGB by encoding angular information, and from [Octahedral Surface Texture](23219-octahedral-surface-texture.md) by operating in spherical coordinates rather than on surface tangent planes [G].

## Shared principles
All methods in this family represent the view-dependent color function $f(\omega)$, where $\omega$ is the viewing direction, using a set of parameters stored per point [G]. The rendering process evaluates this function at the current viewing direction during ray marching [G]. The core trade-off is between the compactness of the representation (fewer parameters per point) and the ease of optimization via gradient descent [S1].

## Subtopics

### [Spherical Harmonics Per Point](7172-spherical-harmonics-per-point.md)
Uses spherical harmonics basis functions to approximate the view-dependent color [G]. It is the standard baseline for view-dependent effects and generally yields the highest reconstruction quality in tests. Choose it when optimization stability and peak quality are prioritized over memory footprint.

### Spherical Gaussians (SG)
Models view-dependence as a sum of spherical Gaussian lobes [S1]. It sets itself apart by encoding the lobe width inside the length of the mean vector, requiring 25 parameters per point for three lobes and 32 for four lobes [S1]. Choose it when a balance between SH quality and ASG compactness is needed, though it typically underperforms SH in direct tests [S1].

### Anisotropic Spherical Gaussians (ASG)
Extends SG by modeling anisotropic extent using a 6D feature vector representing a rotation matrix per lobe [S1]. This configuration requires only 15 parameters per point for a single lobe, using more than 2× fewer features than SG and reducing overfitting risk [S1]. Choose it when memory efficiency and compactness are critical, accepting the trade-off of significantly harder gradient descent optimization [S1].

## Background
This family of representations is analyzed in the context of Implicit Neural Point Clouds for Radiance Field Rendering [S1]. The study compares these methods against directionally invariant representations, finding that not modeling view-dependence at all produces the worst reconstruction results [S1]. While SH is the most common choice, SG and ASG are evaluated as alternatives, with SH generally performing better in tests despite ASG's theoretical advantages in compactness [S1]. The impact of using one degree less of spherical harmonics is noted to impact quality only on a few scenes [S1].

## Sources
[S1] INPC: Implicit Neural Point Clouds for Radiance Field Rendering, https://doi.org/10.1109/3dv66043.2025.00021, fetched 2026-10-26
