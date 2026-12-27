# Generic Operators

Also called: Bilinear-cubic scene interpolation, Trilinear scene interpolation

## Overview
Generic Operators is a family of low-level imaging transforms used to process discrete volumetric data for visualization [S1]. It sets itself apart from its siblings by providing fundamental scene transformation primitives (interpolation, segmentation, surface detection, and normal estimation) rather than high-level transfer function parameterization [S1].

## Shared principles
The family defines a set of mathematical operators applied to voxel data to generate intermediate representations for rendering [S1]. The operators are categorized by function [S1]:
- **Interpolation ($I$):** Determines values at non-integer coordinates or boundary shapes [S1].
  - $I_r$: Trilinear scene interpolation [S1].
  - $I_l$: Bilinear-cubic scene interpolation [S1].
  - $I_b$: Shape-based binary scene interpolation using city block distance [S1].
  - $I_e$: Shape-based binary scene interpolation using a more accurate approximation to Euclidean distance [S1].
- **Segmentation ($S$):** Discretizes continuous data into binary classes [S1].
  - $S_b$: Segmentation using thresholding [S1].
- **Surface Detection ($B$):** Identifies boundary faces between segmented regions [S1].
  - $B$: Surface detection in binary scenes with integer coordinate for boundary faces [S1].
  - $B'$: Surface detection using a threshold in grey scenes with real coordinate for boundary faces; the face location is computed exactly where the threshold is satisfied in a direction perpendicular to the face [S1].
- **Classification ($C$):** Classification based on voxel density and gradient magnitude [S1].
- **Rendering/Normal Estimation ($R$):** Computes normals or renders surfaces [S1].
  - $R_{n_c}$: Surface rendering using scene space normals estimated from central differences of density at 6 points equally spaced from the center of the boundary face [S1].
  - $R_{n_e}$: Surface rendering using the scene space normal estimation method described in Equations 16 to 19 [S1].
  - $R_{n_v}$: Volume rendering using scene space normals estimated as in $R_{n_e}$ (but from center of voxels) [S1].
- **Filtering/Transform ($F, G$):**
  - $F$: Scene filtering as in Equations 3 and 4 [S1].
  - $G$: Grey transforms as in Equation 30 with 2D distance from boundary in the slice [S1].

## Subtopics

### [Warp Animation](13351-warp-animation.md)
An interactive visualization technique that links two distinct view configurations ($V_1$ and $V_2$) by linearly interpolating the spatial position of data points. It sets itself apart from standard morphing by fixing the shading of points during the transition to maintain visual identity. Choose this when visually tracking patterns while switching between representations like 2D histograms and 3D volume renderings.

### [Probe Sampling](22276-probe-sampling.md)
Calculates a visibility weight for a probe based on the angle between a surface normal, the vector to the probe, and the probe's most prominent spherical harmonic direction, then samples the irradiance probe grid at a given world position and normal to return the final irradiance. It solves the problem of efficiently retrieving view-dependent lighting information by interpolating between discrete probe locations while applying occlusion-based visibility weighting.

## Background
The operators originate from the paper "Imaging transforms for visualizing surfaces and volumes" [S1]. The paper presents a framework for robust structure rendering where complex visualizations are constructed by combining these basic operators [S1]. Methods $R_1$ through $R_6$ utilize these operators to render structures, with $R_4$ and $R_5$ noted as providing quality comparable to high-quality grey-volume rendering techniques [S1]. The operators $I_b$ and $I_e$ specifically address shape-based interpolation for binary scenes, while $B$ and $B'$ handle surface detection for binary and grey scenes respectively [S1].

## Sources
[S1] Imaging transforms for visualizing surfaces and volumes, https://doi.org/10.1007/bf03168529, fetched 2026-10-29
