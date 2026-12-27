# Homogeneous vs Heterogeneous Media
Also called: Spatial variation classification
## Overview
This article defines the classification of participating media based on the spatial invariance of their volumetric parameters, such as density and cross-sections [S1, unofficial]. It distinguishes between homogeneous media, where parameters are constant, and heterogeneous media, where parameters vary with position [S1, unofficial]. This distinction is critical because homogeneity allows for closed-form expressions of radiative transfer components, whereas heterogeneity necessitates procedural descriptions or discretized storage like voxel grids [S1, unofficial].
## Shared principles
The classification relies on the spatial behavior of the medium's optical properties [S1, unofficial]. The primary parameters considered are particle density and scattering/absorption cross-sections [S1, unofficial].

A medium is defined as **homogeneous** if these parameters are spatially invariant across the entire volume [S1, unofficial]. In such cases, the radiative transfer equation simplifies, allowing certain components (such as transmittance) to be expressed in closed form [S1, unofficial].

Conversely, a medium is defined as **inhomogeneous** or **heterogeneous** if the parameters change with position [S1, unofficial]. Modeling heterogeneity traditionally requires one of two approaches:
1. **Procedural description**: Using mathematical functions to define parameter variation on the fly [S1, unofficial].
2. **Discretized storage**: Storing density values in a structured format, such as voxel grids [S1, unofficial].

This choice impacts memory layout and sampling strategies [S1, unofficial].
## Subtopics
## Background
## Sources
[S1] Efficient Many-Light Rendering of Scenes with Participating Media, https://doi.org/10.5445/ir/1000045161, fetched 2026-10-30 (unofficial)
