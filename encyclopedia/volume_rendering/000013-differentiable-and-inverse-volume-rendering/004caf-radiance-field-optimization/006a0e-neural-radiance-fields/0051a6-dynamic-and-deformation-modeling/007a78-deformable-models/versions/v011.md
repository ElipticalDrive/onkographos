# Deformable Models
Also called: Active Contour Models, Active Surface Models, Parametric Models

## Overview
Deformable models integrate geometric, physical, dynamic, or statistical parameters to provide laws and constraints for extraction, allowing the process to use available data and fill missing information [S1, unofficial]. They solve the problem of robustly fitting a parametric representation to noisy or incomplete data by iteratively correcting model parameters rather than determining them in a single pass, thereby limiting subjectivity [S1, unofficial]. In dynamic volume rendering, this family models non-rigid motion by warping a static canonical volume, distinguishing itself from rigid transformations or purely temporal fields by explicitly parameterizing the deformation field [G]. It builds on [Dynamic and Deformation Modeling](13664-dynamic-and-deformation-modeling.md) and contrasts with [Deformation Field Parametrization](12731-deformation-field-parametrization.md) and [Dynamic Scene Representation](13340-dynamic-scene-representation.md) [G].

## Shared principles
The fundamental assumption for deformation-based methods is that the dynamic scene can be represented as a static canonical volume $\mathbf{V}_0$ warped by a deformation field $\mathbf{D}$ [G]. For a query point $\mathbf{x}$ at time $t$, the canonical coordinate $\mathbf{x}_0$ is computed as:

$$
\mathbf{x}_0 = \mathbf{D}(\mathbf{x}, t)
$$

The radiance field is then queried as:

$$
\mathbf{V}(\mathbf{x}, t) = \mathbf{V}_0(\mathbf{D}(\mathbf{x}, t))
$$

The rendering integration step remains:

$$
C(r) = \sum_{i=1}^{N} T_i \left( 1 - \exp(-\sigma_i \delta_i) \right) c_i
$$

with $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ [G].

The parameters associated with the model are derived from physical models to limit the subjectivity of the model-data adequacy [S1, unofficial]. The optimal parameters are not determined in a single pass but are corrected iteratively [S1, unofficial].

## Subtopics
**Deformation Field Parametrization**: Defines the mathematical representation of $\mathbf{D}$ (e.g., MLPs, splines, grids) [G]. Chosen when computational efficiency or smoothness constraints are prioritized [G]. [Deformation Field Parametrization](12731-deformation-field-parametrization.md)

**Dynamic Scene Representation**: Focuses on explicit temporal encoding or separate time-dependent fields rather than implicit warping [G]. Chosen for highly dynamic scenes where warping is unstable [G]. [Dynamic Scene Representation](13340-dynamic-scene-representation.md)

**Deformable Neural Radiance Fields (Nerfies)**: Uses a canonical volume warped by a learned deformation field with a time embedding [G]. Chosen for smooth, continuous non-rigid motion like facial expressions [G]. [Deformable Neural Radiance Fields (Nerfies)](13428-deformable-neural-radiance-fields-nerfies.md)

**JointRF Representation**: Learns a joint representation of geometry and appearance across time, often decoupling static and dynamic components [G]. Chosen when static background and dynamic foreground coexist [G]. [JointRF Representation](13660-jointrf-representation.md)

**D-TensoRF**: Extends Tensor Decomposition to dynamic scenes by factorizing the 4D field into spatial and temporal components [G]. Chosen for memory-efficient large-scale dynamic scene capture [G]. [D-TensoRF](13781-d-tensorf.md)

**SE(3) Deformation Field**: Constrains the deformation field to rigid body transformations (rotation and translation) per object/part [G]. Chosen for scenes with articulated or rigidly moving objects rather than continuous deformation [G]. [SE(3) Deformation Field](13996-se-3-deformation-field.md)

## Background
The term "deformable model" was established in the context of segmentation and reconstruction to describe models that integrate geometric, physical, dynamic, or statistical parameters [S1, unofficial]. Early developments distinguished these from boundary representation or constructive solid geometry models, which were deemed less effective for handling arbitrary deformations [S1, unofficial]. Surface models became the most commonly employed deformable models because they are less costly in computation time than purely volumetric models and are better adapted to the boundary approach of segmentation [S1, unofficial]. In the context of neural rendering, this concept has been adapted to warp canonical neural fields, moving from explicit surface extraction to implicit volume deformation [G].

## Sources
[S1] Extraction de surfaces à partir d'images tridimensionnelles : approche discrète et approche par modèle déformable, https://theses.hal.science/tel-00004892v1, fetched 2026-10-26 (unofficial)
