# Dynamic Scene Representation

Also called: /BC$+DE?F, Dynamic Radiance Fields

## Overview
Dynamic Scene Representation refers to methods that extend static radiance fields to model 4D scenes (3D space + time) by training neural models on successive video frames [S1]. It solves the problem of rendering novel views of dynamic scenes, addressing temporary occlusions and increasing temporal homogeneity through temporal redundancy [S1]. Unlike static methods, it explicitly incorporates the temporal dimension, often by warping a canonical static volume or encoding time-dependent latent features [S1].

## Shared principles
Builds on [Neural Radiance Fields](4972-neural-radiance-fields.md), which provides the differentiable forward rendering operator and gradient propagation through integration steps [G]. The core mechanism is the evaluation of the volume rendering equation and the computation of gradients with respect to scene parameters (density, geometry, transfer functions, camera poses) [G].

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

## Subtopics

### [DyNeRF](7274-dynerf.md)
DyNeRF is a method for representing dynamic volumetric videos using a neural radiance field parameterized by temporal latent codes rather than direct time inputs. It solves the problem of modeling complex scene motion and appearance changes compactly by encoding these dynamics into learned latent vectors. Unlike sibling methods that may use explicit time conditioning, DyNeRF encodes motion and appearance changes through learned latent codes. It differs from [D-NeRF](12734-neural-rendering-of-variable-scenes.md) by not decomposing the scene into a static canonical space and a deformation field.

### [Neural Rendering of Variable Scenes](12734-neural-rendering-of-variable-scenes.md)
Neural Rendering of Variable Scenes refers to methods that explicitly incorporate scene variation into the training phase by encoding predefined ranges of dynamic scene elements into a structured representation, typically a vector. Unlike Neural Irradiance Volumes (NIV) which generalize to unseen configurations without retraining, these methods learn a surface radiance field for all possible permutations of scene variables. They are distinguished by their ability to model higher-order interactions between dynamic objects and the static scene, potentially achieving rendering errors below the theoretical lower bound of static irradiance volumes as capacity increases.

### [Explicit 4D Gaussian Splatting](14584-explicit-4d-gaussian-splatting.md)
Explicit 4D Gaussian Splatting (Ex4DGS) is a dynamic scene representation method that achieves memory efficiency and high rendering speeds by separating 3D Gaussians into static and dynamic categories and explicitly interpolating the state of dynamic Gaussians at sparse keyframes. Unlike implicit deformation fields or continuous trajectory functions, Ex4DGS stores explicit position, rotation, and opacity data only at keyframes, using polynomial and spherical interpolators to reconstruct continuous motion, thereby avoiding the memory overhead of multiple primitives for occluded objects. It builds on [Dynamic Scene Representation](13340-dynamic-scene-representation.md) by providing a fully explicit temporal parameterization that supports differentiable rasterization without auxiliary encoding modules.

### [Gaussian Deformation Field (GauFRe)](15458-gaussian-deformation-field-gaufre.md)
Gaussian Deformation Field (GauFRe) is a dynamic scene representation that augments 3D Gaussian Splatting with a time-conditioned forward-warping deformation field. Unlike NeRF-based methods that use backward warps to query canonical space from spatio-temporal coordinates, GauFRe stores Gaussians in a canonical space and uses a neural field to output deformed attributes for each time step $t$. It distinguishes itself from sibling methods by explicitly separating the scene into static and deformable components and modeling non-rigid deformations (including scaling) via a forward-warping mechanism, enabling real-time rendering speeds while maintaining high reconstruction quality.

### [Light-weight 4D Gaussian Splatting (LGS)](15777-light-weight-4d-gaussian-splatting-lgs.md)
Light-weight 4D Gaussian Splatting (LGS) is a method for efficient reconstruction and real-time rendering of dynamic scenes, specifically designed for surgical endoscopy. It addresses the high memory consumption and computational cost of standard 4D Gaussian Splatting by combining Deformation-Aware Pruning (DAP), Gaussian-Attribute Pruning (GAP), and Feature Field Condensation (FFC). Unlike sibling methods such as [Explicit 4D Gaussian Splatting](14584-explicit-4d-gaussian-splatting.md) which may retain full attribute dimensions, LGS explicitly prunes redundant Gaussian quantities and compresses the spatial-temporal feature field to achieve model sizes comparable to NeRF-based methods while maintaining the rendering speed of Gaussian Splatting.

### Generalizable Dynamic Neural Radiance Field
A neural radiance field that takes transformed 3D location, view direction, and aggregated features as input to predict volume density and color [S3].

### LEV
LEV is a method that uses a level-based or hierarchical structure to accelerate neural field evaluation in dynamic 3D human reconstruction, specifically targeting the optimization of dynamic scene representation [S2, unofficial].

### GHIC$+DE?F
GHIC$+DE?F is a method variant used in dynamic scene representation, compared with /BC$+DE?F [S2, unofficial].

## Background
The integration of the temporal dimension in a radiance field-based volumetric representation offers two benefits: it increases temporal homogeneity, reinforcing spatial information with temporal redundancy, and it addresses temporary occluded areas [S1]. Deformation-based approaches achieve this by dividing the dynamic radiance field into a spatial radiance field and a dynamic deformation field [S1]. All temporal instants respect morphologically consistent changes [S1]. Similar proposals have been published for dynamic 3D Gaussian Splatting [S1].

## Sources
[S1] ADVANCEMENTS IN RADIANCE FIELD TECHNIQUES FOR VOLUMETRIC VIDEO GENERATION: A TECHNICAL OVERVIEW, https://hal.science/hal-05049100v1, fetched 2026-10-26
[S2] Acceleration Approach for Neural Radiance Field in Dynamic 3D Human Reconstruction, https://doi.org/10.19678/j.issn.1000-3428.0069317, fetched 2026-10-27 (unofficial)
[S3] HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs, https://doi.org/10.1109/cvpr52688.2022.00759, fetched 2026-10-26
