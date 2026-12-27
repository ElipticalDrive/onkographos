# Dynamic and Deformation Modeling

Also called: Dynamic NeRF, Deformation Fields, 4D Radiance Fields

## Overview
Dynamic and Deformation Modeling extends static Neural Radiance Fields (NeRF) to represent and render 4D scenes (3D space + time) by training neural models on successive video frames [G]. It solves the problem of rendering novel views of dynamic scenes, addressing temporary occlusions and increasing temporal homogeneity through temporal redundancy [G]. Unlike static methods, it explicitly incorporates the temporal dimension, often by warping a canonical static volume or encoding time-dependent latent features [G]. It sets itself apart from sibling methods like [JointRF Representation](13660-jointrf-representation.md) by its reliance on explicit geometric warping or canonical space mapping rather than residual feature grids, and from [Deformation Field Parametrization](12731-deformation-field-parametrization.md) by encompassing both explicit deformation fields and direct spatiotemporal grid optimizations [G].

## Shared principles
The family relies on the differentiability of the forward rendering operator and the propagation of gradients through the integration steps [G]. The core mechanism is the evaluation of the volume rendering equation and computation of gradients with respect to scene parameters (density, geometry, transfer functions, camera poses) [G].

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

### [Deformation Field Parametrization](12731-deformation-field-parametrization.md)
Maps dynamic 3D coordinates to a static canonical space using a learned deformation field $\mathbf{D}$. Distinguished by explicit separation of geometry (canonical volume) and motion (deformation field). Choose when scene topology is preserved and non-rigid deformation is smooth.

### [Dynamic Scene Representation](13340-dynamic-scene-representation.md)
Extends static radiance fields to model 4D scenes by training on video frames. Explicitly incorporates the temporal dimension, often by warping a canonical static volume or encoding time-dependent latent features. Choose for general dynamic scene reconstruction where temporal redundancy can be exploited.

### [Deformable Neural Radiance Fields (Nerfies)](13428-deformable-neural-radiance-fields-nerfies.md)
Reconstructs non-rigidly deforming scenes from monocular video by decomposing the scene into a static canonical template volume and a learned continuous deformation field. Conditions deformation on per-frame latent codes and uses a continuous MLP. Choose for free-viewpoint synthesis of dynamic subjects (e.g., selfies) with hard geometric correspondences.

### [JointRF Representation](13660-jointrf-representation.md)
Compact residual feature grid representation for dynamic NeRF designed to handle large motions and long sequences while minimizing temporal redundancy. Uses residual grids to represent temporal variations directly. Choose for large motions and long sequences where canonical warping is fragile.

### [D-TensoRF](13781-d-tensorf.md)
Maps 3D location, viewing direction, and time to color and density using factorized 4D/5D tensor grids. Directly optimizes spatiotemporal feature grids without explicit geometric warping. Choose for efficient representation of dynamic scenes using tensor decomposition.

### [SE(3) Deformation Field](13996-se-3-deformation-field.md)
Models dynamic scene motion as a rigid body transformation (rotation and translation) applied to a canonical volume, using a screw axis parameterization. Choose for scenes with dominant rigid rotational motion.

### [Deformable Models](24457-deformable-models.md)
Integrates geometric, physical, dynamic, or statistical parameters to provide laws and constraints for extraction. Models non-rigid motion by warping a static canonical volume. Choose when physical constraints are needed to limit subjectivity in model-data adequacy.

## Background
The family originated from the need to extend static radiance fields to model 4D scenes (3D space + time) by training neural models on successive video frames [G]. It addresses the problem of rendering novel views of dynamic scenes, addressing temporary occlusions and increasing temporal homogeneity through temporal redundancy [G]. Early approaches focused on reconstructing non-rigidly deforming scenes from monocular video by decomposing the scene into a static canonical template volume and a learned continuous deformation field, solving free-viewpoint synthesis for dynamic subjects [G]. Subsequent developments introduced compact residual feature grid representations to handle large motions and long sequences while minimizing temporal redundancy, decomposing the radiance field into basis and coefficient grids for efficient compression [G]. Other variants extend Tensorial Radiance Fields by representing the field as a 5D tensor decomposed via Matrix-Matrix decomposition to reduce computational overhead [G]. Rigid rotational motion is often modeled using screw axis parameterizations in NeRF-based dynamic reconstruction and 3D Gaussian Splatting [G]. The broader class of deformable models integrates geometric, physical, dynamic, or statistical parameters to provide laws and constraints for extraction, allowing iterative correction of model parameters to limit subjectivity [G].

## Sources
