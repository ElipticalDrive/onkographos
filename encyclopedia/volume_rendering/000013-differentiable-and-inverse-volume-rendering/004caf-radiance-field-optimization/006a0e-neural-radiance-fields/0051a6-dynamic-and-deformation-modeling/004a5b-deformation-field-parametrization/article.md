# Deformation Field Parametrization


## Overview
Deformation Field Parametrization methods address the problem of representing and rendering dynamic, non-rigid scenes within the Neural Radiance Fields framework by mapping dynamic 3D coordinates to a static canonical space [G]. Unlike static NeRFs or methods that explicitly model time as a direct input to the radiance field, these approaches assume the scene topology is preserved and learn a deformation field $\mathbf{D}$ that warps spatial queries [G]. This family is distinguished from [Dynamic Scene Representation](13340-dynamic-scene-representation.md) by its explicit separation of geometry (canonical volume) and motion (deformation field), and from [JointRF Representation](13660-jointrf-representation.md) by its reliance on a single canonical volume rather than multiple view-dependent or time-dependent volumes [G].

## Shared principles
All methods in this family operate on the principle of canonical space warping [G]. A static canonical volume $\mathbf{V}_0$ is defined, representing the scene at a reference configuration (often $t=0$ or an average shape) [G]. For any query point $\mathbf{x}$ in the world space at time $t$, a deformation field $\mathbf{D}$ computes the corresponding canonical coordinate $\mathbf{x}_0$:

$$
\mathbf{x}_0 = \mathbf{D}(\mathbf{x}, t)
$$

The radiance field is then queried using this canonical coordinate:

$$
\mathbf{V}(\mathbf{x}, t) = \mathbf{V}_0(\mathbf{D}(\mathbf{x}, t))
$$

The rendering process follows the standard volume rendering equation, integrating density $\sigma$ and color $\mathbf{c}$ along rays sampled in the deformed space, but the density and color values are derived from the canonical volume queried at warped coordinates [G]. The core challenge lies in parametrizing $\mathbf{D}$ to be differentiable, efficient, and capable of handling the specific motion characteristics (rigid, non-rigid, articulated) of the target scene [G].

## Subtopics

### [Spline-based Deformation Field](11457-spline-based-deformation-field.md)
A deformation field parametrization using cubic B-splines with time-modulated weights to map spatial coordinates to canonical coordinates [G]. It is designed for reconstruction from sparse projections (as few as two) where general MLP deformation fields would require complex regularization [G]. Choose this when data is extremely sparse and the scene is deformable but not articulated [G].

### [Deformation-Guided Neural Fields](12044-deformation-guided-neural-fields.md)
Uses a 3D Morphable Model (3DMM) to guide a deformation MLP, decoupling identity from pose and expression [G]. It sets itself apart by leveraging parametric structural priors for anatomical plausibility, specifically for faces [G]. Choose this for dynamic face reconstruction from static or sparse inputs [G].

### [Neural Deformation Field](12724-neural-deformation-field.md)
Predicts per-point displacements in canonical space, extending Linear Blend Skinning (LBS) with a neural component for non-rigid motion [G]. It solves the problem of animating static neural representations without rigid body assumptions [G]. Choose this for character animation where skeletal structure is known but non-rigid details are needed [G].

### [Local Rotation Estimation via SVD](14864-local-rotation-estimation-via-svd.md)
Estimates local rotation for each point in a point-based radiance field using SVD on neighborhood covariance, borrowing from ARAP mesh deformation [G]. It differs from global ray-twisting methods by providing per-point rotation estimates to correct view-dependent artifacts [G]. Choose this for point-based rendering with large rigid-body rotations [G].

### [Polynomial Motion Field](19540-polynomial-motion-field.md)
Models continuous temporal deformation as a low-degree polynomial function of time [G]. It allows for efficient optimization and arbitrary frame-rate upsampling without retraining, assuming a global polynomial basis [G]. Choose this for scenes with smooth, periodic, or deformable motion where sparse angular measurements are available [G].

## Background
The concept of canonical space warping for dynamic NeRFs was introduced in [Deformable Neural Radiance Fields (Nerfies)](13428-deformable-neural-radiance-fields-nerfies.md) [G]. Prior to this, dynamic scenes were often handled by training separate NeRFs for each time step or by including time as an additional input channel to the MLP, which struggled with temporal coherence and data efficiency [G]. The deformation field approach allows for the reuse of a single, high-quality static reconstruction for dynamic content, significantly reducing the data requirements for dynamic scenes [G].

## Sources
