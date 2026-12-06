# SMPL-based Rigid/Non-rigid Deformation


## Overview
This family integrates the SMPL parametric human model with 3D Gaussian Splatting to enable the reconstruction and real-time rendering of dynamic human avatars from video [G]. It solves the problem of animating static Gaussian representations by using the SMPL model as a structural prior to drive both rigid skeletal motion and non-rigid cloth deformation [G]. It is distinguished from sibling methods by its specific reliance on SMPL parameters to predict Gaussian offsets or pose features, whereas alternatives may use UV parameterization [11653-uv-based-motion-parameterization.md], full-body neural fields [11805-full-body-avatar-modeling.md], or skeleton-based NeRF representations [17005-skeleton-representation-for-articulated-nerf.md] [G].

## Shared principles
This family builds on the splatting principles of primitive representation, transformation, rasterization, and compositing [G]. It relies on parametric anchoring, a deformation pipeline combining rigid and non-rigid transformations, covariance update via Jacobian, differentiable rendering, and a photometric/perceptual loss function, as detailed in the parent article [SMPL-based rigid/non-rigid deformation](8385-smpl-based-rigid-non-rigid-deformation.md) [G].

## Subtopics

### [Gaussian Avatar](1479-gaussian-avatar.md)
Reconstructs full-body avatars by predicting Gaussian parameters through a feed-forward network conditioned on pose features [G]. It is distinguished from siblings by directly mapping pose features to Gaussian attributes via a feed-forward network, incorporating an optimizable tensor to capture dynamics, rather than using per-Gaussian deformation MLPs or explicit rigid/non-rigid combinations [G]. Choose it when a fast, feed-forward approach to dynamic appearance and deformation is preferred over explicit pose-conditioned offsets [G].

### [3DGS-Avatar](1480-3dgs-avatar.md)
Reconstructs full-body avatars by combining 3D Gaussians with both non-rigid and rigid transformations of an underlying SMPL model [G]. It is distinguished by projecting Gaussian learning into a 2D texture space via mesh UV parameterization and employing a shallow MLP for color prediction, replacing spherical harmonics [G]. Choose it when photorealistic, pose-dependent cloth deformation generalizing to novel poses is required, and geometry priors are needed to mitigate monocular ambiguity [G].

### [Animatable Gaussians](6157-animatable-gaussians.md)
Reconstructs animatable 3D human avatars using 3D Gaussian Splatting driven by the SMPL-X rig [G]. It is distinguished by generating dynamic models through explicit pose- and expression-conditioned offsets to Gaussian primitives, rather than learned neural deformation fields [G]. Choose it when explicit, differentiable offsets driven by a detailed rig (SMPL-X) are preferred over implicit neural mappings [G].

## Background
The method originates from the application of parametric human models (SMPL/SMPL-X) to differentiable rendering frameworks, specifically 3D Gaussian Splatting, to address the limitations of static NeRFs and the computational cost of training per-pose models [G]. It is used for real-time novel view synthesis and animation of digital humans from monocular or multi-view video [G].

## Sources
Not given in the sources.
