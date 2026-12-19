# SMPL-based Rigid/Non-rigid Deformation

Also called: SMPL-driven Gaussian Deformation, Parametric Avatar Gaussians

## Overview
This family reconstructs dynamic human avatars by anchoring 3D Gaussian primitives to the SMPL parametric body model, solving the problem of pose-dependent deformation in differentiable rendering . It is distinguished from non-parametric methods by using the SMPL skeleton and mesh as a structural prior to drive rigid body transformations and predict non-rigid offsets, ensuring anatomical plausibility and compact representation .

## Shared principles
All methods in this family operate on a set of $N$ 3D Gaussians defined in a canonical (T-pose) space. Each Gaussian $i$ is characterized by position $\mathbf{p}_i$, rotation $\mathbf{q}_i$, scale $\mathbf{s}_i$, opacity $\alpha_i$, and appearance coefficients . The core mechanism involves a two-stage deformation pipeline:
1.  **Rigid Transformation:** The canonical position $\mathbf{p}_i$ is transformed into the posed camera space using the SMPL model's rigid bone transformations, determined by pose parameters $\theta$ and shape parameters $\beta$ . Let $\mathbf{T}_{\text{rigid}}(\theta, \beta)$ denote this transformation.
2.  **Non-Rigid Deformation:** A neural network predicts a residual offset $\Delta \mathbf{p}_i$ to account for cloth dynamics, muscle bulge, and non-linear deformations not captured by the linear blend skinning of SMPL . The final posed position is $\mathbf{p}'_i = \mathbf{T}_{\text{rigid}}(\theta, \beta) \mathbf{p}_i + \Delta \mathbf{p}_i$ .

The covariance matrix $\Sigma_i$ is updated via the Jacobian of the deformation map to preserve geometric fidelity during rasterization [G]. Rendering uses standard 2D Gaussian Splatting with differentiable rasterization, optimizing canonical parameters and network weights via photometric loss .

## Subtopics

### [Gaussian Avatar](1479-gaussian-avatar.md)
Uses a feed-forward network to predict Gaussian parameters directly from pose features, distinguishing itself by its specific reliance on pose features driving a feed-forward network for parameter prediction.

### [3DGS-Avatar](1480-3dgs-avatar.md)
Combines 3D Gaussians with SMPL-X, distinguished by its use of a per-Gaussian deformation MLP and a shallow MLP for color representation, replacing standard spherical harmonics.

### [Animatable Gaussians](6157-animatable-gaussians.md)
Represents humans as Gaussians driven by SMPL-X, distinguished by its reliance on explicit, learned offsets conditioned on pose parameters rather than implicit neural deformation fields.

## Background
The approach originates from the integration of parametric human models (SMPL/SMPL-X) with 3D Gaussian Splatting for dynamic avatar reconstruction . It addresses the limitations of static Gaussian representations and the computational cost of NeRF-based avatars by leveraging the compactness of SMPL and the speed of Gaussian splatting .

