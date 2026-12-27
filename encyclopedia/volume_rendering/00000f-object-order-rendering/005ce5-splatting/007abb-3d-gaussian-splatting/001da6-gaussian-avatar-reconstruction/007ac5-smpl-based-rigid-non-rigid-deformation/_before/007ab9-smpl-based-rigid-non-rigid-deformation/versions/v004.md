# SMPL-based Rigid/Non-rigid Deformation

Also called: SMPL-driven Gaussian Deformation, Parametric Gaussian Avatar Deformation

## Overview
This method reconstructs animatable human avatars by anchoring 3D Gaussians to a parametric body model (SMPL) in a canonical rest pose and deforming them to target poses using Linear Blend Skinning (LBS) and residual non-rigid offsets [G]. It differs from sibling methods like [UV-based motion parameterization](11653-uv-based-motion-parameterization.md) by operating in 3D canonical space with explicit geometric priors rather than 2D texture space, and from [Skeleton Representation for Articulated NeRF](17005-skeleton-representation-for-articulated-nerf.md) by using Gaussian primitives for real-time differentiable rendering instead of volumetric ray marching [G].

## Shared principles
Builds on the differentiable rendering and loss formulation principles of [Learning and Training Methods](9068-learning-and-training-methods.md).

**Parametric Anchoring:**
Gaussians are initialized on the surface of a parametric mesh (e.g., SMPL, FLAME) in a canonical rest pose [G]. Each Gaussian $i$ is associated with a specific triangle $t$ or vertex of the mesh [G].

**Deformation Pipeline:**
To animate the avatar, Gaussians are deformed from the canonical pose to a target pose $\theta$ and expression $\beta$ [G].
1.  **Rigid Deformation:** The canonical position $\mathbf{p}_i$ is transformed using Linear Blend Skinning (LBS):
    $$ \mathbf{p}_{rigid} = \sum_{j=1}^{N_{bones}} w_{i,j} \mathbf{T}_j(\theta) \mathbf{p}_i $$
    where $w_{i,j}$ are skinning weights and $\mathbf{T}_j(\theta)$ are bone transformation matrices [G].
2.  **Non-Rigid Deformation:** A residual offset $\Delta \mathbf{p}$ is predicted by a deformation network (e.g., MLP) conditioned on pose and/or canonical position [G]. The final position is:
    $$ \mathbf{p}'_i = \mathbf{p}_{rigid} + \Delta \mathbf{p} $$
    Some methods predict parameters directly via a feedforward network, implicitly handling deformation [G].
3.  **Covariance Update:** The covariance matrix $\Sigma_i$ is transformed using the Jacobian $J$ of the deformation map with respect to the canonical position [G]:
    $$ \Sigma'_i = J \Sigma_i J^T + \sigma^2 I $$
    where $\sigma^2 I$ is a small regularization term to ensure positive definiteness [G]. The Jacobian $J$ includes contributions from both LBS and the non-rigid deformation network [G].

**Differentiable Rendering:**
The deformed Gaussians are rendered using differentiable 3D Gaussian Splatting [G]. Gradients are computed from the rendered image to the Gaussian parameters and network weights [G].

**Loss Function:**
Training minimizes a combination of photometric and perceptual losses [G]:
$$ \mathcal{L} = \mathcal{L}_{L1} + \lambda \mathcal{L}_{MS-SSIM} $$
where $\mathcal{L}_{L1}$ is the L1 loss between rendered and ground truth images, and $\mathcal{L}_{MS-SSIM}$ is the multi-scale structural similarity loss [G].

## Subtopics

### [Gaussian Avatar](1479-gaussian-avatar.md)
Reconstructs animatable full-body human avatars by mapping pose features directly to Gaussian attributes. It sets itself apart from siblings like [3DGS-Avatar](1480-3dgs-avatar.md) and [Animatable Gaussians](6157-animatable-gaussians.md) by predicting parameters end-to-end rather than using explicit deformation pipelines. Choose it when real-time novel animation and implicit deformation handling are prioritized.

### [3DGS-Avatar](1480-3dgs-avatar.md)
Reconstructs full-body digital humans by combining 3D Gaussian primitives with rigid and non-rigid transformations of an underlying SMPL model. It distinguishes itself from siblings by employing a per-Gaussian deformation MLP for pose-dependent cloth deformation and replacing spherical harmonics with a shallow MLP for color modeling. Choose it when photorealistic rendering of complex cloth dynamics and novel pose generalization are required.

### [Animatable Gaussians](6157-animatable-gaussians.md)
Reconstructs animatable 3D human avatars by driving 3D Gaussian Splatting with the SMPL-X body model. It sets itself apart from siblings like [3DGS-Avatar](1480-3dgs-avatar.md) by employing explicit pose-conditioned offsets relative to the SMPL-X rig rather than per-Gaussian deformation networks. Choose it when explicit, rig-driven offset control is preferred for animation fidelity.

## Background
Originating from the integration of parametric human models with 3D Gaussian Splatting, this approach leverages the SMPL model to provide a strong geometric prior for human avatars [G]. It addresses the challenge of reconstructing high-fidelity, animatable humans from limited input (monocular or multi-view video) by combining the efficiency of Gaussian splatting with the structural consistency of SMPL [G].

## Sources
