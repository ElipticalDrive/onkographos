# Gaussian Avatar Reconstruction

Also called: Gaussian Avatars, Animatable 3D Gaussians, Mesh-anchored Gaussian Splatting

## Overview
Gaussian Avatar Reconstruction reconstructs animatable 3D human or head avatars by binding 3D Gaussian primitives to a parametric mesh (e.g., FLAME, SMPL) or canonical surface, enabling real-time novel view synthesis under arbitrary poses and expressions [G]. It differs from static [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) by enforcing topological consistency and geometric priors through mesh anchoring, ensuring that primitives remain associated with specific surface regions during deformation [G].

## Shared principles
The core mechanism involves initializing 3D Gaussians on a parametric mesh in a canonical rest pose and deforming them to target poses using a combination of rigid and non-rigid transformations [G].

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
3.  **Covariance Update:** The covariance matrix $\Sigma_i$ is transformed using the Jacobian $J$ of the deformation map with respect to the canonical position:
    $$ \Sigma'_i = J \Sigma_i J^T + \sigma^2 I $$
    where $\sigma^2 I$ is a small regularization term to ensure positive definiteness [G]. The Jacobian $J$ includes contributions from both LBS and the non-rigid deformation network [G].

**Differentiable Rendering:**
The deformed Gaussians are rendered using differentiable 3D Gaussian Splatting [G]. Gradients are computed from the rendered image to the Gaussian parameters and network weights [G].

**Loss Function:**
Training minimizes a combination of photometric and perceptual losses [G]:
$$ \mathcal{L} = \mathcal{L}_{L1} + \lambda \mathcal{L}_{MS-SSIM} $$
where $\mathcal{L}_{L1}$ is the L1 loss between rendered and ground truth images, and $\mathcal{L}_{MS-SSIM}$ is the multi-scale structural similarity loss [G].

## Subtopics

### [GaussianShader](1470-gaussianshader.md)
Enriches Gaussians with physical material parameters (diffusiveness, specularity, roughness, normals) to enable physically-based rendering of specular and reflective objects.

### [SpotlessSplats](1476-spotlesssplats.md)
Improves robustness in casual captures by detecting and ignoring transient distractors in a pre-trained feature space, unlike SWAG which trains unsupervised transient Gaussians.

### [Gaussian Avatars](1477-gaussian-avatars.md)
Binds Gaussians to the FLAME mesh surface to maintain topological consistency and capture complex volumetric objects (e.g., glasses) during animation.

### [Relightable Gaussian Codec Avatars](1482-relightable-gaussian-codec-avatars.md)
Supports dynamic relighting under novel illumination by using a FLAME-rigged representation and a relightable BRDF instead of static spherical harmonics.

### [NoPoSplat](1484-noposplat.md)
Eliminates the need for known camera poses by anchoring the scene to a canonical coordinate system and using intrinsics token embeddings to resolve scale ambiguity.

### [SplatArmor](8041-splatarmor.md)
Reconstructs animatable human avatars using drivable 3D Gaussians, leveraging two MLPs for large motions and SE(3) fields for pose-dependent effects.

### [SMPL-based rigid/non-rigid deformation](8385-smpl-based-rigid-non-rigid-deformation.md)
Anchors Gaussians to SMPL in canonical space and deforms them using LBS and residual non-rigid offsets, operating in 3D canonical space with explicit geometric priors.

### Codec Avatar 3D
- [S1, unofficial] A production-grade GS-based head model for volumetric telepresence by Meta.

### OmniRe
- [S1, unofficial] A holistic scene reconstruction method including humans, vehicles, and static background.

### BakedAvatar
- [S2] A representation for real-time 4D head avatar rendering targeting photorealism and efficiency on commodity devices.
- [S2] Introduces a learned manifold closely aligned with the head surface.
- [S2] Extracts layered mesh proxies from the manifold to approximate volumetric rendering while enabling fast rasterization.

## Background
Gaussian Avatar Reconstruction emerged as an extension of 3D Gaussian Splatting to address the challenges of animatable human and head modeling [G]. Standard 3DGS treats primitives as independent entities, which leads to topological inconsistencies and artifacts when animating subjects [G]. By anchoring Gaussians to parametric models like FLAME (for heads) and SMPL (for bodies), methods like Gaussian Avatars [S1, unofficial] leverage explicit geometric priors to ensure stable, high-fidelity animation. The field has expanded to include relightable [S1, unofficial] and pose-agnostic [S1, unofficial] variants, as well as production-grade implementations like Meta's Codec Avatars 3D [S1, unofficial].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
