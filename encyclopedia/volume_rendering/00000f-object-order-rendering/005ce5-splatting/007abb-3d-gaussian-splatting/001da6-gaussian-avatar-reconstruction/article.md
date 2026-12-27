# Gaussian Avatar Reconstruction
## Overview
Gaussian Avatar Reconstruction refers to the family of methods that reconstruct animatable, photorealistic 3D human or head avatars from video by binding 3D Gaussian primitives to parametric body or face models (such as SMPL or FLAME) [S1, unofficial][S2]. Unlike sibling methods that predict Gaussian parameters via pose/expression-conditioned MLPs (e.g., [GaussianShader](1470-gaussianshader.md) or [Gaussian Avatar Reconstruction](1575-gaussian-avatar-reconstruction.md)), this family explicitly anchors Gaussians to the mesh topology to enforce anatomical plausibility and enable efficient, rig-driven deformation [G]. It distinguishes itself from general [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) by solving the problem of generalizing static splatting representations to novel poses through parametric constraints [G].

## Shared principles
The core mechanism of this family involves initializing 3D Gaussians on a parametric mesh in a canonical rest pose and deforming them to target poses using rigid and non-rigid transformations [G].

**Parametric Anchoring:**
Gaussians are initialized on the surface of the parametric mesh (SMPL or SMPL-X) in a canonical T-pose [G]. Each Gaussian $i$ is associated with a specific triangle $t$ or vertex of the mesh [G]. This association allows the Gaussians to inherit the mesh's topological structure [G].

**Deformation Pipeline:**
To animate the avatar, Gaussians are deformed from the canonical pose to a target pose $\theta$ and expression $\beta$ [G].
1. **Rigid Deformation:** The canonical position $\mathbf{p}_i$ is transformed using Linear Blend Skinning (LBS):
$$ \mathbf{p}_{rigid} = \sum_{j=1}^{N_{bones}} w_{i,j} \mathbf{T}_j(\theta) \mathbf{p}_i $$
where $w_{i,j}$ are skinning weights and $\mathbf{T}_j(\theta)$ are bone transformation matrices [G].
2. **Non-Rigid Deformation:** A residual offset $\Delta \mathbf{p}$ is predicted by a deformation network (e.g., MLP) conditioned on pose and/or canonical position [G]. The final position is:
$$ \mathbf{p}'_i = \mathbf{p}_{rigid} + \Delta \mathbf{p} $$
Some methods predict parameters directly via a feedforward network, implicitly handling deformation [G].
3. **Covariance Update:** The covariance matrix $\Sigma_i$ is transformed using the Jacobian $J$ of the deformation map with respect to the canonical position:
$$ \Sigma'_i = J \Sigma_i J^T + \sigma^2 I $$
where $\sigma^2 I$ is a small regularization term to ensure positive definiteness [G]. The Jacobian $J$ includes contributions from both LBS and the non-rigid deformation network [G].

**Differentiable Rendering:**
The deformed Gaussians are rendered using differentiable 3D Gaussian Splatting [G]. Gradients are computed from the rendered image to the Gaussian parameters and network weights [G].

**Loss Function:**
Training minimizes a combination of photometric and perceptual losses [G]:
$$ \mathcal{L} = \mathcal{L}_{L1} + \lambda \mathcal{L}_{MS-SSIM} $$
where $\mathcal{L}_{L1}$ is the L1 loss between rendered and ground truth images, and $\mathcal{L}_{MS-SSIM}$ is the multi-scale structural similarity loss [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def deform_gaussians(canonical_gaussians, smpl_bone_transforms, skinning_weights, deform_network, pose):
    """
    Deforms canonical 3D Gaussians to a target pose using rigid LBS and non-rigid residual.
    canonical_gaussians: list of dicts with 'p' (3,), 'sigma' (3,3), 'alpha', 'c'
    smpl_bone_transforms: list of 4x4 numpy arrays for each bone in pose
    skinning_weights: 2D array (N, N_bones)
    deform_network: callable f(p_can, pose) -> 3D vector
    pose: pose parameters theta
    """
    N = len(canonical_gaussians)
    N_bones = len(smpl_bone_transforms)
    deformed_gaussians = []

    for i in range(N):
        g = canonical_gaussians[i]
        p_can = np.array(g['p'])
        sigma_can = np.array(g['sigma'])

        # 1. Rigid Deformation (LBS)
        p_rigid = np.zeros(3)
        for j in range(N_bones):
            p_rigid += skinning_weights[i, j] * (smpl_bone_transforms[j] @ np.append(p_can, 1.0))[:3]

        # 2. Non-Rigid Deformation
        delta_p = deform_network(p_can, pose)
        p_deformed = p_rigid + delta_p

        # 3. Covariance Update via Jacobian
        eps = 1e-5
        J = np.zeros((3, 3))
        for k in range(3):
            p_plus = p_can.copy()
            p_plus[k] += eps
            p_rigid_plus = np.zeros(3)
            for j in range(N_bones):
                p_rigid_plus += skinning_weights[i, j] * (smpl_bone_transforms[j] @ np.append(p_plus, 1.0))[:3]
            delta_plus = deform_network(p_plus, pose)
            J[:, k] = (p_rigid_plus + delta_plus - p_deformed) / eps
        sigma_deformed = J @ sigma_can @ J.T + 1e-6 * np.eye(3)

        deformed_gaussians.append({
            'p': p_deformed,
            'sigma': sigma_deformed,
            'alpha': g['alpha'],
            'c': g['c']
        })
    return deformed_gaussians
```

## Subtopics

### [GaussianShader](1470-gaussianshader.md)
GaussianShader extends 3D Gaussian Splatting by enriching Gaussian primitives with material parameters (diffusiveness, specularity, roughness, and normals) to handle specular and reflective objects. It distinguishes itself by computing direction-dependent color in a compute pre-pass using spherical harmonics coefficients, then rasterizing planar quads via hardware rasterization.

### [SpotlessSplats](1476-spotlesssplats.md)
SpotlessSplats is a robustness-enhancing method for Gaussian Avatar Reconstruction that detects and ignores transient distractors during casual captures. It improves reconstruction quality by identifying outliers in a richer, pre-trained feature space to distinguish them from the target subject. Unlike sibling methods that condition Gaussians on appearance embeddings like [GaussianShader](1470-gaussianshader.md) or train unsupervised transient Gaussians like SWAG, SpotlessSplats relies on outlier detection within a pre-trained feature space to filter noise.

### [Gaussian Avatars](1477-gaussian-avatars.md)
Gaussian Avatars reconstructs and animates photorealistic head avatars by binding 3D Gaussians to the explicit topology of a parametric face model (FLAME). Unlike sibling methods that predict Gaussian parameters via pose/expression-conditioned MLPs (e.g., [GaussianShader](1470-gaussianshader.md) or [Gaussian Avatar Reconstruction](1575-gaussian-avatar-reconstruction.md)), Gaussian Avatars associates each FLAME triangle with a Gaussian and constrains it to remain within that triangle, optimizing ellipsoid parameters directly on the mesh surface.

### [Relightable Gaussian Codec Avatars](1482-relightable-gaussian-codec-avatars.md)
Relightable Gaussian Codec Avatars (GHG/GoHA) creates photorealistic, relightable 3D head avatars from monocular video by coupling 3D Gaussians to the FLAME parametric head model. It extends [Gaussian Avatar Reconstruction](1575-gaussian-avatar-reconstruction.md) by introducing a relightable appearance model, allowing rendering under diverse lighting conditions. Unlike sibling methods such as [GaussianShader](1470-gaussianshader.md) or [SplattingAvatar](1477-gaussian-avatars.md), GHG specifically leverages the FLAME rig for head-driven, riggable deformation and explicit relighting capabilities.

### [NoPoSplat](1484-noposplat.md)
NoPoSplat is a 3D Gaussian Splatting method that eliminates the requirement for known camera poses by anchoring a canonical coordinate system to a single input view. It introduces intrinsics token embeddings to resolve scale ambiguity, achieving superior novel view synthesis quality, particularly in scenarios with minimal view overlap.

### [SplatArmor](8041-splatarmor.md)
SplatArmor reconstructs animatable human avatars by leveraging two distinct MLPs to predict large motions in SMPL and canonical spaces. It sets itself apart from sibling methods by explicitly modeling pose-dependent effects via SE(3) fields alongside these MLPs.

### [SMPL-based rigid/non-rigid deformation](8385-smpl-based-rigid-non-rigid-deformation.md)
This family of methods integrates the SMPL parametric human body model with 3D Gaussian Splatting to reconstruct animatable digital humans from video [G]. It solves the problem of generalizing 3D Gaussian representations to novel poses by anchoring Gaussians to a parametric mesh, thereby enforcing anatomical plausibility and enabling efficient pose-dependent deformation [G]. It is distinguished from sibling methods like [UV-based motion parameterization](11653-uv-based-motion-parameterization.md) by its explicit reliance on the SMPL skeleton and skinning weights for rigid transformation, and from [Full-body Avatar Modeling](11805-full-body-avatar-modeling.md) by its specific focus on the Gaussian-SMPL coupling mechanism rather than general neural radiance fields [G].

### Codec Avatar 3D
- [S1, unofficial] A production-grade GS-based head model for volumetric telepresence by Meta.

### OmniRe
- [S1, unofficial] A holistic scene reconstruction method including humans, vehicles, and static background.

### BakedAvatar
- [S2] A representation for real-time 4D head avatar rendering targeting photorealism and efficiency on commodity devices.
- [S2] Introduces a learned manifold closely aligned with the head surface.
- [S2] Extracts layered mesh proxies from the manifold to approximate volumetric rendering while enabling fast rasterization.

## Background
The concept of Gaussian Avatar Reconstruction emerged as an extension of 3D Gaussian Splatting to dynamic, animatable subjects [G]. Early works like Gaussian Avatars and GoMAvatar demonstrated the viability of binding Gaussians to parametric models like FLAME and SMPL [S1, unofficial]. The field has since expanded to include relightable models (e.g., Relightable Gaussian Codec Avatars) and methods for casual capture [S1, unofficial]. Production-grade implementations such as Codec Avatar 3D by Meta highlight the technology's relevance for volumetric telepresence [S1, unofficial]. The approach is widely used in virtual production, telepresence, and autonomous driving simulation (e.g., OmniRe, StreetGaussians) [S1, unofficial].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
