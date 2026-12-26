# Animatable Gaussians
## Overview
Animatable Gaussians reconstructs dynamic 3D avatars by driving 3D Gaussian Splatting (3DGS) with a parametric rig [S1, unofficial]. It solves the problem of generating pose-controllable digital humans by explicitly modeling pose-dependent geometric deformations [S1, unofficial]. Unlike [Gaussian Avatar](1479-gaussian-avatar.md) which uses the FLAME head model, or [3DGS-Avatar](1480-3dgs-avatar.md) which employs per-Gaussian deformation MLPs, this method applies explicit pose-conditioned offsets to the rig [S1, unofficial].

## How it works
**Inputs:** Multi-angle video sequence and initial parametric model parameters (pose $\theta$, expression $\beta$, shape) [S1, unofficial].
**Outputs:** A set of deformable 3D Gaussians parameterized by pose and expression [S1, unofficial].
**Data Structures:** Each Gaussian $i$ stores position $\mathbf{p}_i$, covariance $\mathbf{\Sigma}_i$, opacity $\alpha_i$, and spherical harmonics coefficients $\mathbf{c}_i$ [G]. Deformation parameters include explicit pose-conditioned offsets $\Delta \mathbf{p}$ and scale/rotation adjustments [S1, unofficial].
**Steps:**
1. **Initialization:** Fit the parametric model to input frames to obtain canonical pose and shape [S1, unofficial]. Initialize Gaussians per mesh triangle in tangent space within the canonical T-pose [G].
2. **Deformation Pipeline:** Transform Gaussians from canonical to target pose $\theta$ and expression $\beta$ [G].
   - *Rigid Deformation:* Apply Linear Blend Skinning (LBS): $\mathbf{p}_{rigid} = \sum_{j=1}^{N_{bones}} w_{i,j} \mathbf{T}_j(\theta) \mathbf{p}_i$, where $w_{i,j}$ are skinning weights and $\mathbf{T}_j(\theta)$ are bone transformation matrices [G].
   - *Non-Rigid Deformation:* Predict a residual offset $\Delta \mathbf{p}$ via a network conditioned on pose and canonical position [G]. Compute final position: $\mathbf{p}'_i = \mathbf{p}_{rigid} + \Delta \mathbf{p}$ [G].
   - *Covariance Update:* Transform covariance using the Jacobian $J$ of the deformation map: $\Sigma'_i = J \Sigma_i J^T + \sigma^2 I$, where $\sigma^2 I$ ensures positive definiteness [G].
3. **Differentiable Rendering:** Rasterize posed Gaussians using 3DGS [G]. Compute gradients from the rendered image to Gaussian parameters and network weights [G].
4. **Optimization:** Minimize the combined loss $\mathcal{L} = \mathcal{L}_{L1} + \lambda \mathcal{L}_{MS-SSIM}$ between rendered and ground truth images, jointly updating Gaussian attributes and deformation parameters [G].
5. **Refinement:** Optionally freeze geometry and train a relightable BRDF if lighting variation is significant [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def deform_gaussians(gaussians, pose, expression):
    posed_positions, posed_covs = [], []
    for i in gaussians:
        p_rigid = sum(w[i,j] * T_j(pose) @ p_i for j in range(num_bones))
        delta_p = deformation_net(p_i, pose, expression)
        p_posed = p_rigid + delta_p
        J = compute_jacobian(p_i, pose, expression) # Jacobian of LBS and non-rigid network [G]
        sigma_posed = J @ sigma_i @ J.T + reg_sigma * I
        posed_positions.append(p_posed)
        posed_covs.append(sigma_posed)
    return posed_positions, posed_covs
```
**Parameters:** Learning rate for Gaussian attributes and deformation offsets: Not given in the sources. Number of Gaussians: Not given in the sources.
**Edge Cases:** Multi-angle input reduces back-side geometry ambiguities [S1, unofficial]. Explicit offsets require careful initialization to avoid degenerate Gaussians during extreme poses [G].

## Subtopics

### [GSMs](7832-gsms.md)
Gaussian Shell Maps (GSMs) generates animatable 3D humans by combining CNN-based generators with 3DGS to recreate virtual humans with clothing and accessories. It builds multi-layer shells from the SMPL template and binds 3D Gaussians to these shells. By utilizing differentiable 3DGS rendering and StyleGAN2, animatable humans are efficiently generated. It is distinguished from [Gaussian Avatar](1479-gaussian-avatar.md) which attaches Gaussians to SMPL-X primitives, and [3DGS-Avatar](1480-3dgs-avatar.md) which initializes Gaussians via random sampling.

## Operating characteristics
- **Time Complexity:** Training time depends on the number of Gaussians and video frames [G].
- **Memory Complexity:** Scales linearly with the number of Gaussians [G]. Compression to $\le 30$ MB is mentioned for phone-captured heads, but general memory usage is Not given in the sources [S1, unofficial].
- **Strengths:** Explicit pose-conditioned offsets provide direct control over deformation via the parametric rig [S1, unofficial].
- **Limitations:** Relies on accurate parametric fitting; geometric accuracy depends on input coverage [S1, unofficial].
- **When to use:** When explicit rig control is required and multi-angle video is available [S1, unofficial].

## Background
Animatable Gaussians evolves 3DGS for avatar reconstruction [S1, unofficial]. It builds on [SMPL-based deformation priors](24530-smpl-based-deformation-priors.md) by introducing explicit pose-conditioned offsets within the rig framework [S1, unofficial]. The source table specifies SMPL-X, while the accompanying recipe describes fitting FLAME for head avatars [S1, unofficial]. It is distinguished from [Gaussian Avatar](1479-gaussian-avatar.md) which uses FLAME, and [3DGS-Avatar](1480-3dgs-avatar.md) which uses per-Gaussian deformation MLPs [S1, unofficial].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
