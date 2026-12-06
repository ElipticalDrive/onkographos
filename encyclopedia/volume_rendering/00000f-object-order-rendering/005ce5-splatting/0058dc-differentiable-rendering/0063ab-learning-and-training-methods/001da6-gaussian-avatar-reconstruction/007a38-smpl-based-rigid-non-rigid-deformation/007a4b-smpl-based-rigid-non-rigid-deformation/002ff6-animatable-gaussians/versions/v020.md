# Animatable Gaussians

## Overview
Animatable Gaussians is a Gaussian Avatar Reconstruction method that drives 3D Gaussian Splatting (3DGS) avatars using the SMPL-X rig with explicit pose-conditioned offsets [S1, unofficial]. It distinguishes itself from siblings like [Gaussian Avatar](1479-gaussian-avatar.md) (which uses FLAME for heads) and [3DGS-Avatar](1480-3dgs-avatar.md) (which employs per-Gaussian deformation MLPs) by relying on explicit, analytically defined pose-conditioned displacement fields rather than learned neural residuals [S1, unofficial].

## How it works
**Inputs:** Canonical 3D Gaussian parameters (position $\mathbf{p}_i$, rotation $\mathbf{q}_i$, scale $\mathbf{s}_i$, opacity $\alpha_i$, spherical harmonics coefficients $\mathbf{c}_i$), SMPL-X pose parameters $\theta$, and shape parameters $\beta$ [G].
**Outputs:** Rasterized RGB image for a given camera view and pose [G].

**Data Structures:**
*   **Canonical Gaussians:** Array of size $N$ [G]. Each element stores $\mathbf{p}_i \in \mathbb{R}^3$, $\mathbf{q}_i \in \mathbb{R}^4$ (quaternion), $\mathbf{s}_i \in \mathbb{R}^3$, $\alpha_i \in \mathbb{R}$, $\mathbf{c}_i \in \mathbb{R}^K$ [G].
*   **Deformation Parameters:** Explicit functions mapping pose $\theta$ to offset $\Delta \mathbf{p}_i$ [S1, unofficial].

**Steps:**
1.  **Rigid Transformation:** Compute the SMPL-X mesh vertices $V(\theta, \beta)$ and joint transformations [G]. Transform canonical position $\mathbf{p}_i$ to posed space using the rigid bone transformation $\mathbf{T}_{\text{rigid}}(\theta, \beta)$ [G].
2.  **Explicit Offset Application:** Apply the explicit pose-conditioned offset $\Delta \mathbf{p}_i(\theta)$ to the rigidly transformed position [S1, unofficial]. The final posed position is $\mathbf{p}'_i = \mathbf{T}_{\text{rigid}}(\theta, \beta) \mathbf{p}_i + \Delta \mathbf{p}_i(\theta)$ [S1, unofficial].
3.  **Covariance Update:** Update the covariance matrix $\Sigma_i$ using the Jacobian of the deformation map to preserve geometric fidelity during rasterization [G].
4.  **Splatting:** Project $\mathbf{p}'_i$ and $\Sigma_i$ to 2D screen space [G]. Rasterize using standard 2D Gaussian Splatting with differentiable rasterization [G].
5.  **Rendering:** Compute color $\mathbf{C}_i$ from $\mathbf{c}_i$ and view direction [G]. Composite colors using alpha blending to produce the final image [G].

**Parameters:**
*   Pose parameters $\theta$: SMPL-X pose vector [G].
*   Shape parameters $\beta$: SMPL-X shape vector [G].
*   Number of Gaussians $N$: Not given in the sources [S1, unofficial].

**Edge Cases:**
*   Precision issues in Jacobian computation for large deformations [G].
*   Boundary handling for Gaussians outside the SMPL-X mesh volume [G].

## Subtopics

### [GSMs](7832-gsms.md)
Gaussian Shell Maps (GSMs) generates animatable 3D humans by combining CNN-based generators with 3D Gaussian Splatting to recreate virtual humans with sophisticated details like clothing and accessories. It builds multi-layer shells from the SMPL template and binds 3D Gaussians to them. It is distinguished from sibling methods like GAvatar, which attaches Gaussians to SMPL-X primitives, and HumanGaussian, which initializes Gaussians via random sampling. Choose it when high-fidelity clothing and accessory generation from monocular or multi-view inputs is required.

## Operating characteristics
Not given in the sources.

## Background
Animatable Gaussians is part of the evolution of Gaussian Avatar Reconstruction, specifically leveraging the SMPL-X rig for explicit pose-conditioned offsets [S1, unofficial]. It builds on the principles of [SMPL-based Rigid/Non-rigid Deformation](24396-smpl-based-rigid-non-rigid-deformation.md) [G].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
