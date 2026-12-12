# Gaussian Avatar
Also called: Gaussian Avatar / 3DGS-Avatar, SMPL-based Gaussian Splatting Avatar
## Overview
Gaussian Avatar reconstructs animatable full-body human avatars by leveraging the SMPL parametric model as a geometric prior [S1][S2, unofficial]. It solves the dynamic human reconstruction problem by mapping pose features directly to Gaussian attributes through a feedforward network, enabling realistic novel animation in real time [S1][S2, S3, unofficial]. Unlike sibling methods such as [3DGS-Avatar](1480-3dgs-avatar.md) that compute per-Gaussian deformations via explicit rigid/non-rigid transformation pipelines, or [Animatable Gaussians](6157-animatable-gaussians.md) that use deformation MLPs, Gaussian Avatar predicts Gaussian parameters end-to-end from pose features [S1][S2, unofficial].
## How it works
**Inputs and Outputs:**
*   **Inputs:** SMPL model parameters (pose, global rotation, translation), camera parameters, and training images [G].
*   **Outputs:** A set of 3D Gaussians defined by position, covariance, opacity, and color coefficients, which can be rendered into novel views and poses [G].

**Data Structures:**
*   **Gaussian Parameters:** Each Gaussian $i$ is defined by a mean position $\mu_i$, a covariance matrix $\Sigma_i$ (parameterized by a rotation matrix $R_i$ and scaling vector $s_i$), opacity $\alpha_i$, and spherical harmonic coefficients $c_{i,lm}$ [G].
*   **Pose Features:** A feature vector derived from the SMPL pose parameters [G].
*   **Feedforward Network:** A neural network that takes pose features as input and outputs the Gaussian parameters [S1][S2, unofficial].
*   **Optimizable Tensor:** An additional learnable component incorporated to capture dynamic appearance variations [S3, unofficial].

**Steps:**
1.  **Pose Feature Extraction:** Derive pose features from the SMPL pose parameters [G].
2.  **Gaussian Parameter Prediction:** Predict Gaussian parameters using a feedforward network conditioned on the pose features [S1][S2, unofficial].
3.  **Dynamic Appearance Modeling:** Incorporate an optimizable tensor with a dynamic appearance network to better capture the dynamics of the avatar [S3, unofficial].
4.  **Differentiable Rendering:** Render the predicted Gaussians using differentiable 3D Gaussian Splatting to generate images for the current pose and camera view [G].
5.  **Optimization:** Optimize the network weights and the optimizable tensor by minimizing photometric and perceptual losses against the training images [G].

**Formulas:**
*   Let $f_{\theta}$ be the feedforward network with parameters $\theta$ [G].
*   Let $p$ be the pose features derived from SMPL pose parameters [G].
*   Gaussian parameters $\Phi_i$ for Gaussian $i$ are predicted as:
    $$ \Phi_i = f_{\theta}(p) $$
    [S1][S2, unofficial]
*   The dynamic appearance is modeled by an optimizable tensor $T$ and a dynamic appearance network $g_{\phi}$:
    $$ c_{i,lm} = g_{\phi}(p, T) $$
    [S3, unofficial]

**Parameters:**
*   Network architecture: Not given in the sources [G].
*   Optimizable tensor size: Not given in the sources [G].
*   Training time: Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   Precision issues in predicting Gaussian positions from pose features may lead to rendering artifacts [G].
*   The method assumes the SMPL model provides a sufficient geometric prior for the human body shape and pose [S1][S2, unofficial].

## Subtopics

### [GoMAvatar](6156-gomavatar.md)
GoMAvatar is a monocular video avatar reconstruction method that embeds 3D Gaussians onto a canonical human body mesh driven by the SMPL-X rig. It solves the problem of reconstructing high-fidelity dynamic human avatars from single-camera video by coupling Gaussian parameters with mesh geometry, allowing for realistic novel animation in real time. Unlike methods that rely on per-Gaussian deformation MLPs, GoMAvatar determines Gaussian positions via barycentric coordinates and normal displacements on the canonical mesh.

### [GAvatar](7590-gavatar.md)
GAvatar is a text-based generation method that creates animatable human avatars by binding 3D Gaussians to a primitive-based representation attached to the SMPL-X model. It distinguishes itself by using an implicit network to predict Gaussian attribute values and converting Gaussian opacity to a signed distance field (SDF) via a NeuS-like method to provide geometry constraints for detailed textured mesh extraction.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Measured Performance:** Allows real-time rendering [S3, unofficial].
*   **Scaling:** Not given in the sources [G].
*   **Strengths:** Enables dynamic avatar reconstruction and realistic novel animation in real time [S3, unofficial]. Leverages SMPL as a prior for full-body avatars [S1][S2, unofficial].
*   **Limitations:** Not given in the sources [G].
*   **When to use:** When real-time animatable full-body human avatars are needed and SMPL prior is acceptable [S1][S2, S3, unofficial].
*   **When not to use:** When high-fidelity non-human avatars or avatars requiring more complex geometry than SMPL can provide are needed [G].

## Background
Gaussian Avatar was introduced as a method to leverage the SMPL model as a prior to reconstruct full-body avatars [S1][S2, unofficial]. It uses pose features to predict Gaussian parameters through a feedforward network [S1][S2, unofficial]. The method incorporates an optimizable tensor with a dynamic appearance network to better capture the dynamics [S3, unofficial]. It allows dynamic avatar reconstruction and realistic novel animation in real time [S3, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S3] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
