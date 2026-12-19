# Gaussian Avatar

Also called: Gaussian Avatar / 3DGS-Avatar, SMPL-based Gaussian Splatting Avatar

## Overview
Gaussian Avatar is a method for reconstructing animatable full-body human avatars by leveraging the SMPL model as a structural prior [S1][S2, unofficial]. It solves the problem of dynamic human reconstruction by using a feedforward network to predict Gaussian parameters from pose features, enabling real-time novel view synthesis and animation [S1][S2, S3, unofficial]. Unlike sibling methods that may rely on complex non-rigid deformation fields or per-Gaussian MLPs, Gaussian Avatar primarily utilizes a feedforward network driven by pose features to map canonical Gaussians to posed space [S1][S2, unofficial].

## How it works
**Inputs:**
*   SMPL model parameters (pose $\theta$, shape $\beta$, and global translation) estimated or provided for each input frame [S1][S2, unofficial].
*   Input images of the subject in various poses for training [G].

**Outputs:**
*   A set of 3D Gaussians defined in a canonical space [G].
*   A feedforward network that maps pose features to Gaussian parameters [S1][S2, unofficial].

**Data Structures:**
*   **Canonical Gaussians:** A set of $N$ Gaussians in the canonical (T-pose) space [G]. Each Gaussian $i$ is defined by position $\mathbf{c}_i \in \mathbb{R}^3$, scale $\mathbf{s}_i \in \mathbb{R}^3$, rotation $\mathbf{q}_i \in \mathbb{R}^4$ (unit quaternion), opacity $\alpha_i \in [0, 1]$, and spherical harmonics coefficients $\mathbf{c}_{i, SH}$ [G].
*   **Pose Feature Vector:** A vector derived from the SMPL pose parameters $\theta$ [S1][S2, unofficial].
*   **Feedforward Network:** A neural network $f$ that takes the pose feature vector as input and outputs transformation parameters for the Gaussians [S1][S2, unofficial].
*   **Optimizable Tensor:** An additional learnable tensor used to capture dynamic appearance variations [S3, unofficial].

**Steps:**
1.  **Canonical Representation:** Initialize a set of 3D Gaussians in a canonical T-pose space [G].
2.  **Pose Feature Extraction:** For each input frame, extract the SMPL pose parameters $\theta$ and convert them into a pose feature vector $\mathbf{p}$ [S1][S2, unofficial].
3.  **Parameter Prediction:** Pass the pose feature vector $\mathbf{p}$ through the feedforward network $f$ to predict Gaussian parameter offsets [S1][S2, unofficial]. The network outputs position offsets $\Delta \mathbf{c}_i$, scale adjustments $\Delta \mathbf{s}_i$, rotation adjustments $\Delta \mathbf{q}_i$, opacity adjustments $\Delta \alpha_i$, and color adjustments $\Delta \mathbf{c}_{i, SH}$ [G]. The network may incorporate the optimizable tensor to better capture dynamic appearance changes [S3, unofficial].
4.  **Gaussian Transformation:** Apply the predicted transformations to the canonical Gaussians to obtain the posed Gaussians:
    *   $\mathbf{c}_i^{\text{posed}} = \mathbf{c}_i + \Delta \mathbf{c}_i$ [G].
    *   $\mathbf{s}_i^{\text{posed}} = \mathbf{s}_i + \Delta \mathbf{s}_i$ [G].
    *   $\mathbf{q}_i^{\text{posed}} = \text{normalize}(\mathbf{q}_i \otimes \Delta \mathbf{q}_i)$ [G].
    *   $\alpha_i^{\text{posed}} = \text{clamp}(\alpha_i + \Delta \alpha_i, 0.0, 1.0)$ [G].
    *   $\mathbf{c}_{i, SH}^{\text{posed}} = \mathbf{c}_{i, SH} + \Delta \mathbf{c}_{i, SH}$ [G].
5.  **Rendering:** Render the posed Gaussians using standard 3D Gaussian Splatting rasterization to produce the output image [G].
6.  **Optimization:** Optimize the canonical Gaussian parameters and the feedforward network weights by minimizing the difference between the rendered image and the input image [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_avatar_render(canonical_gaussians, smpl_pose_params, network, tensor):
    # 1. Extract pose features from SMPL parameters [G]
    pose_features = smpl_pose_params
    
    # 2. Predict Gaussian transformations [S1][S2, unofficial]
    pos_offsets, scale_offsets, rot_offsets, alpha_offsets, color_offsets = network(pose_features, tensor)
    
    # 3. Transform canonical Gaussians to posed space [G]
    posed_gaussians = []
    for i, g in enumerate(canonical_gaussians):
        new_pos = g.position + pos_offsets[i]
        new_scale = g.scale + scale_offsets[i]
        # Quaternion multiplication and normalization
        new_rot = rot_offsets[i] * g.rotation
        new_rot = new_rot / (new_rot.norm() + 1e-8)
        new_alpha = max(0.0, min(1.0, g.opacity + alpha_offsets[i]))
        new_color = g.color + color_offsets[i]
        posed_gaussians.append({'position': new_pos, 'scale': new_scale, 'rotation': new_rot, 'opacity': new_alpha, 'color': new_color})
        
    # 4. Render using standard 3D Gaussian Splatting rasterization [G]
    # Standard 3DGS tile-based alpha blending rasterization is omitted as it is a standard graphics primitive [G]
    image = torch.zeros((H, W, 3)) # Placeholder for standard rasterization output
    return image
```

**Parameters:**
*   **Network Architecture:** Feedforward neural network [S1][S2, unofficial].
*   **Optimizable Tensor:** Size and structure not specified in the sources [S3, unofficial].

**Edge Cases and Pitfalls:**
*   Quaternion normalization is required after multiplication to maintain unit length [G].
*   Precision limits may affect scale adjustments for small deformations [G].

## Subtopics

### [GoMAvatar](6156-gomavatar.md)
GoMAvatar is a monocular video avatar reconstruction method that embeds 3D Gaussians onto a canonical human body mesh driven by the SMPL-X rig. It solves the problem of reconstructing high-fidelity dynamic human avatars from single-camera video by coupling Gaussian parameters with mesh geometry, allowing for realistic novel animation in real time. Unlike methods that rely on per-Gaussian deformation MLPs, GoMAvatar determines Gaussian positions via barycentric coordinates and normal displacements on the canonical mesh.

### [GAvatar](7590-gavatar.md)
GAvatar is a text-based generation method that creates animatable human avatars by binding 3D Gaussians to a primitive-based representation attached to the SMPL-X model. It distinguishes itself by using an implicit network to predict Gaussian attribute values and converting Gaussian opacity to a signed distance field (SDF) via a NeuS-like method to provide geometry constraints for detailed textured mesh extraction.

## Operating characteristics
*   **Time Complexity:** Real-time rendering is achieved, with similar methods reaching 166 FPS [S3, unofficial]. Training time is not explicitly given for Gaussian Avatar but is generally faster than neural radiance field methods [S3, unofficial].
*   **Memory Complexity:** Depends on the number of Gaussians [G]. The feedforward network adds a small constant memory overhead [S1][S2, unofficial].
*   **Strengths:** Real-time rendering, leverages SMPL prior for robust pose handling [S1][S2, S3, unofficial].
*   **Limitations:** Relies on the accuracy of the SMPL model and pose estimation [S1][S2, unofficial].
*   **When to use:** When real-time animatable human avatars are needed from video data [G].
*   **When not to use:** For non-human subjects or when high-fidelity geometry beyond the SMPL prior is required without additional constraints [G].

## Background
Gaussian Avatar was introduced as a method to leverage the SMPL model as a prior for reconstructing full-body avatars [S1][S2, unofficial]. It uses pose features to predict Gaussian parameters through a feedforward network [S1][S2, unofficial]. The method incorporates an optimizable tensor with a dynamic appearance network to better capture dynamics, allowing for dynamic avatar reconstruction and realistic novel animation in real time [S3, unofficial]. It is part of the broader family of SMPL-based deformation priors in 3D Gaussian Splatting [S1][S2, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S3] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
