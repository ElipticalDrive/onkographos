# Gaussian Avatar

Also called: Gaussian Avatar / 3DGS-Avatar, SMPL-based Gaussian Splatting Avatar

## Overview
Gaussian Avatar is a method for reconstructing full-body dynamic human avatars by leveraging the SMPL model as a structural prior [S1][S2, unofficial]. It predicts Gaussian parameters through a feed-forward network conditioned on pose features [S1][S2, unofficial]. Unlike sibling methods that rely on per-Gaussian deformation MLPs or explicit rigid/non-rigid transformation combinations, Gaussian Avatar directly maps pose features to Gaussian attributes via a feed-forward network, incorporating an optimizable tensor with a dynamic appearance network to capture dynamics [S1][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Monocular video frames and corresponding SMPL model parameters (pose, shape, global rotation, translation) [G].
*   **Outputs:** A set of 3D Gaussians $\{G_i\}$ in the current frame's coordinate system, ready for differentiable rasterization [G].

**Data Structures:**
*   **Canonical Gaussians:** Stored in a canonical space, typically initialized on the canonical SMPL mesh [G].
*   **Pose Feature Vector:** Encodes the current body pose from SMPL parameters [G].
*   **Feed-Forward Network (FFN):** A neural network (e.g., MLP) that maps pose features and canonical attributes to dynamic Gaussian parameters [G].
*   **Optimizable Tensor:** A learnable tensor modulating appearance or deformation to capture dynamics [S3, unofficial].

**Steps:**
1.  **Pose Feature Extraction:** Encode the SMPL pose parameters into a pose feature vector $f_{pose}$ [G].
2.  **Attribute Prediction:** For each Gaussian $i$, pass its canonical base attributes and $f_{pose}$ through the feed-forward network $F_{net}$ to predict dynamic parameters [S1][S2, unofficial].
3.  **Deformation:** Apply the predicted offsets to the canonical Gaussians to obtain deformed Gaussians in the current frame's coordinate system [G].
4.  **Rendering:** Render the deformed Gaussians using standard differentiable volume rendering (alpha blending) [G].
5.  **Optimization:** Minimize the photometric loss between rendered and ground-truth images by updating the feed-forward network weights, optimizable tensor, and initial Gaussian attributes [S3, unofficial].

**Formulas:**
*   Not given in the sources. [G]

**Parameters:**
*   **Network Depth/Width:** Not given in the sources. [G]
*   **Tensor Size:** Not given in the sources. [G]
*   **Learning Rate:** Not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **Pose Extrapolation:** Performance degrades for poses significantly outside the training distribution [G].
*   **Occlusion:** Monocular input limits visibility; self-occlusion causes geometric artifacts [G].
*   **Precision:** Standard float32 is used; float16 requires mixed precision handling [G].

## Subtopics

### [GoMAvatar](6156-gomavatar.md)
GoMAvatar is a monocular video avatar reconstruction method that embeds 3D Gaussians onto a canonical human body mesh driven by the SMPL-X rig. It solves the problem of reconstructing high-fidelity dynamic human avatars from single-camera video by coupling Gaussian parameters with mesh geometry, allowing for realistic novel animation in real time. Unlike methods that rely on per-Gaussian deformation MLPs, GoMAvatar determines Gaussian positions via barycentric coordinates and normal displacements on the canonical mesh.

### [GAvatar](7590-gavatar.md)
GAvatar is a text-based generation method that creates animatable human avatars by binding 3D Gaussians to a primitive-based representation attached to the SMPL-X model. It distinguishes itself by using an implicit network to predict Gaussian attribute values and converting Gaussian opacity to a signed distance field (SDF) via a NeuS-like method to provide geometry constraints for detailed textured mesh extraction.

## Operating characteristics
*   **Time Complexity:** Training takes minutes; rendering runs in real time at 166 FPS [S3, unofficial].
*   **Memory Complexity:** Depends on the number of Gaussians and the optimizable tensor/network parameters; exact values are not given in the sources. [G]
*   **Measured Performance:** Real-time rendering at 166 FPS on unspecified hardware [S3, unofficial].
*   **Strengths:** Real-time rendering; leverages SMPL prior for robust deformation; efficient optimization [S1][S3, unofficial].
*   **Limitations:** Relies on accurate SMPL fitting; monocular input limits geometric detail behind occlusions [G].
*   **When to use:** Real-time dynamic human avatar reconstruction from monocular video [G].
*   **When not to use:** When high-fidelity geometry behind self-occlusions is critical, or when multi-view data is available and higher fidelity is needed [G].

## Background
Gaussian Avatar was introduced as a method to leverage the SMPL model as a prior for reconstructing full-body avatars [S1][S2, unofficial]. It uses pose features to predict Gaussian parameters through a feed-forward network [S1][S2, unofficial]. The method incorporates an optimizable tensor with a dynamic appearance network to better capture dynamics [S3, unofficial]. It allows for dynamic avatar reconstruction and realistic novel animation in real time [S3, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S3] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
