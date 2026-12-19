# Gaussian Avatar

Also called: Gaussian Avatar / 3DGS-Avatar, SMPL-based Gaussian Splatting Avatar

## Overview
Gaussian Avatar reconstructs full-body dynamic human avatars by leveraging the SMPL model as a structural prior [S1][S2, unofficial]. It solves the problem of animating 3D Gaussian Splatting representations by using a feed-forward network to predict Gaussian parameters from pose features, enabling real-time novel view synthesis and animation [S1][S2, S3, unofficial]. It is distinguished from siblings like 3DGS-Avatar by its specific reliance on pose features driving a feed-forward network for parameter prediction, whereas 3DGS-Avatar explicitly combines non-rigid and rigid transformations of the SMPL model [S1][S2, unofficial].

## How it works
**Inputs:**
- A sequence of images capturing a human subject in various poses [G].
- The SMPL model parameters (pose, shape, and global translation) for each frame [S1][S2, unofficial].

**Outputs:**
- A set of 3D Gaussians defined in a canonical space, with parameters dynamically predicted based on the input pose [G].
- A rendered video sequence matching the input views [G].

**Data Structures:**
1. **Canonical Gaussians:** A set of $N$ Gaussians defined in the SMPL canonical (T-pose) space [G]. Each Gaussian $i$ has:
    - Position $\mathbf{p}_i \in \mathbb{R}^3$ [G]
    - Rotation $\mathbf{q}_i \in \mathbb{R}^4$ (quaternion) [G]
    - Scale $\mathbf{s}_i \in \mathbb{R}^3$ [G]
    - Opacity $\alpha_i \in [0, 1]$ [G]
    - Spherical Harmonics coefficients $\mathbf{c}_i$ for color/diffuse appearance [G]
2. **Pose Feature Vector:** A vector $\mathbf{f}_{pose}$ derived from the SMPL pose parameters $\theta$ and potentially shape parameters $\beta$ [S1][S2, unofficial].
3. **Feed-Forward Network (Pose Network):** A neural network $F_{pose}$ that maps $\mathbf{f}_{pose}$ to the offsets or direct parameters for the Gaussians [S1][S2, unofficial].
4. **Dynamic Appearance Network:** A network $F_{app}$ that predicts appearance adjustments to better capture dynamics [S3, unofficial].

**Steps:**
1. **Canonical Initialization:** Initialize a set of Gaussians in the canonical SMPL space [G].
2. **Pose Feature Extraction:** For each frame, extract the SMPL pose parameters $\theta$ and encode them into a feature vector $\mathbf{f}_{pose}$ [S1][S2, unofficial].
3. **Parameter Prediction:** Pass $\mathbf{f}_{pose}$ through the feed-forward network $F_{pose}$ to predict deformation offsets for each Gaussian [S1][S2, unofficial].
4. **Deformation Application:** Compute the current position and rotation in the camera frame by applying the SMPL rigid transformation and the predicted non-rigid deformation [G].
5. **Appearance Prediction:** Compute the view direction $\mathbf{v}_i$ from the camera center to the Gaussian center, and pass it through $F_{app}$ to predict color or appearance coefficients [G].
6. **Differentiable Rendering:** Render the scene using standard 2D Gaussian Splatting rasterization [G].
7. **Optimization:** Optimize the canonical Gaussian parameters and the weights of the feed-forward networks using gradient descent [G].

**Formulas:**
- **Deformation:** $\mathbf{p}'_i = \mathbf{T}_{SMPL}(\theta) \cdot (\mathbf{p}_i + \Delta \mathbf{p}_i(\mathbf{f}_{pose}))$ [G]
    - $\mathbf{T}_{SMPL}(\theta)$: Rigid transformation from canonical to camera space given pose $\theta$.
    - $\Delta \mathbf{p}_i(\mathbf{f}_{pose})$: Non-rigid position offset predicted by $F_{pose}$.
- **Color:** $\mathbf{c}_i = F_{app}(\mathbf{v}_i, \mathbf{f}_{pose})$ [S3, unofficial].

**Parameters:**
- Number of Gaussians $N$: Not given in the sources. [G]
- Network depth/width: Not given in the sources. [G]
- Learning rate: Not given in the sources. [G]

**Edge Cases and Pitfalls:**
- Not given in the sources. [G]

## Subtopics

### [GoMAvatar](6156-gomavatar.md)
GoMAvatar is a monocular video avatar reconstruction method that embeds 3D Gaussians onto a canonical human body mesh driven by the SMPL-X rig. It solves the problem of reconstructing high-fidelity dynamic human avatars from single-camera video by coupling Gaussian parameters with mesh geometry, allowing for realistic novel animation in real time. Unlike methods that rely on per-Gaussian deformation MLPs, GoMAvatar determines Gaussian positions via barycentric coordinates and normal displacements on the canonical mesh. When to choose: For monocular video reconstruction where mesh geometry coupling is preferred over per-Gaussian MLPs.

### [GAvatar](7590-gavatar.md)
GAvatar is a text-based generation method that creates animatable human avatars by binding 3D Gaussians to a primitive-based representation attached to the SMPL-X model. It distinguishes itself by using an implicit network to predict Gaussian attribute values and converting Gaussian opacity to a signed distance field (SDF) via a NeuS-like method to provide geometry constraints for detailed textured mesh extraction. When to choose: For text-driven generation requiring detailed textured mesh extraction via SDF constraints.

## Operating characteristics
- **Time Complexity:** Training time is reduced compared to per-frame optimization methods, taking minutes depending on resolution and network size [S3, unofficial]. Rendering is real-time (e.g., 166 FPS) [S3, unofficial].
- **Memory Complexity:** Memory usage is dominated by the number of Gaussians and the size of the neural networks [G].
- **Strengths:** Real-time rendering, high-fidelity reconstruction, and ability to handle dynamic scenes [S3, unofficial].
- **Limitations:** Not given in the sources. [G]
- **When to use:** When real-time dynamic human avatar rendering is required and SMPL prior is applicable [S1][S2, S3, unofficial].
- **When not to use:** Not given in the sources. [G]

## Background
Gaussian Avatar was introduced as a method to leverage the SMPL model as a prior for reconstructing full-body avatars using pose features to predict Gaussian parameters through a feed-forward network [S1][S2, unofficial]. It builds on the foundation of 3D Gaussian Splatting and aims to enable dynamic avatar reconstruction and realistic novel animation in real time [S3, unofficial]. The method addresses the limitations of static 3DGS by incorporating an optimizable tensor with a dynamic appearance network to better capture dynamics [S3, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S3] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
