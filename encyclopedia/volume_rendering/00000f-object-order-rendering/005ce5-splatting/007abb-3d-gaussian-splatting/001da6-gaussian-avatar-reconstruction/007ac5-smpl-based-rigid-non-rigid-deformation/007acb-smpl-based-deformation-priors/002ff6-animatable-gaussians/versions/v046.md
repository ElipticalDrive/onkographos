# Animatable Gaussians
## Overview
Animatable Gaussians reconstructs animatable 3D human avatars by driving 3D Gaussian Splatting (3DGS) with the SMPL-X body model [S1, unofficial]. It distinguishes itself from sibling methods like [3DGS-Avatar](1480-3dgs-avatar.md) (which uses per-Gaussian deformation MLPs) by employing explicit pose-conditioned offsets relative to the SMPL-X rig [S1, unofficial].
## How it works
**Inputs:** Monocular video sequence of a human subject; SMPL-X template mesh and rig [S1, unofficial].
**Outputs:** A set of 3D Gaussians with attributes (position, covariance, opacity, color) and deformation parameters conditioned on pose and expression [S1, unofficial].
**Data Structures:**
*   **Gaussian Set:** Each Gaussian $i$ stores standard 3DGS attributes: base position $\mathbf{p}_0 \in \mathbb{R}^3$ on the SMPL-X mesh, color $\mathbf{c} \in \mathbb{R}^3$, opacity $\alpha \in \mathbb{R}$, scaling $\mathbf{S} \in \mathbb{R}^{3 \times 3}$, rotation $\mathbf{q} \in \mathbb{R}^4$, and an explicit pose-conditioned offset vector $\Delta \mathbf{p}(\theta, \beta)$ parameterized by pose $\theta$ and expression $\beta$ [S1, unofficial].
**Steps:**
1.  **Initialization:** Gaussians are initialized on the SMPL-X template mesh, typically one per triangle or vertex [G].
2.  **Deformation:** For a given pose $\theta$ and expression $\beta$, compute the offset $\Delta \mathbf{p}$ for each Gaussian [S1, unofficial].
3.  **Rendering:** Render the deformed Gaussians using differentiable 3D Gaussian Splatting [G].
4.  **Training:** Optimize Gaussian attributes and offset parameters to minimize photometric loss between rendered and ground-truth images [G].
**Formulas:**
The deformed position is computed as $\mathbf{p}'_i = \mathbf{p}_{\text{SMPL}}(\theta, \beta) + \Delta \mathbf{p}(\theta, \beta)$, where $\mathbf{p}_{\text{SMPL}}$ is the SMPL-X vertex position for the given pose and expression, and $\Delta \mathbf{p}(\theta, \beta)$ is the explicit pose-conditioned offset [S1, unofficial].
**Parameters:**
*   Number of Gaussians: Not given in the sources. [G]
*   Learning rate: Not given in the sources. [G]
**Edge Cases:**
*   Extreme Poses: SMPL-X extrapolation may fail; offsets must be robust to out-of-distribution poses [G].
## Subtopics

### [GSMs](7832-gsms.md)
Gaussian Shell Maps (GSMs) generates animatable 3D humans by combining CNN-based generators with 3D Gaussian Splatting (3DGS) to recreate virtual humans with sophisticated details such as clothing and accessories. It builds multi-layer shells from the SMPL template and binds 3D Gaussians to these shells. By utilizing the differentiable rendering of 3DGS and the generative adversarial network of StyleGAN2, animatable 3D humans are efficiently generated. It is distinguished from sibling methods like [Gaussian Avatar](1479-gaussian-avatar.md), which attaches Gaussians to SMPL-X primitives, and [3DGS-Avatar](1480-3dgs-avatar.md), which initializes Gaussians via random sampling.

## Operating characteristics
*   **Time Complexity:** Rendering is $O(N)$ per pixel, where $N$ is the number of Gaussians [G]. Deformation is $O(1)$ per Gaussian if offsets are precomputed or linearly interpolated [G].
*   **Memory Complexity:** $O(N)$ for Gaussian attributes [G].
*   **Performance:** Not given in the sources. [G]
*   **Strengths:** Explicit rig control [S1, unofficial].
*   **Limitations:** Relies on accurate SMPL-X fitting [G].
## Background
Animatable Gaussians was introduced as part of the broader effort to apply 3D Gaussian Splatting to human avatar reconstruction [G]. It uses the SMPL-X model, which provides a unified body, hand, and face representation [G]. The method is cited in the "Gaussian Splatting — All Variants Cheat Sheet" [S1, unofficial].
## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
