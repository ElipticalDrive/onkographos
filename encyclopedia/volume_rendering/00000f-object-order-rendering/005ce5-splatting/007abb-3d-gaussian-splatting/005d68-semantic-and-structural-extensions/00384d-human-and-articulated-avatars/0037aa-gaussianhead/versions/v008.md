# GaussianHead


## Overview
GaussianHead reconstructs animatable head avatars by combining a tri-plane representation with motion fields to simulate geometrically changing heads during continuous movements [S1][S2, unofficial]. It renders rich textures, including skin and hair [S1][S2, unofficial]. It builds on the canonical space deformation principles of [Human and Articulated Avatars](8209-human-and-articulated-avatars.md) [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Canonical 3D Gaussians and pose/expression parameters [G].
*   **Outputs:** Rendered image per pixel [G].

**Data Structures:**
*   **Tri-plane Representation:** Stores latent features used alongside motion fields to simulate geometric changes [S1][S2, unofficial].
*   **Motion Fields:** Stores deformation vectors used alongside the tri-plane representation to simulate geometric changes [S1][S2, unofficial].

**Steps:**
1.  **Canonical Initialization:** Initialize 3D Gaussians in a neutral reference pose [G].
2.  **Deformation:** Apply the motion fields and tri-plane representation to simulate geometrically changing heads in continuous movements [S1][S2, unofficial]. The deformation function maps canonical Gaussians to target poses based on parameters [G].
3.  **Rendering:** Accumulate features using the differentiable alpha-blending pipeline from [Human and Articulated Avatars](8209-human-and-articulated-avatars.md) [G].

**Formulas:**
The deformation follows the parent method's canonical mapping:
$$
\mathbf{p}_i^{\text{target}} = D(\mathbf{p}_i^{\text{canonical}}, \theta)
$$
where $\mathbf{p}_i^{\text{canonical}}$ is the canonical position, $\theta$ are the pose/expression parameters, and $D(\cdot)$ is the deformation function [G].

**Parameters:**
*   Tri-plane resolution: Not given in the sources.
*   Motion field network depth: Not given in the sources.

**Edge Cases and Pitfalls:**
*   Precision issues in tri-plane sampling may occur if Gaussian positions fall outside the normalized bounding box [G].
*   Degenerate expressions may cause self-intersections if the motion field lacks regularization [G].

## Subtopics

### FlashAvatar
FlashAvatar embeds a uniform 3D Gaussian field in a parametric face model and learns additional spatial offsets to capture facial details [S2, unofficial]. It pushes the rendering speed to 300 FPS [S2, unofficial].

## Operating characteristics
*   **Measured Performance:** FlashAvatar achieves 300 FPS [S2, unofficial].
*   **Strengths:** Renders rich textures including skin and hair [S1][S2, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to use:** Reconstructing animatable heads with continuous movements and rich textures [S1][S2, unofficial].
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **When not:** Not given in the sources.

## Background
GaussianHead was introduced as part of recent advances in 3D Gaussian splatting for human and articulated avatars [S1][S2, unofficial]. It utilizes tri-plane representations and motion fields to handle geometric changes in head avatars [S1][S2, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
