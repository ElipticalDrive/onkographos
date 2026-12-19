# 3DGS-Avatar
## Overview
3DGS-Avatar reconstructs full-body digital humans by combining 3D Gaussians with both non-rigid and rigid transformations derived from an underlying SMPL/SMPL-X model [S2, unofficial][S3, unofficial][S4, unofficial]. It solves the problem of rendering photorealistic, pose-dependent cloth deformation that generalizes effectively to novel poses [S1][S4, unofficial]. It is distinguished from its siblings by its use of a per-Gaussian deformation MLP and a shallow MLP for color representation, replacing standard spherical harmonics [S2, unofficial][S1][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Video sequences of a human subject and fitted SMPL/SMPL-X mesh parameters (shape, pose) [S2, unofficial][S3, unofficial].
*   **Outputs:** A set of 3D Gaussians with attributes and deformation fields that allow rendering the avatar at arbitrary poses [S3, unofficial].

**Data Structures:**
*   **Gaussian Attributes:** Each Gaussian $i$ stores position $\mathbf{p}_i$, rotation $\mathbf{q}_i$, scale $\mathbf{s}_i$ (defining covariance $\Sigma_i$), and opacity $\alpha_i$ [G]. Color is represented by a shallow Multi-Layer Perceptron (MLP) $C(\cdot)$ instead of spherical harmonics coefficients [S1][S4, unofficial].
*   **Deformation Model:** A per-Gaussian deformation MLP $\mathcal{D}(\cdot)$ predicts non-rigid offsets for each Gaussian [S2, unofficial][S4, unofficial].

**Steps:**
1.  **Initialization:** Not given in the sources [G].
2.  **Deformation Prediction:** For a target pose $\theta$, the rigid transformation of the underlying mesh is computed [G]. The per-Gaussian deformation MLP predicts non-rigid offsets to account for cloth dynamics and non-linear deformations [S2, unofficial][S3, unofficial][S4, unofficial].
3.  **Color Prediction:** The shallow MLP predicts the color of each Gaussian based on the viewing direction [S1][S4, unofficial].
4.  **Rendering:** The deformed Gaussians are projected onto the 2D image plane and rendered using standard differentiable rasterization (alpha blending) [G].
5.  **Optimization:** The parameters of the Gaussians and the MLPs are optimized by minimizing the photometric loss between rendered images and ground truth video frames [G]. Geometry priors are applied to regularize the deformation field [S1][S4, unofficial].

**Formulas:**
*   **Deformation:** $\mathbf{p}'_i = \mathbf{T}_{\text{rigid}}(\theta, \beta) \mathbf{p}_i + \Delta \mathbf{p}_i$, where $\mathbf{T}_{\text{rigid}}$ is the rigid transform, $\mathbf{p}_i$ is the canonical position, and $\Delta \mathbf{p}_i$ is the non-rigid offset predicted by the MLP [G].
*   **Color:** $\mathbf{c} = C(\mathbf{v})$, where $\mathbf{v}$ is the view direction and $C(\cdot)$ is the shallow MLP [S1][S4, unofficial].

**Parameters:**
*   **MLP Depth:** Shallow (specific depth not given in the sources) [S1][S4, unofficial].
*   **Regularization:** Geometry priors are applied to the deformation field [S1][S4, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources [G].

## Operating characteristics
*   **Time Complexity:** Training time is not given in the sources [G]. Rendering operates in real-time using standard Gaussian splatting rasterization [S1][S4, unofficial].
*   **Memory Complexity:** Memory usage scales with the number of Gaussians and the size of the MLPs [G].
*   **Performance:** Provides photorealistic rendering with pose-dependent cloth deformation [S1][S4, unofficial].
*   **Strengths:** Generalizes well to novel poses; handles rich cloth details [S1][S4, unofficial].
*   **Limitations:** Requires SMPL/SMPL-X fitting; performance depends on the quality of the deformation MLP [S2, unofficial][S3, unofficial].

## Background
3DGS-Avatar was introduced to address limitations in handling dynamic cloth and novel poses [S1][S4, unofficial]. It builds on the SMPL/SMPL-X model and 3D Gaussian Splatting [S3, unofficial][S4, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
