# Normal Supervision and Reconstruction


## Overview
This family of methods addresses the geometric ambiguity and noisy surface normals inherent in standard 3D Gaussian Splatting (3DGS), which lacks explicit geometric constraints and often produces "floating" artifacts or imprecise meshes [S1][S2]. By incorporating normal supervision—derived from SDF gradients, monocular priors, or photometric stereo models—these methods enforce surface-aligned geometry, enabling high-quality mesh extraction and robust reconstruction in textureless or challenging regions [S1][S2].

## Shared principles
Methods in this family extend the standard 3DGS representation by introducing normal-related supervision signals [S1][S2][S3]. The core mechanism involves rendering or estimating normals and comparing them against a target (ground truth, monocular prediction, or geometric gradient) to compute a regularization loss [S1][S2][S3].

1.  **Normal Representation**:
    *   Some methods explicitly store a normal vector $\mathbf{n}_i \in \mathbb{R}^3$ for each Gaussian $i$, in addition to mean $\mu_i$, covariance $\Sigma_i$, opacity $\alpha_i$, and color [S2][S3].
    *   Others derive normals implicitly from the geometry of the Gaussians, such as the gradient of an estimated Signed Distance Function (SDF) or the depth map [S1].

2.  **Normal Rendering**:
    *   When explicit normals are stored, they are rendered using alpha compositing, similar to color and depth [S2][S3]:
        $$ \hat{\mathbf{n}}_{uv} = \frac{\sum_{i \in M} \mathbf{n}_i \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)}{\sum_{i \in M} \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)} $$
        where $M$ is the set of Gaussians contributing to pixel $(u,v)$, and the denominator normalizes the accumulated vector [S3].
    *   If normals are not explicitly stored, they are derived from the rendered depth map $\hat{D}$ via finite differences (pseudo-normals) or SDF gradients [S1][S3].

3.  **Regularization Loss**:
    *   The primary loss term is a combination of L1 distance and cosine distance between the rendered/derived normal $\hat{\mathbf{n}}$ and the target normal $\mathbf{n}_{target}$:
        $$ \mathcal{L}_{normal} = \|\hat{\mathbf{n}} - \mathbf{n}_{target}\|_1 + (1 - \hat{\mathbf{n}} \cdot \mathbf{n}_{target}) $$
        [S3].
    *   This loss is weighted by a hyperparameter $\lambda$ and added to the standard photometric loss ($\mathcal{L}_{RGB}$) [S1][S3].

4.  **Optimization**:
    *   The normal parameters (if explicit) or the Gaussian positions/covariances (if implicit) are updated via gradient descent to minimize the total loss [S1][S2][S3].
    *   Adaptive density control (splitting/pruning) is interleaved, often with modifications to prevent surface bumps caused by standard densification [S1][S3].

## Subtopics

### [3D Gaussian Splatting with Normal Information for Mesh Extraction](12069-3d-gaussian-splatting-with-normal-information-for-mesh-extra.md)
This method augments standard 3D Gaussian Splatting (GS) with a regularization term based on the gradients of an estimated Signed Distance Function (SDF) to enforce surface-aligned geometry, addressing the imprecise geometry and noisy normals inherent in photometric-only optimization. It differs from sibling methods like [DN-Splatter](13430-dn-splatter.md) and [Gaussian Splatting Photometric Stereo](14017-gaussian-splatting-photometric-stereo.md) by deriving the supervision signal from the gradient of an SDF estimated from rendered depth maps, rather than relying solely on external photometric stereo cues or differentiable normal splatting without SDF constraints.

### [DN-Splatter](13430-dn-splatter.md)
DN-Splatter is a method that enhances 3D Gaussian Splatting (3DGS) by incorporating depth and normal priors to improve geometric reconstruction and photorealism in challenging indoor scenes. It addresses the lack of geometric constraints in standard 3DGS by regularizing optimization with sensor or monocular depth cues and normal alignment, enabling direct mesh extraction. Unlike standard 3DGS which relies solely on photometric loss, DN-Splatter adds adaptive depth and normal losses, distinguishing it from siblings like [3D Gaussian Splatting with Normal Information for Mesh Extraction](12069-3d-gaussian-splatting-with-normal-information-for-mesh-extra.md) by its specific use of gradient-aware depth regularization and sensor-depth initialization.

### [Gaussian Splatting Photometric Stereo](14017-gaussian-splatting-photometric-stereo.md)
Gaussian Splatting Photometric Stereo (GS-PS) is a calibrated photometric stereo method that represents the scene exclusively using 3D Gaussian primitives to estimate surface normals and albedo. It solves the inverse problem of recovering geometry from multi-light images by optimizing Gaussian parameters (position, covariance, color, opacity) to minimize a combined loss of photometric error and normal alignment. Unlike deep learning-based methods that predict normals directly from images, GS-PS optimizes an explicit physical image formation model, offering greater explainability and geometric interpretability of the optimized parameters.

### Normal Reconstruction via Depth Gradient
A strategy to estimate scene normals in 3DGS by improving depth estimation and using the depth gradient to derive pseudo normals, which guide the optimization of normals stored in 3D Gaussians [S1]. Pseudo normals $\hat{n}_{\hat{D}}$ are derived from the depth map gradient: $\hat{n}_{\hat{D}} = \nabla_{uv} \hat{D}$ [S1].

### Normal Vector Learning via 2D Lifting
Learning 3D normal vectors by rendering normals from the 3D Gaussian field and comparing them with predictions from an off-the-shelf 2D normal estimation network (Omnidata) [S2]. The normal vector $\hat{\mathbf{n}}_{uv}$ is rendered for each pixel $(u,v)$ by alpha-blending the normal vectors $\mathbf{n}_i$ of the Gaussians, weighted by their opacity $\alpha_i$ and the transparency of preceding Gaussians in depth order [S2]. The loss is computed as $\mathcal{L}_n = \sum_{(u,v)} (1 - \langle \hat{\mathbf{n}}_{uv} \cdot \mathbf{n}_{uv} \rangle)$, where $\hat{\mathbf{n}}_{uv} = \sum_i \mathbf{n}_i \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)$ [S2].

### View-Consistent D-Normal Regularization
A regularizer that uses a normal prior $\mathbf{N}$ from a pretrained monocular deep neural network to supervise the rendered normal map $\hat{\mathbf{N}}$ with L1 and cosine losses [S3]. The depth map $\hat{D}$ is rendered by weighted summing intersection depths $d_i$, and converted to a D-Normal $\bar{\mathbf{N}}_d$ by back-projecting the depth map into point clouds $\{d_k(\mathbf{n}, \mathbf{p})\}$ with the camera intrinsic matrix [S3]. The confidence term $w$ is computed as the cosine distance between the rendered normal $\hat{\mathbf{N}}_d$ and predicted normal $\mathbf{N}$ to emphasize high certainty areas [S3]. The losses are defined as $\mathcal{L}_n = \|\hat{\mathbf{N}} - \mathbf{N}\|_1 + (1 - \hat{\mathbf{N}} \cdot \mathbf{N})$, $\bar{\mathbf{N}}_d(\mathbf{n}, \mathbf{p}) = \frac{\nabla_v d(\mathbf{n}, \mathbf{p}) \times \nabla_h d(\mathbf{n}, \mathbf{p})}{|\nabla_v d(\mathbf{n}, \mathbf{p}) \times \nabla_h d(\mathbf{n}, \mathbf{p})|}$, $\mathcal{L}_{dn} = w * (\|\bar{\mathbf{N}}_d - \mathbf{N}\|_1 + (1 - \bar{\mathbf{N}}_d \cdot \mathbf{N}))$, and $\mathcal{L}_{total} = \mathcal{L}_{RGB} + \lambda_1 \mathcal{L}_s + \lambda_2 \mathcal{L}_n + \lambda_3 \mathcal{L}_{dn}$ [S3].

## Background
The challenge of generating reasonable normals within the 3D Gaussian Splatting framework was highlighted as a significant obstacle for inverse rendering and surface reconstruction [S1]. Standard 3DGS optimization often leads to "floating" artifacts and imprecise geometry because it lacks explicit geometric constraints [S1][S2]. Early approaches introduced strategies to improve depth estimation and leverage depth gradients to derive pseudo-normals, which then guide the optimization of normals within the 3D Gaussians [S1]. Subsequent work, such as DN-Splatter, incorporated sensor depth and monocular normal priors to address these issues in indoor scenes [S2]. Further developments like VCR-GauS introduced view-consistent D-Normal regularizers to handle inconsistencies in monocular predictions across multiple views, using confidence weighting to stabilize the reconstruction [S3].

## Sources
[S1] GS-IR: 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.1109/cvpr52733.2024.02045, fetched 2026-10-26
[S2] Planar Gaussian Splatting, https://doi.org/10.1109/wacv61041.2025.00863, fetched 2026-10-26
[S3] VCR-GauS: View Consistent Depth-Normal Regularizer for Gaussian Surface Reconstruction, https://doi.org/10.52202/079017-4434, fetched 2026-10-29
