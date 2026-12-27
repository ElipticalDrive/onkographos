# Normal Supervision and Reconstruction


## Overview
This family of methods addresses the lack of explicit geometric constraints in standard 3D Gaussian Splatting (3DGS), which often results in noisy normals, floating artifacts, and poor mesh quality, particularly in textureless regions [S2]. By incorporating normal supervision—derived from depth gradients, monocular predictions, or photometric stereo constraints—these methods enforce surface-aligned geometry, enabling high-quality mesh extraction via Poisson reconstruction [S1][S2]. What sets this family apart from sibling methods like [Gaussian Frosting Layer Creation](12579-gaussian-frosting-layer-creation.md) or [Ambiguous Gaussians Removal](19220-ambiguous-gaussians-removal.md) is the direct optimization of Gaussian orientations and positions against external normal cues, rather than relying solely on photometric fidelity or post-hoc filtering [S1][S2].

## Shared principles
All methods in this family share the goal of aligning the 3D Gaussian primitives with the true surface geometry of the scene [S1][S2]. They achieve this by introducing a normal regularization loss term into the optimization objective [S1][S2][S3]. The core mechanism involves rendering or estimating a normal map from the current Gaussian representation and comparing it against a target normal map [S2][S3]. The target normals are typically obtained from:
1. Monocular depth/normal prediction networks (e.g., Omnidata, MiDaS) [S1][S2][S3].
2. Gradients of an estimated Signed Distance Function (SDF) or depth map [S1][S3].
3. Multi-light photometric stereo constraints [S1][S2].

The rendered normal $\hat{\mathbf{n}}_{uv}$ for a pixel $(u,v)$ is generally computed via alpha compositing of the normals associated with the contributing Gaussians $M$:
$$ \hat{\mathbf{n}}_{uv} = \frac{\sum_{i \in M} \mathbf{n}_i \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)}{\sum_{i \in M} \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)} $$
where $\mathbf{n}_i$ is the normal vector of Gaussian $i$, $\alpha_i$ is its opacity, and the product term represents the transmittance from preceding Gaussians in depth order [S2][S3]. The loss function typically combines L1 distance and cosine similarity (or angular loss) between the rendered normal $\hat{\mathbf{n}}_{uv}$ and the target normal $\mathbf{n}_{target, uv}$:
$$ L_n = \sum_{uv} \left( \| \hat{\mathbf{n}}_{uv} - \mathbf{n}_{target, uv} \|_1 + (1 - \hat{\mathbf{n}}_{uv} \cdot \mathbf{n}_{target, uv}) \right) $$
[S2][S3]. Some variants introduce confidence weighting to handle inconsistencies in monocular predictions across views [S3], or use depth gradients to derive pseudo-normals when explicit normal storage is not available [S1].

## Subtopics

### [3D Gaussian Splatting with Normal Information for Mesh Extraction](12069-3d-gaussian-splatting-with-normal-information-for-mesh-extra.md)
This method extends 3DGS by estimating a Signed Distance Function (SDF) from the Gaussian depth and aligning its gradient with external monocular normals. It distinguishes itself by explicitly estimating an SDF from the Gaussian depth and aligning its gradient with external monocular normals, rather than relying solely on explicit normal storage or photometric stereo constraints. It is chosen when high-quality surface mesh extraction is required from sparse SfM initialization, as it enforces surface-aligned geometry through SDF gradient supervision.

### [DN-Splatter](13430-dn-splatter.md)
DN-Splatter enhances 3DGS by incorporating depth and normal priors to improve geometric reconstruction in challenging indoor scenes. It explicitly regularizes Gaussian positions and orientations using sensor or monocular depth and normal cues, enabling direct mesh extraction via Poisson surface reconstruction. It is chosen when sensor depth (e.g., LiDAR) is available, as it uses an adaptive depth loss that lowers penalties in regions with large RGB gradients to handle edge uncertainties.

### [Gaussian Splatting Photometric Stereo](14017-gaussian-splatting-photometric-stereo.md)
This is a calibrated photometric stereo method that represents the scene exclusively using 3D Gaussians to estimate surface normals and albedo. It solves the inverse problem of recovering geometry from multi-light images by optimizing Gaussian parameters to minimize a combined photometric and normal regularization loss. It differs from standard 3DGS by incorporating normal alignment constraints derived from depth gradients to ensure the Gaussians align with the true object surface. It is chosen for scenes with controlled lighting where explicit physical image formation models are preferred over deep learning-based photometric stereo.

### Normal Reconstruction via Depth Gradient
- **Definition:** A strategy to estimate scene normals in 3DGS by improving depth estimation and using the depth gradient to derive pseudo normals, which guide the optimization of normals stored in 3D Gaussians [S1].
- **Formula:** Pseudo normals $\hat{n}_{\hat{D}}$ are derived from the depth map gradient: $\hat{n}_{\hat{D}} = \nabla_{uv} \hat{D}$ [S1].

### Normal Vector Learning via 2D Lifting
- **Definition:** Learning 3D normal vectors by rendering normals from the 3D Gaussian field and comparing them with predictions from an off-the-shelf 2D normal estimation network (Omnidata) [S2].
- **Step:** Render the normal vector $\hat{\mathbf{n}}_{uv}$ for each pixel $(u,v)$ by alpha-blending the normal vectors $\mathbf{n}_i$ of the Gaussians, weighted by their opacity $\alpha_i$ and the transparency of preceding Gaussians in depth order [S2].
- **Formula:** $L_n = \sum_{(u,v)} (1 - \langle \hat{\mathbf{n}}_{uv} \cdot \mathbf{n}_{uv} \rangle)$. Where $\hat{\mathbf{n}}_{uv}$ is the rendered normal at pixel $(u,v)$, and $\mathbf{n}_{uv}$ is the predicted normal from the 2D network. $\hat{\mathbf{n}}_{uv} = \sum_i \mathbf{n}_i \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)$ [S2].

### View-Consistent D-Normal Regularization
- **Definition:** A regularizer that uses a normal prior $N$ from a pretrained monocular deep neural network to supervise the rendered normal map $\hat{N}$ with L1 and cosine losses [S3].
- **Step:** Render the depth map $\hat{D}$ by weighted summing the intersection depths $d_i$. Convert the rendered depth $\hat{D}$ to a D-Normal $\bar{N}_d$ by back-projecting the depth map into point clouds $\{d_k(n, p)\}$ with the camera intrinsic matrix [S3]. Compute the confidence term $w$ as the cosine distance between the rendered normal $\hat{N}_d$ and predicted normal $N$ to emphasize high certainty areas [S3].
- **Formula:** $L_n = \| \hat{N} - N \|_1 + (1 - \hat{N} \cdot N)$, where $\hat{N} = (\sum_{i \in M} \mathbf{n}_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)) / (\sum_{i \in M} \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j))$ [S3]. $\bar{N}_d(n, p) = (\nabla_v d(n, p) \times \nabla_h d(n, p)) / |\nabla_v d(n, p) \times \nabla_h d(n, p)|$, where $\nabla_v$ and $\nabla_h$ are horizontal and vertical finite differences from neighboring points [S3]. $L_{dn} = \| \bar{N}_d - N \|_1 + (1 - \bar{N}_d \cdot N)$ [S3]. $L_{dn} = w * (\| \bar{N}_d - N \|_1 + (1 - \bar{N}_d \cdot N))$ [S3]. $L_{total} = L_{RGB} + \lambda_1 L_s + \lambda_2 L_n + \lambda_3 L_{dn}$, with $\lambda_1, \lambda_2,$ and $\lambda_3$ balancing the individual components. $L_{RGB}$ includes L1 and D-SSIM losses [S3].

## Background
The challenge of generating reasonable normals within the 3D Gaussian Splatting framework has been highlighted as a significant obstacle for inverse rendering and surface reconstruction [S1]. Standard 3DGS relies on photometric losses, which often lead to imprecise geometry and noisy normals, particularly in textureless regions or where floating artifacts occur [S1][S2]. Early attempts to address this included using depth gradients to derive pseudo-normals [S1] and lifting 2D normal maps to 3D using off-the-shelf networks like Omnidata [S2]. More recent developments, such as View Consistent Depth-Normal Regularizers (VCR-GauS), introduce confidence-weighted D-Normal regularization to handle inconsistencies in monocular predictions across multiple views [S3].

## Sources
[S1] GS-IR: 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.1109/cvpr52733.2024.02045, fetched 2026-10-26
[S2] Planar Gaussian Splatting, https://doi.org/10.1109/wacv61041.2025.00863, fetched 2026-10-26
[S3] VCR-GauS: View Consistent Depth-Normal Regularizer for Gaussian Surface Reconstruction, https://doi.org/10.52202/079017-4434, fetched 2026-10-29
