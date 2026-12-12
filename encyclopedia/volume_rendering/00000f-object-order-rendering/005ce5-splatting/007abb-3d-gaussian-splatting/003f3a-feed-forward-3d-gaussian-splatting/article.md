# Feed-forward 3D Gaussian Splatting

Also called: 3D Gaussian Splatting (3D-GS), 3D Gaussian Splatting (3DGS) Rendering Pipeline, 3D-GS, Kerbl et al. 2023, Standard 3DGS

## Overview
Feed-forward 3D Gaussian Splatting is an explicit scene representation technique that reconstructs a 3D scene from 2D images by predicting a collection of anisotropic Gaussian primitives directly via a neural network, enabling real-time novel view synthesis via differentiable rasterization [S6, S4, S5]. It sets itself apart from implicit neural representations like NeRF by bypassing dense volumetric sampling, and from iterative optimization-based 3DGS by predicting the primitive parameters directly via a feed-forward neural network (e.g., a multi-view Transformer) rather than learning them through gradient descent per scene [S6].

## How it works
**Inputs and Outputs:**
*   **Input:** $N$ RGB images of resolution $H \times W$ with known camera intrinsics and extrinsics [S6].
*   **Output:** A set of $M$ 3D Gaussian primitives, each defined by mean position, covariance, opacity, and view-dependent color [S5, S7].

**Data Structures:**
Each 3D Gaussian primitive $i$ is parameterized by the following attributes [S1, S4]:
*   **Mean Position:** $\boldsymbol{\mu}_i \in \mathbb{R}^3$ (spatial center in world space) [S1, S2].
*   **Covariance Matrix:** $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$ (shape/orientation) [S1, S2]. To ensure positive semi-definiteness during optimization, $\boldsymbol{\Sigma}$ is decomposed into a rotation matrix $\mathbf{R}$ and a scaling matrix $\mathbf{S}$ [S4]:
    $$ \boldsymbol{\Sigma} = \mathbf{R} \mathbf{S} \mathbf{S}^T \mathbf{R}^T $$
    where $\mathbf{R}$ is parameterized by a quaternion $\mathbf{q} \in \mathbb{R}^4$ [S1, S3], and $\mathbf{S} = \text{diag}(\mathbf{s})$ with $\mathbf{s} \in \mathbb{R}^3$ being the scale vector [S2, S3].
*   **Opacity:** $\alpha_i \in [0, 1]$ (or $o_i$) [S1, S3].
*   **Color:** Represented by spherical harmonics (SH) coefficients $\mathbf{c}_{SH} \in \mathbb{R}^{3 \times (k+1)}$, where $k$ is the order of SH, allowing for view-dependent color [S4, S6].

**Rendering Pipeline (Rasterization):**
The rendering process projects the 3D Gaussians onto the 2D image plane and composites them [S7].

1.  **Projection:** Transform the 3D Gaussian from world space to camera space using the viewing transformation matrix $\mathbf{W}$ (or $\mathbf{T}_{Cw}$) [S8, S7]. Compute the Jacobian $\mathbf{J} \in \mathbb{R}^{2 \times 3}$ of the projective transformation $\pi$ [S8].
2.  **2D Covariance:** Calculate the projected 2D covariance matrix $\boldsymbol{\Sigma}_{2D}$ (or $\tilde{\boldsymbol{\Sigma}}$) [S2, S4]:
    $$ \boldsymbol{\Sigma}_{2D} = \mathbf{J} \mathbf{W} \boldsymbol{\Sigma} \mathbf{W}^T \mathbf{J}^T $$
    The resulting 2D covariance is the upper-left $2 \times 2$ submatrix of the projected $3 \times 3$ covariance [S7].
3.  **2D Mean:** Compute the projected 2D mean $\boldsymbol{\mu}_{2D}$:
    $$ \boldsymbol{\mu}_{2D} = \pi(\mathbf{W} \boldsymbol{\mu}) $$
    [S4, S7].
4.  **Gaussian Evaluation:** For a pixel at coordinate $(u, v)$, evaluate the 2D Gaussian function $\mathcal{G}$ [S7]:
    $$ \mathcal{G}(u, v) = \exp \left( -\frac{1}{2} \left( (u, v) - \boldsymbol{\mu}_{2D} \right)^T \boldsymbol{\Sigma}_{2D}^{-1} \left( (u, v) - \boldsymbol{\mu}_{2D} \right) \right) $$
    [S7].
5.  **Alpha Blending:** Render the pixel color $C$ using front-to-back alpha compositing, sorting primitives by depth [S6, S7]:
    $$ C(\mathbf{p}) = \sum_{i=1}^K \mathbf{c}_i \alpha_i \mathcal{G}_i^{\text{2D}}(\mathbf{p}) \prod_{j=1}^{i-1} (1 - \alpha_j \mathcal{G}_j^{\text{2D}}(\mathbf{p})) $$
    where $\mathbf{c}_i$ is the color, $\alpha_i$ is the opacity, and $K$ is the number of splats overlapping the pixel [S6]. Note: In some formulations, the opacity factor $o_i$ is multiplied by the Gaussian weight to get the effective alpha $\alpha_i = o_i \mathcal{G}_i^{\text{2D}}(\mathbf{p})$ [S1, S3].

**Feed-forward Prediction (Training/Inference):**
To predict primitives directly from images without per-scene optimization, a feed-forward model (e.g., based on GS-LRM) is used [S6]:
1.  **Feature Extraction:** Extract per-pixel features by concatenating RGB values with Plücker ray embeddings [S6].
2.  **Patch Encoding:** Group features into non-overlapping $p \times p$ image patches and encode them using a shallow CNN to obtain patch features of channel dimension $C$ [S6].
3.  **Tokenization:** Flatten patch features from all $N$ views into a sequence of $N \times \frac{HW}{p^2}$ tokens, denoted as $\{\mathbf{X}\}$ [S6].
4.  **Transformer Processing:** Process tokens $\{\mathbf{X}\}$ with a multi-view Transformer to produce latent features $\{\mathbf{Z}\}$:
    $$ \{\mathbf{Z}\} = \text{Transformer}_{MV}(\{\mathbf{X}\}) $$
    [S6].
5.  **Primitive Generation:** Apply a linear projection to each latent token to produce an initial set of Gaussian primitives $\{\mathbf{G}_k\}$ and feature vectors $\{\mathbf{F}_k\}$:
    $$ \{\mathbf{G}_k, \mathbf{F}_k\} = \text{Linear}(\{\mathbf{Z}\}) $$
    [S6].

**Parameters:**
*   **SH Order ($k$):** Determines the number of coefficients for view-dependent color [S4].
*   **Patch Size ($p$):** Size of image patches for tokenization [S6].
*   **Densification Thresholds:** In iterative 3DGS, gradients $\nabla_{\boldsymbol{\mu}_{proj}} \mathcal{L}$ are used to clone or split Gaussians [S8]. In feed-forward, this is replaced by the network's capacity and training data [S6].

**Edge Cases and Pitfalls:**
*   **Needle-like Artifacts:** Gaussians with low spectral entropy and high condition number can become needle-like, failing to split if they have small positional gradients, leading to artifacts [S8].
*   **Semantic Abstraction Gap:** The raw representation is a "sea of points" without high-level structural understanding, making entity grouping difficult [S5].
*   **Physical Plausibility:** Direct manipulation or naive prediction may not respect lighting coherence or shadows [S5].
*   **Structural Coherence:** Primitives are disconnected; deleting or missing sections can leave hollow voids [S5].

## Subtopics

### EffGS
EffGS is an acceleration framework for 3D Gaussian Splatting that improves training and rendering efficiency while maintaining high-fidelity reconstruction in both bounded and large-scale scenes [S1].

### [4D Gaussian Splatting](7992-4d-gaussian-splatting.md)
4D Gaussian Splatting (4DGS) extends 3D Gaussian Splatting to model dynamic scenes by treating time as a fourth dimension, enabling the reconstruction and real-time rendering of 3D videos from arbitrary viewpoints and timestamps. Unlike static 3DGS which assumes a fixed scene, 4DGS captures spatiotemporal deformations of position, rotation, scale, and appearance, allowing for the generation of novel views at any continuous time $t$. It distinguishes itself from deformation-field methods (e.g., Dynamic3DGS) by maintaining a canonical set of Gaussians transformed by a learned field, and from naive temporal extensions by using coherent 4D covariance structures or explicit spatiotemporal encoders to ensure smooth motion and appearance interpolation.

### [Analytic-Splatting](8084-analytic-splatting.md)
Analytic-Splatting is a rendering method that replaces the point-sampling of 2D Gaussians in 3D Gaussian Splatting with an analytical approximation of the integral of the Gaussian signal over the pixel window area to reduce aliasing artifacts during zooming or resolution changes. It sets itself apart from standard 3D Gaussian Splatting by integrating over the pixel domain rather than sampling at the center, and from Mip-Splatting by using a conditioned logistic approximation of the CDF instead of a Gaussian low-pass filter, thereby preserving high-frequency details that Mip-Splatting may suppress.

### iVR-GS
iVR-GS is a method for real-time editing of transfer functions and lighting during neural volume rendering using editable and composable 3DGS primitives, overcoming the limitation of baked visual parameters [S9, unofficial]. It composes multiple basic models trained on disjoint transfer function ranges, extends Gaussian primitives with normals and shading coefficients to incorporate Blinn-Phong reflection, and enables real-time editing of color, opacity, and lighting at inference [S9, unofficial]. Reconstruction quality is approximately 32–34 dB PSNR for novel view synthesis and 30–33 dB for relighting [S9, unofficial]. Vector quantization achieved 7.2× compression (6.2 MB vs. 44.8 MB) while maintaining accuracy within 0.06 dB [S9, unofficial]. Model size scales linearly with the number of basic scenes, reaching gigabyte-level for hundreds of transfer functions [S9, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering is $O(M)$ per pixel where $M$ is the number of overlapping Gaussians, but typically constant per pixel due to tile-based rasterization [S7]. Feed-forward inference complexity for the transformer processing is Not given in the sources.
*   **Memory Complexity:** $O(M)$ to store the Gaussian primitives [S5].
*   **Performance:** Enables real-time rendering (often >60 FPS) on modern GPUs [S4, S5].
*   **Strengths:** Explicit representation allows for direct manipulation and efficient rendering; high visual fidelity [S5].
*   **Limitations:** Large number of primitives can lead to high memory usage; needle-like artifacts can occur [S8]; lack of semantic structure [S5].

## Background
3D Gaussian Splatting (3DGS) was introduced by Kerbl et al. in 2023 [S1, S4, S7]. It emerged as an explicit alternative to implicit neural representations like NeRF, offering real-time rendering capabilities by representing the scene as a collection of Gaussian primitives [S4, S8]. The method has since been extended to feed-forward prediction models (e.g., GS-LRM) to enable rapid reconstruction without per-scene optimization [S6].

## Sources
[S1] NLI4VolVis: Natural Language Interaction for Volume Visualization via LLM Multi-Agents and Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3633888, fetched 2026-10-26
[S2] SplatLoc: 3D Gaussian Splatting-based Visual Localization for Augmented Reality., https://doi.org/10.1109/tvcg.2025.3549563, fetched 2026-10-26
[S3] PFGS: High Fidelity Point Cloud Rendering via Feature Splatting, https://doi.org/10.1007/978-3-031-73010-8_12, fetched 2026-10-26
[S4] DisC-GS: Discontinuity-aware Gaussian Splatting, https://arxiv.org/abs/2405.15196v2, fetched 2026-10-26
[S5] Implicit vs. explicit a comparative survey on NeRF and 3DGS for large-scale aerial scene editing, https://link.springer.com/article/10.1007/s10791-026-10029-9, fetched 2026-10-26
[S6] Learning Efficient Fuse-and-Refine for Feed-Forward 3D Gaussian Splatting, https://arxiv.org/abs/2503.14698v2, fetched 2026-10-27
[S7] Resolution Where It Counts: Hash-based GPU-Accelerated 3D ..., https://arxiv.org/abs/2511.21459, fetched 2026-10-29
[S8] Spectral-GS: Taming 3D Gaussian Splatting with Spectral Entropy, https://doi.org/10.1145/3757377.3763907, fetched 2026-10-29
[S9] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
