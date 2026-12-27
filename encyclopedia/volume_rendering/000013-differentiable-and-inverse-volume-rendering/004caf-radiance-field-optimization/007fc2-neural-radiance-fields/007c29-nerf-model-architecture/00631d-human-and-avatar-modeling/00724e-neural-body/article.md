# Neural Body

Also called: Neural Actor (NA)

## Overview
Neural Body synthesizes novel views of dynamic human avatars from sparse multi-view videos by combining Neural Radiance Fields with a parametric human body model [S1][S2, unofficial]. It solves the rendering problem for articulated, moving bodies where standard NeRF fails due to temporal inconsistency and complex non-rigid deformation [S1]. Unlike static NeRF or methods requiring dense input views (e.g., NeuralVolumes), Neural Body warps observation-space coordinates into a canonical space via a deformable mesh (SMPL) to enable a single static NeRF representation [S1][S2, unofficial]. Builds on [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) [G].

## How it works
**Inputs and Outputs:**
- **Inputs:** Sparse multi-view video frames of a human performer; camera parameters (intrinsics, extrinsics) for each view; pose parameters $\theta$ (e.g., SMPL joint angles) for each frame, typically estimated via a prior human pose estimation algorithm [S1][S2, unofficial].
- **Outputs:** A trained neural radiance field $F$ and a set of latent codes $Z$ anchored to the SMPL mesh; rendered RGB images and depth maps for novel viewpoints and poses [S1][S2, unofficial].

**Data Structures:**
1. **SMPL Model:** A parametric human body model with $V$ vertices (typically 6,890 for SMPL) [G]. It provides a skeletal structure with 24 joints and skinning weights $w^s$ for each vertex [S1][S2, unofficial][S5].
2. **Latent Codes:** A 16-dimensional latent code $Z \in \mathbb{R}^{16}$ is attached to each vertex of the SMPL model [S1]. These codes are shared across all frames and poses for a given subject [S2, unofficial].
3. **Neural Radiance Field (NeRF):** A Multi-Layer Perceptron (MLP) $F$ that takes canonical position $\mathbf{x}'$, viewing direction $\mathbf{d}$, and pose-dependent features as input to predict volume density $\sigma$ and color $\mathbf{c}$ [S1][S2, unofficial].

**Numbered Steps:**
1. **Rigid & Non-Rigid Deformation:** Fit the SMPL model to the human in the current frame to obtain pose parameters $\theta$ [S1][S2, unofficial]. Deform the SMPL mesh to a canonical pose using an inverse-skinning transformation $\mathcal{S}$ [S5]. For a sample point $\mathbf{p}$, compute the canonical position $\mathbf{p}'$ by combining rigid deformation and a pose-dependent non-rigid correction field $\text{MLP}_d$:
   $$\mathbf{p}' = \mathcal{S}(\mathbf{p}, \mathcal{M}, w^s) + \text{MLP}_d(R_d, R_v, F_p)$$
   where $\mathcal{M}$ is the SMPL mesh, $w^s$ are skinning weights, $R_d \in \mathbb{R}^{24}$ models distances to the 24 SMPL joints, $R_v \in \mathbb{R}^{72}$ models directions to the joints, and $F_p$ is an aggregated pixel alignment feature [S5].
2. **Feature Aggregation:** Fetch the pixel alignment feature $f_q^k$ for view $k$ at the projected location of $\mathbf{p}$ [S5]. Compute the aggregated feature $F_p$ as a weighted sum:
   $$F_p = \sum_{k=1}^{K} w_q^k f_q^k$$
   where blending weights $w_q^k$ are estimated by an MLP $\text{MLP}_B$ using the view direction and features [S5].
3. **Ray Sampling:** For a target camera pose, cast rays $\mathbf{r}$ [G].
4. **Sampling:** Sample $N$ points $\mathbf{p}_i$ along each ray between near and far bounds [G].
5. **Transformation:** For each point $\mathbf{p}_i$, compute its canonical position $\mathbf{p}_i'$ using the deformation formula from Step 1 [S1][S2, unofficial].
6. **Query NeRF:** Input $\mathbf{p}_i'$, viewing direction $\mathbf{d}_i$, and features $F_{p_i}$ into the NeRF MLP $F$ to predict volume density $\sigma_i$ and color $\mathbf{c}_i$ [S1][S2, unofficial][S5].
7. **Compositing:** Compute the ray color $C_\mathbf{r}$:
   $$C_\mathbf{r} = \sum_{i=1}^{N} T_i \alpha_i \mathbf{c}_i$$
   where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$, $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$, and $\delta_i$ is the distance between adjacent samples [S2, unofficial][S5].

**Parameters:**
- Latent code dimension: 16 [S1].
- SMPL joints: 24 [S5].
- Distance vector dimension $R_d$: 24 [S5].
- Direction vector dimension $R_v$: 72 [S5].
- Typical input views: 4 synchronized views [S2, unofficial].

**Edge Cases and Pitfalls:**
- **SMPL Fit Quality:** Inaccurate SMPL fitting leads to artifacts in the canonical space, as the NeRF must compensate for large errors [S5].
- **Artifacts in 3D Extraction:** Extracting explicit 3D meshes from voxel density can produce artifacts due to the implicit nature of the representation [S3].
- **Sparse Views:** The method is designed for sparse views (e.g., 4), but performance degrades if views are extremely limited or occluded [S2, unofficial].

## Subtopics

### NECA
A customizable neural avatar framework enabling photorealistic rendering under arbitrary pose, view, and lighting, with fine-grained editing of shape, texture, and shadow [S1]. It sets itself apart by learning human representation jointly in a canonical space and a surface-based UV-tangent space to capture both shared structure and high-frequency pose-dependent detail [S1]. Geometry, albedo, and shadow are predicted via separate MLPs [S1]. Choose it when explicit control over lighting, shadow, and fine-grained appearance editing is required [G].

### Pose Embedded Non-rigid Human Deformation
A deformation field that warps a human body from a current time frame to a common canonical pose to allow NeRF to receive static sampling queries, addressing the limitation of MLPs learning subtle displacements rather than large deformations [S5]. It sets itself apart by explicitly separating rigid inverse-skinning from a pose-dependent non-rigid correction field $\text{MLP}_d$ [S5]. Choose it when large non-rigid deformations (e.g., loose clothing) cause standard MLP deformation fields to fail [G].

### HVTR
A method using the SMPL model to represent deformation states, explicitly unwarping surrounding 3D space into a canonical pose where the NeRF is embedded [S2, unofficial]. It sets itself apart by conditioning the NeRF MLP with additional 2D texture maps defined on the SMPL surface to improve high-fidelity detail recovery [S2, unofficial]. Choose it when recovering fine geometric and appearance details from sparse inputs is critical [G].

### H-NeRF
A technique for temporal 3D reconstructions of humans using a structured implicit body model with signed distance fields (SDF), requiring sparse videos from synchronized and calibrated cameras [S2, unofficial]. It sets itself apart by using SDFs instead of raw density, resulting in sharper renderings and more complete geometry for challenging subjects [S2, unofficial]. Choose it when explicit, high-fidelity mesh extraction is a priority over raw NeRF density [G].

### IM Avatar
Extends NeRFace based on skinning fields used to deform the canonical NeRF volume given novel expression and pose parameters [S2, unofficial]. It sets itself apart by adapting facial NeRF techniques to full-body skinning fields for expression-driven deformation [S2, unofficial]. Choose it when focusing on facial or upper-body expression control rather than full-body motion [G].

## Operating characteristics
- **Time Complexity:** Training time is comparable to standard NeRF but requires additional computation for SMPL fitting and latent code optimization [G].
- **Memory Complexity:** Requires storing the SMPL model, latent codes ($16 \times V$ dimensions), and the NeRF MLP weights [S1].
- **Measured Performance:** Achieves high visual accuracy for learned human models from sparse inputs (e.g., 4 views) [S2, unofficial]. Competes favorably with rigid NeRF and NeuralVolumes, which assume denser input sets [S2, unofficial].
- **Scaling:** Scales to novel views and poses within the range of the training data. Generalization to unseen poses is limited by the SMPL prior and the capacity of the deformation field [S1, S5].
- **Strengths:** Handles articulated bodies and non-rigid deformations; works with sparse multi-view inputs; enables novel view synthesis and pose interpolation [S1][S2, unofficial].
- **Limitations:** Dependent on the accuracy of the SMPL model; artifacts can occur if SMPL fit is poor; extracting explicit meshes can be noisy [S3, S5].
- **When to use:** When rendering dynamic human avatars from sparse multi-view videos is required [S4].
- **When not to use:** When dense multi-view input is available (other methods may be simpler); when explicit high-fidelity mesh extraction is critical without post-processing [G].

## Background
Neural Body was proposed by Peng et al. in December 2020 [S1][S2, unofficial]. It was one of the first methods to apply NeRF volume rendering to human avatars with moving poses from videos, using a vertex-based deformable human body model (SMPL) [S1]. The method established a popular paradigm for animating articulated bodies using a baseline skeleton and a neural deformation field, inspiring subsequent works such as A-NeRF, Animatable NeRF, and NeuMan [S1]. It addressed the limitations of standard NeRF, which struggled with moving bodies, by enabling interpolation between frames and poses [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
[S4] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
[S5] HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs, https://doi.org/10.1109/cvpr52688.2022.00759, fetched 2026-10-26
