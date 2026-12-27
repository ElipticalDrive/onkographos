# C-NeRF
Also called: Convolutional NeRF, Volume Basis
## Overview
C-NeRF is a voxel-based neural rendering method that replaces the multi-layer perceptron (MLP) of standard Neural Radiance Fields with a 3D convolutional neural network (CNN) to produce feature volumes, which are then decoded by a lightweight MLP to predict radiance fields [S2]. It addresses the high-frequency detail loss associated with single shared MLP structures in dense voxel representations [S2]. Unlike its sibling [FastNeRF](7183-fastnerf.md), which optimizes for speed via hash grids, C-NeRF relies on 3D convolutions to populate a regular grid, trading memory for spatial coherence [S2].
## How it works
**Inputs and Outputs:**
*   **Input:** A set of multi-view images $\{I_k\}$ with known camera poses [G].
*   **Output:** A rendered image $\hat{I}$ for a target view [G].

**Data Structures:**
1.  **Feature Volume $V$:** A 3D tensor stored in a regular grid, populated by a 3D CNN encoder [S2].
2.  **Decoder MLP:** A small neural network that maps latent features $\mathbf{f}$ to density $\sigma$ and color $\mathbf{c}$ [S2].

**Algorithm:**
1.  **Feature Volume Generation:**
    *   Initialize a 3D grid $V \in \mathbb{R}^{H \times W \times D \times C}$ [G].
    *   Pass the input images through a 3D CNN encoder to populate $V$ with spatially coherent latent features [S2].
2.  **Ray Sampling and Interpolation:**
    *   For a camera ray $\mathbf{r}$, sample $N$ points $\mathbf{x}_i$ along the ray within the bounding box of the scene [G].
    *   For each point $\mathbf{x}_i$, retrieve the latent feature vector $\mathbf{f}_i$ from $V$ using trilinear interpolation:
        $$ \mathbf{f}_i = \text{TrilinearInterpolate}(V, \mathbf{x}_i) $$
3.  **Radiance Prediction:**
    *   Pass $\mathbf{f}_i$ through the decoder MLP $f_{\theta_{\text{mlp}}}$ to obtain density $\sigma_i$ and color $\mathbf{c}_i$:
        $$ [\sigma_i, \mathbf{c}_i] = f_{\theta_{\text{mlp}}}(\mathbf{f}_i) $$
    *   Apply a non-negativity activation (e.g., ReLU) to $\sigma_i$ to ensure physical validity [G].
4.  **Volume Rendering:**
    *   Compute the final color $\hat{C}(\mathbf{r})$ using the standard volume rendering equation:
        $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
        where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ is the accumulated transmittance, and $\delta_i$ is the distance between adjacent samples [G].

**Parameters:**
*   **Grid Resolution:** Not given in the sources. [G]
*   **Feature Channels ($C$):** Not given in the sources. [G]
*   **Number of Samples ($N$):** Not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **High-Frequency Loss:** The method tends to lose details in high-frequency regions due to the limited capacity of the single shared MLP decoder [S2].
## Subtopics

### [MVSNeRF](11941-mvsnerf.md)
MVSNeRF is a generalizable neural rendering method that reconstructs a neural radiance field from a sparse set of input views (typically three) using fast network inference, without requiring per-scene optimization. It solves the problem of view synthesis from few images by combining deep multi-view stereo (MVS) techniques with physically based volume rendering. Unlike its sibling [C-NeRF](7275-c-nerf.md), which uses a 3D CNN on a fixed voxel grid, MVSNeRF constructs a plane-swept cost volume in the reference view's frustum to explicitly encode geometry-aware scene reasoning before regressing the radiance field. This approach significantly outperforms concurrent generalizable methods like [PixelNeRF](link) and [IBRNet](link) in both rendering quality and depth accuracy.

## Operating characteristics
*   **Performance:** Produces sharper results than [Neural Volumes](link), which yields blurry outputs, but loses details in high-frequency regions due to its single shared MLP structure [S2].
*   **Limitations:** Loses high-frequency details [S2].
*   **When to use:** As a baseline for evaluating dynamic neural rendering methods [S2].
## Background
C-NeRF was introduced as a follow-up to [Neural Volumes](link), which used a 3D deconvolutional network to produce RGB-Alpha volumes directly [S2]. C-NeRF improves upon this by using a 3D CNN to produce feature volumes and appending a NeRF-like MLP to predict radiance fields [S2]. It is commonly used as a baseline for evaluating dynamic neural rendering methods [S2].
## Sources
[S1] HexPlane: A Fast Representation for Dynamic Scenes, https://doi.org/10.1109/cvpr52729.2023.00021, fetched 2026-10-26
[S2] Representing Volumetric Videos as Dynamic MLP Maps, https://arxiv.org/abs/2304.06717, fetched 2026-10-29
