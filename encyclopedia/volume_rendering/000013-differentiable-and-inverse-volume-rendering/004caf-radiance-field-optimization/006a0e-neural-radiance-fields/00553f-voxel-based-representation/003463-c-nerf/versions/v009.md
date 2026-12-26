# C-NeRF
Also called: Volume Basis
## Overview
C-NeRF is a voxel-based neural rendering method that employs a 3D Convolutional Neural Network (CNN) to generate feature volumes, which are subsequently processed by a Multi-Layer Perceptron (MLP) to predict radiance fields [S2]. It replaces the fully connected MLP of standard NeRF with a convolutional architecture for feature extraction to better capture local spatial correlations [G]. Unlike its sibling [FastNeRF](7183-fastnerf.md), which optimizes for speed via sparse voxel structures, C-NeRF uses dense shared 3D convolutions for volumetric feature representation [S2].
## How it works
**Inputs and Outputs:**
*   Input: 3D spatial coordinates $\mathbf{x} = (x, y, z)$ and viewing direction $\mathbf{d} = (d_x, d_y, d_z)$ [G].
*   Output: Volume density $\sigma$ and view-dependent color $\mathbf{c}$ [G].

**Data Structures:**
The method utilizes a 3D voxel grid. The core data structure is a feature volume $V \in \mathbb{R}^{H \times W \times D \times C}$, where $H, W, D$ are the spatial dimensions of the voxel grid and $C$ is the channel dimension of the features extracted by the 3D CNN [S2].

**Algorithm:**
1.  **Voxelization:** The scene is discretized into a 3D voxel grid [G].
2.  **Feature Extraction:** A 3D CNN processes the input coordinates to produce a dense feature volume $V$ [S2].
3.  **Ray Sampling:** For a given ray $\mathbf{r}$, sample $N$ points $\mathbf{x}_i$ along the ray within the voxel grid bounds [G].
4.  **Feature Interpolation:** For each sample point $\mathbf{x}_i$, trilinearly interpolate the feature vector $\mathbf{f}_i$ from the surrounding voxels in the feature volume $V$ [G].
5.  **Radiance Prediction:** Concatenate the interpolated feature $\mathbf{f}_i$ with the viewing direction $\mathbf{d}$ and pass it through a shared MLP [S2].
    *   The MLP outputs the density $\sigma_i$ and color $\mathbf{c}_i$ for the sample point [S2].
6.  **Volume Rendering:** Compute the final color $\hat{C}(\mathbf{r})$ using the standard emission-absorption model:
    $$
    \hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
    $$
    where $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the accumulated transmittance [G].

**Parameters:**
*   Voxel Grid Resolution: Not given in the sources [S2].
*   CNN Architecture: Not given in the sources [S2].
*   MLP Architecture: Not given in the sources [S2].

**Edge Cases and Pitfalls:**
*   **High-Frequency Loss:** The single shared MLP structure tends to lose details in high-frequency regions of the image [S2].
## Subtopics

### [MVSNeRF](11941-mvsnerf.md)
MVSNeRF is a generalizable neural rendering method that reconstructs a neural radiance field from a sparse set of input views (typically three) using fast network inference, without requiring per-scene optimization. It solves the problem of view synthesis from few images by combining deep multi-view stereo (MVS) techniques with physically based volume rendering. Unlike its sibling [C-NeRF](7275-c-nerf.md), which uses a 3D CNN on a fixed voxel grid, MVSNeRF constructs a plane-swept cost volume in the reference view's frustum to explicitly encode geometry-aware scene reasoning before regressing the radiance field. This approach significantly outperforms concurrent generalizable methods like [PixelNeRF](link) and [IBRNet](link) in both rendering quality and depth accuracy.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S2].
*   **Memory Complexity:** Not given in the sources [S2].
*   **Measured Performance:** Quantitative performance metrics for C-NeRF are not provided in the sources [S2].
*   **Strengths:** Uses 3D CNNs to produce feature volumes, which captures local spatial correlations more effectively than fully connected MLPs for dense volumetric data [S2].
*   **Limitations:** Tends to lose details in high-frequency regions due to the single shared MLP structure [S2].
*   **When to use:** When a convolutional approach is preferred for volumetric feature extraction and per-scene optimization is acceptable [G].
*   **When not to use:** When high-frequency detail preservation is critical or when generalization to unseen scenes without per-scene optimization is required [G].
## Background
C-NeRF was introduced as a follow-up work to Neural Volumes [S2]. It adopts a 3D CNN to produce feature volumes and appends a NeRF-like MLP to predict radiance fields [S2]. It is frequently used as a baseline method for comparison in dynamic scene rendering research [S2].
## Sources
[S1] HexPlane: A Fast Representation for Dynamic Scenes, https://doi.org/10.1109/cvpr52729.2023.00021, fetched 2026-10-26
[S2] Representing Volumetric Videos as Dynamic MLP Maps, https://arxiv.org/abs/2304.06717, fetched 2026-10-29
