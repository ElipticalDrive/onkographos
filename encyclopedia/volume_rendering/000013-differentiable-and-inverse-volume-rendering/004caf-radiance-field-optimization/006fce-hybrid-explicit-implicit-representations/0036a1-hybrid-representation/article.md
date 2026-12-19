# Hybrid Representation

Also called: Explicit-Implicit Hybrid

## Overview
Hybrid Representation is a framework for radiance field optimization that combines explicit feature storage with an implicit decoder to efficiently reconstruct and render scenes, addressing the computational expense of pure implicit NeRFs [S1]. It sets itself apart from pure implicit methods by offloading feature retrieval to cheap explicit operations (e.g., interpolation) and from pure explicit methods by using a neural decoder to capture high-frequency details [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $p = (x, y, z)$ in 3D space and a viewing direction $d$ [G].
*   **Output:** Volume density $\sigma(p)$ and color $c(p, d)$ for the query point [S1].

**Data Structures:**
1.  **Explicit Feature Storage ($V$):** A data structure holding feature vectors, commonly implemented as a voxel grid, hash table, or set of basis vectors/matrices [S1].
2.  **Decoder ($D$):** A function, typically a Multi-Layer Perceptron (MLP) or Spherical Harmonics, that maps the retrieved feature vector $v_p$ to physical properties [S1].

**Algorithm Steps:**
1.  **Initialize Storage:** Construct the explicit feature storage $V$ [G].
2.  **Feature Retrieval:** For a query point $p$, retrieve the corresponding feature vector $v_p$ from $V$ [S1].
    *   If $V$ is a voxel grid, perform tri-linear interpolation of the surrounding voxel features to obtain $v_p$ [G].
    *   If $V$ is a hash table, compute the hash of $p$ and retrieve the associated feature vector [G].
3.  **Decoding:** Pass the feature vector $v_p$ through the decoder $D$ to predict the volume density $\sigma(p)$ and color $c(p, d)$ [S1].
4.  **Rendering:** Use standard volume rendering integration along rays passing through the scene, summing the contributions of $\sigma$ and $c$ weighted by transmittance [G].

**Formulas:**
*   Feature retrieval: $v_p = V(p)$ [S1].
*   Baking spatial division: $s_k = \frac{S}{2^k}$, where $S$ is the maximum side length of the scene and $k=0, 1, 2$ correspond to LOD0 (512³), LOD1 (256³), and LOD2 (128³) [S2].
*   Baking voxel property averaging: $c_{i,j,k} = \frac{1}{N_s} \sum_{p=1}^{N_s} F_\theta(\gamma(x_p))$ and $\sigma_{i,j,k} = \frac{1}{N_s} \sum_{p=1}^{N_s} F_\theta(\gamma(x_p))$, where $N_s=8$ sampling points $x_p$ are uniformly collected within voxel $V_{i,j,k}$, $F_\theta$ is the pre-trained implicit NeRF model, and $\gamma(\cdot)$ is the Fourier frequency encoding [S2].

**Parameters:**
*   **Storage Type:** Voxel grid, hash table, or basis vectors [S1].
*   **Decoder Type:** MLP or Spherical Harmonics [S1].
*   **Interpolation Method:** Tri-linear interpolation is standard for voxel grids [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Tri-linear interpolation assumes continuous variation between voxels; sharp discontinuities may require higher resolution or specialized handling [S1].
*   **Boundaries:** Points outside the defined storage domain must be handled (e.g., clamping, zero-padding, or out-of-bounds flags) [G].
*   **Degenerate Input:** Empty regions in the scene may result in sparse feature storage, requiring efficient sparse data structures or padding strategies [S1].

## Subtopics

### HybridNeRF
HybridNeRF combines explicit surface representations with implicit volumetric modeling to achieve high-fidelity novel-view synthesis [S1]. It addresses the computational expense of pure implicit NeRFs and the reconstruction limitations of pure surface-based methods by rendering most of the scene as thin surfaces while modeling challenging regions volumetrically using spatially-varying surfaceness parameters $\beta(\mathbf{x})$ [S1].

### Baking Implicit NeRF into Multi-resolution Voxel Mesh
A technique to replace the computational bottleneck of MLP inference in implicit NeRF by pre-calculating voxel properties (color and density) into a multi-resolution voxel grid structure [S2].
1.  **Spatial Division:** Divide scene space into a three-level voxel grid based on adaptive resolution. The voxel side length is defined as $s_k = \frac{S}{2^k}$, where $S$ is the maximum side length of the scene and $k=0, 1, 2$ correspond to LOD0 (512³), LOD1 (256³), and LOD2 (128³) [S2].
2.  **Radiation Field Sampling:** For each voxel $V_{i,j,k}$, $N_s = 8$ sampling points $x_p$ ($p = 1, \dots, 8$) are uniformly collected within it. The voxel properties are calculated through the pre-trained implicit NeRF model $F_\theta$ with frequency encoding $\gamma(\cdot)$:
    $$ c_{i,j,k} = \frac{1}{N_s} \sum_{p=1}^{N_s} F_\theta(\gamma(x_p)) $$
    $$ \sigma_{i,j,k} = \frac{1}{N_s} \sum_{p=1}^{N_s} F_\theta(\gamma(x_p)) $$
    [S2].

### Hybrid Dynamic NeRF
A data representation technique that integrates explicit geometric structures with implicit neural representations, performing efficient trilinear interpolation equipped with lightweight neural networks to accelerate inference and improve interpretability [S3, unofficial]. It maintains a grid of coordinate feature volumes for rapid rendering, often achieved through spatial decomposition techniques that compress geometric data, addressing the significant storage overhead of such representations [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Feature retrieval uses cheap operations, making rendering significantly faster than pure implicit NeRFs which suffer from slow training and rendering speed due to repeated MLP evaluation [S1].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Efficient reconstruction and rendering of radiance fields [S1].
*   **Limitations:** Not given in the sources [G].
*   **When to use:** When efficient reconstruction and rendering of radiance fields is required [S1].
*   **When not to use:** Not given in the sources [G].

## Background
The concept of hybrid representations emerged to address the limitations of pure implicit Neural Radiance Fields (NeRF), which are computationally expensive due to the repeated evaluation of deep MLPs for every ray sample [S1]. Early work established the framework of storing explicit features and decoding them with neural networks [S1]. This approach has become a standard direction for improving dynamic NeRFs and enabling real-time rendering [S1][S3, unofficial].

## Sources
[S1] NeRFPlayer: A Streamable Dynamic Scene Representation with Decomposed Neural Radiance Fields, https://doi.org/10.1109/tvcg.2023.3247082, fetched 2026-10-26
[S2] Efficient Sparse Input Scene Reconstruction and Real-Time Rendering for VR Advertising Using Optimized NeRF Framework, https://www.informatica.si/index.php/informatica/article/download/12804/6562, fetched 2026-10-29
[S3] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
