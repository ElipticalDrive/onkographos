# Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems

Also called: M2Mapping

## Overview
M2Mapping combines LiDAR-derived occupancy maps with neural radiance fields (NeRF) and signed distance fields (SDF) to reconstruct geometry and render appearance [S1]. It distinguishes itself by using visible-aware occupancy to classify unknown spaces and spatial-varying scale for adaptive sharpness [S1]. This enables precise geometric detail capture in slim objects while retaining both structure and texture in extrapolation rendering [S1].

## How it works
**Inputs:**
*   LiDAR point cloud data [S1].
*   Synchronized RGB images from a visual camera [S1].
*   Camera intrinsics and extrinsics [S1].

**Outputs:**
*   A neural radiance field model predicting view-dependent color $\hat{\mathbf{c}}$ and density $\hat{\sigma}$ [S1].
*   Rendered pixel colors $\hat{\mathbf{C}}$ [S1].
*   Reconstructed mesh geometry [S1].

**Data Structures:**
1.  **Occupancy Grid Map (OGM):** A 3D grid representing the environment with states: `free`, `occupied`, and `unknown` [S1].
2.  **Visible-Aware Occupancy Map:** An extension of the OGM where `unknown` states are further classified into `visible unknown` and `invisible unknown` based on pixel ray casting from images [S1].
3.  **Hash Encoding Table:** A multi-resolution feature encoding structure [S1].
4.  **Radiance MLP ($f_C$):** A neural network taking concatenated hash and spherical harmonics encodings as input [S1].
5.  **SDF MLP ($f_S$):** A neural network taking 3D points $\mathbf{x}$ as input, outputting signed distance value $\hat{s}$ and spatial-varying scale $\hat{\beta}$ [S1].

**Steps:**
1.  **Construct Visible-Aware Occupancy Map:** Generate a standard OGM from LiDAR observations [S1]. For each `unknown` grid cell, perform ray casting from camera pixels [S1]. Classify an `unknown` grid as `visible unknown` if it is visible from the camera without any `occupied` grid in between; otherwise, classify it as `invisible unknown` [S1].
2.  **Structure-Aware Sampling:** Sample points $\{\mathbf{x}_k = \mathbf{o} + t_k \mathbf{d}\}$ along a pixel ray from camera origin $\mathbf{o}$ using structure-aware sampling [S1]. The sampling strategy leverages the occupancy map to prioritize regions with geometric structure [S1].
3.  **Encode Input Coordinates:** For a 3D point $\mathbf{x} \in \mathbb{R}^3$ and viewing direction $\mathbf{d} \in \mathbb{R}^3$, compute hash encoding for $\mathbf{x}$ using multi-resolution feature encoding [S1]. Compute spherical harmonics encoding for $\mathbf{d}$ [S1]. Concatenate these encodings to form the input vector for the radiance MLP [S1].
4.  **Predict Appearance and Geometry:** Feed the concatenated encoding into the radiance MLP $f_C$ to predict view-dependent color $\hat{\mathbf{c}}(\mathbf{x}, \mathbf{d})$ [S1]. Feed $\mathbf{x}$ into the SDF MLP $f_S$ to predict signed distance value $\hat{s}(\mathbf{x})$ and spatial-varying scale $\hat{\beta}(\mathbf{x})$ [S1].
5.  **Compute Density from SDF:** Calculate the slope $M_k$ along the ray direction $\mathbf{d}$ at sample point $\mathbf{x}_k$: $M_k = \nabla \hat{s}_k \cdot \mathbf{d}$, where $\nabla \hat{s}_k$ is the gradient of the signed distance value at $\mathbf{x}_k$ [S1]. Compute density $\hat{\sigma}_k$ using the formula: $\hat{\sigma}_k = \max \left( - \frac{\Phi^{-\hat{s}_k, \hat{\beta}_k} \cdot M_k}{\hat{\beta}_k}, 0 \right)$, where $\Phi^{-\hat{s}_k, \hat{\beta}_k}$ represents the cumulative distribution function or related transformation for the SDF-to-density conversion [S1].
6.  **Volume Rendering:** Compute the rendered pixel color $\hat{\mathbf{C}}$ by blending samples' colors and densities: $\hat{\mathbf{C}} = \sum_{k} \left( \prod_{j<k} \exp(-\hat{\sigma}_j \delta_j) \right) (1 - \exp(-\hat{\sigma}_k \delta_k)) \hat{\mathbf{c}}_k$, where $\delta_k = t_{k+1} - t_k$ is the distance between adjacent samples, and $\hat{\sigma}_k$ is the density at sample $k$ [S1]. This can be abbreviated as $\hat{\mathbf{C}} = \sum_k T_k \alpha_k \hat{\mathbf{c}}_k$, where $\alpha_k = 1 - \exp(-\hat{\sigma}_k \delta_k)$ is the opacity and $T_k = \prod_{j<k} \exp(-\hat{\sigma}_j \delta_j)$ is the transmittance [S1].

**Parameters:**
*   Spatial-varying scale $\hat{\beta}$: Predicted by the SDF MLP [S1].
*   Hash encoding resolution, spherical harmonics degree, and number of samples per ray: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Boundaries:** The visible-aware occupancy classification relies on accurate ray casting and occlusion detection [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The method captures more precise geometric details in slim objects and retains both structure and texture in extrapolation rendering [S1]. Quantitative results are provided in Table I of the source, but specific metrics are not detailed in the notes [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Combines LiDAR accuracy with NeRF appearance, handles unknown spaces via visible-aware occupancy, and captures fine geometric details [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** LiDAR-visual systems requiring high-fidelity geometry and appearance reconstruction [S1].
*   **When not to use:** Not given in the sources.

## Background
M2Mapping was introduced in the paper "Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems" [S1]. The method addresses the challenge of generalized LiDAR-visual system training by leveraging LiDAR point clouds for strong geometric priors and images for appearance [S1]. It builds on the principles of neural radiance fields and signed distance fields [S1].

## Sources
[S1] Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems, https://arxiv.org/abs/2409.05310v1, fetched 2026-10-26
