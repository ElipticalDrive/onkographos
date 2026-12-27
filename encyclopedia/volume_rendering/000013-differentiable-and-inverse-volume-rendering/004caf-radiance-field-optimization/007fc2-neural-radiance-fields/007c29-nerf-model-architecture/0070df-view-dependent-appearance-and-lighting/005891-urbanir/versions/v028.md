# UrbanIR

Also called: Urban Scene Inverse Rendering

## Overview
UrbanIR is a method for the inverse rendering of large-scale urban scenes from a single monocular video under single illumination [S1]. It jointly infers shape, albedo, visibility, and sun/sky illumination to enable novel-view synthesis, relighting, and night simulation [S1]. Unlike standard NeRFs that bake shading, shadows, and specularity into observed color, UrbanIR learns intrinsic attributes independent of lighting, solving the non-relightability of neural fields [S1]. It is distinguished from siblings like [See-NeRF](18115-see-nerf.md), [REF2-NeRF](18124-ref2-nerf.md), [Unsupervised Decomposition and Enhancement in NeRF](18127-unsupervised-decomposition-and-enhancement-in-nerf.md), and [SAMURAI](18647-samurai.md) by its spatial hash-based representation for unbounded outdoor environments and a model-based visibility estimation that avoids impractical per-scene optimized MLP heads for shadows [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A multi-frame video of a scene under single illumination with known camera motion, defined as $\{I_i, E_i, K_i\}$, where $I_i \in \mathbb{R}^{H \times W \times 3}$ is the RGB image, $E_i \in SE(3)$ is the camera pose, and $K_i$ is the camera intrinsic matrix [S1].
*   **Output:** A relightable neural scene model encoding albedo, normal, semantics, density, and a parametric lighting model [S1].

**Data Structures:**
The scene representation is built on Instant-NGP [S1].
*   **Feature Hash Table:** A dense feature hash table representing the scene geometry and appearance [S1].
*   **MLP Headers:** Individual MLP headers decode each attribute given a queried feature at point $\mathbf{x}$ [S1].
*   **Scene Field:** The model learns $F_\theta(\mathbf{x}) = (\mathbf{a}, \mathbf{n}, \mathbf{s}, \sigma)$, where $\mathbf{a}$ is diffuse albedo, $\mathbf{n}$ is surface normal, $\mathbf{s}$ is semantic vector, and $\sigma$ is density [S1].
*   **Lighting Model:** $\mathbf{L} = \{(\mathbf{L}_{\text{sun}}, \psi_{\text{sun}}, \phi_{\text{sun}}), \mathbf{L}_{\text{amb}}, \mathbf{L}_{\text{sky}}\}$ [S1]. The sun is a 5-DoF representation (color $\mathbf{L}_{\text{sun}}$ and azimuth/zenith $\psi_{\text{sun}}, \phi_{\text{sun}}$), the ambient light is 3-DoF, and the sky dome infers texture from viewing direction [S1].

**Numbered Steps:**
1.  **Query Features:** For a query point $\mathbf{x}$, retrieve features from the dense feature hash table [S1].
2.  **Decode Intrinsics:** Pass the features through individual MLP headers to predict per-point albedo $\mathbf{a}$, normal $\mathbf{n}$, semantics $\mathbf{s}$, and density $\sigma$ [S1].
3.  **Sample Ray:** For each camera ray $\mathbf{r}$, sample $N$ points along the ray segment $[t_{\text{near}}, t_{\text{far}}]$ [S1].
4.  **Volume Render Intrinsics:** Accumulate intrinsic attributes along the ray using alpha-composition weights $w_i$ [S1].
5.  **Estimate Depth:** Compute the expected depth $\hat{t}$ for the ray to determine the 3D point $\mathbf{x}(\mathbf{r})$ being shaded [S1].
6.  **Estimate Visibility:** Trace a ray from $\mathbf{x}(\mathbf{r})$ toward the sun and compute the volume-rendered transmittance to estimate visibility $V(\mathbf{x}, \text{sun})$ [S1].
7.  **Render Color:** Combine intrinsic attributes, shadow visibility, and lighting model $\mathbf{L}$ to produce final RGB color $\mathbf{C}$ [S1].
8.  **Optimize:** Jointly optimize scene parameters $\theta$ and lighting parameters $\mathbf{L}$ using a composite loss function [S1].

**Formulas:**
*   Alpha-composition weight: $w_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j) (1 - \exp(-\sigma_i \delta_i))$, where $\delta_i = t_i - t_{i-1}$ is the distance between consecutive samples [S1].
*   Rendered intrinsics: $\mathbf{A}(\mathbf{r}) = \sum_{i=1}^{N} w_i \mathbf{a}_i$, $\mathbf{N}(\mathbf{r}) = \sum_{i=1}^{N} w_i \mathbf{n}_i$, $\mathbf{S}(\mathbf{r}) = \sum_{i=1}^{N} w_i \mathbf{s}_i$, where $\mathbf{A}, \mathbf{N}, \mathbf{S}$ are the rendered albedo, normal, and semantic maps [S1].
*   Expected depth: $\hat{t} = \sum_{i=1}^{N} w_i t_i$ [S1].
*   Final color: $\mathbf{C} = \texttt{Shade}(\texttt{Intrinsic}(F_\theta, \mathbf{r}), \texttt{Shadow}(F_\theta, \mathbf{r}, \mathbf{L}), \mathbf{L})$, where $\texttt{Intrinsic}$ returns $(\mathbf{A}, \mathbf{N}, \mathbf{S})$ and $\texttt{Shadow}$ returns $V(\mathbf{x}(\mathbf{r}), \text{sun})$ [S1].

**Parameters:**
*   **Lighting:** Sun azimuth $\psi_{\text{sun}}$, zenith $\phi_{\text{sun}}$, color $\mathbf{L}_{\text{sun}}$; Ambient color $\mathbf{L}_{\text{amb}}$; Sky texture parameters [S1].
*   **Training:** Learning rate and loss weights $\lambda_1$ are used but specific values are not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Shadow Modeling:** Using a per-scene optimized MLP head for visibility is impractical because the sun position changes during relighting, but training data only contains one sun position [S1].
*   **Geometry Consistency:** Explicit geometry models for shadows may not be consistent with the neural fields, making implicit transmittance estimation preferable [S1].
*   **Single Illumination:** The method assumes single illumination during training, which limits direct generalization to multi-light scenarios without adaptation [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Uses Instant-NGP's spatial hash-based voxel representation, offering low memory consumption and high efficiency in training and rendering compared to dense voxel grids [S1].
*   **Measured Performance:** Capable of handling large-scale, unbounded outdoor scenes with real-time rendering capabilities [S1].
*   **Scaling:** Scales to expansive urban environments due to the compact hash representation and efficient ray sampling [S1].
*   **Strengths:** Does not require LiDAR or multiple cameras; works with single monocular video; enables realistic relighting and night simulation [S1].
*   **Limitations:** Relies on monocular cues for geometry; assumes single illumination source in training data; sky dome modeling is view-dependent [S1].
*   **When to Use:** Large-scale urban scene reconstruction from video where relighting is required and LiDAR/multi-camera setups are unavailable [S1].
*   **When Not to Use:** Scenes with complex, dynamic multi-lighting conditions or when high-precision explicit geometry is required without neural approximations [S1].

## Background
UrbanIR was introduced by Chih-Hao Lin, Bohan Liu, Yi-Ting Chen, et al. from the University of Illinois Urbana-Champaign and University of Maryland, College Park [S1]. It addresses the limitations of object-centric NeRF methods and indoor-focused relightable NeRFs by targeting large-scale urban environments [S1]. It builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) via the Instant-NGP representation and [View-Dependent Appearance and Lighting](18221-view-dependent-appearance-and-lighting.md) principles by removing view direction from the prediction of intrinsic attributes (albedo, normal, semantics, density) via a position-only field $F_\theta(\mathbf{x})$, while retaining view-dependent sky modeling and lighting in the final color computation [S1].

## Sources
[S1] UrbanIR: Large-Scale Urban Scene Inverse Rendering from a Single Video, https://doi.org/10.1109/3dv66043.2025.00052, fetched 2026-10-30
