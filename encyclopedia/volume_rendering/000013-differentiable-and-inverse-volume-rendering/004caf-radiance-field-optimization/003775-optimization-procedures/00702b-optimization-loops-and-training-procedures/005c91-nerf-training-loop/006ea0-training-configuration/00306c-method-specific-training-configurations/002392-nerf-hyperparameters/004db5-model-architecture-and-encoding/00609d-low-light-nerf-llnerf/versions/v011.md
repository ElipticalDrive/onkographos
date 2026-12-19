# Low-Light NeRF (LLNeRF)
## Overview
Low-Light NeRF (LLNeRF) is an unsupervised method that synthesizes normal-light novel views directly from low-light sRGB images by decomposing radiance field learning into view-dependent and view-independent components [S1]. Unlike HDR-NeRF which requires RAW data with exposure metadata, LLNeRF operates on camera-finished sRGB images without ground truth supervision [S1]. It addresses the failure of standard NeRF on low-light sRGB data, where the camera ISP process changes linearity and blends scene radiance with noise, resulting in low signal-to-noise ratio and color distortion [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A collection of low-light, low dynamic range (8-bit/channel) sRGB images [S1].
*   **Output:** Novel view images with enhanced lighting, reduced noise, and corrected colors [S1].

**Data Structures and Model Layout:**
The method adapts the standard NeRF architecture to jointly learn scene representation and illumination enhancement [S1]. Positional encoding follows the Mip-NeRF implementation [S1]. The MLP is split into three branches [S1]:
1.  **Density MLP:** Predicts volume density $\sigma$ from the positional encoding $\tau$ of sample points [S1].
2.  **Feature MLP 1 (View-Dependent Component):** Takes $\tau$ and view direction $\mathbf{d}$ as input to predict $v = F_1(\tau, \mathbf{d}; \Theta_{F1})$ [S1]. $v$ is a single-channel representation focused on lighting intensity [S1].
3.  **Feature MLP 2 (View-Independent Component):** Takes $\tau$ as input to predict $r = F_2(\tau; \Theta_{F2})$ [S1]. $r$ represents the intrinsic color basis [S1].

**Numbered Steps:**
1.  **Ray Sampling:** Sample $N$ points along each ray within the near/far planes and compute positional encoding $\tau$ for each point [S1].
2.  **Decomposition:** Pass $\tau$ and $\mathbf{d}$ through $F_1$ to obtain $v$, and pass $\tau$ through $F_2$ to obtain $r$ [S1].
3.  **Enhancement:** Apply the enhancement function $\phi$ to $v$ to yield $\hat{v} = \phi(v)$ [S1].
4.  **Recombination:** Compute the enhanced color $\hat{c} = \hat{v} \bullet r$ [S1].
5.  **Rendering:** Accumulate weighted enhanced colors along the ray using the standard volume rendering integral [S1].
6.  **Optimization:** Optimize network parameters $\Theta_{F1}, \Theta_{F2}$ and the enhancement function $\phi$ in an unsupervised manner [S1]. The exact loss function formulation is not given in the sources.

**Formulas:**
The original color $c$ is decomposed as $c = v \bullet r$ [S1]. The enhanced color $\hat{c}$ is computed by applying an enhancement function $\phi$ to $v$ while keeping $r$ unchanged: $\hat{c} = \phi(v) \bullet r$ [S1]. The rendered pixel color is calculated as:
$$ c_r = \sum_{i=1}^{N} T_i (1 - e^{-\sigma_i \delta_i}) \hat{c}_i $$
where $T_i = e^{-\sum_{j=1}^{i-1} \sigma_j \delta_j}$ is the accumulated transmittance, $\delta_i$ is the distance between adjacent samples, and $\hat{c}_i$ is the enhanced color at sample $i$ [S1].

**Parameters:**
*   Input images: 8-bit/channel sRGB [S1].
*   Positional Encoding: Mip-NeRF implementation [S1].
*   MLP Hidden Units: 256 for Feature MLPs (based on architectural diagram labels) [S1].

**Pitfalls:**
*   Standard NeRF fails on low-light sRGB images because the ISP process changes linearity and blends radiance with noise [S1].
*   Combining existing 2D low-light enhancement methods with NeRF causes view inconsistency [S1].
*   Existing learning-based enhancement methods may not generalize to in-the-wild scenes [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Works on camera-finished sRGB images without RAW data or exposure metadata [S1]. Produces novel views with proper lighting, vivid colors, and details [S1].
*   **Limitations:** Relies on the decomposition assumption that lighting is view-dependent and color is view-independent, which may not hold for all materials (e.g., iridescent or specular surfaces where color changes with view) [S1].
*   **When to use:** When only low-light sRGB images are available and RAW data is not accessible [S1].
*   **When not to use:** When RAW data with exposure metadata is available (HDR-NeRF may be more appropriate) [S1].

## Background
LLNeRF was proposed in the paper "Lighting up NeRF via Unsupervised Decomposition and Enhancement" [S1]. It addresses the limitations of NeRF when trained on low-light sRGB images, which suffer from low dynamic range and low signal-to-noise ratio due to the camera ISP process [S1]. Previous methods like HDR-NeRF required RAW data [S1]. LLNeRF introduces an unsupervised decomposition of the radiance field into view-dependent (lighting) and view-independent (color) components to jointly enhance illumination and reduce noise during optimization [S1].

## Sources
[S1] Lighting up NeRF via Unsupervised Decomposition and Enhancement, https://doi.org/10.1109/iccv51070.2023.01161, fetched 2026-10-29
