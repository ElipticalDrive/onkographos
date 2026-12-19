# Low-Light NeRF (LLNeRF)


## Overview
Low-Light NeRF (LLNeRF) is an unsupervised method that synthesizes normal-light novel views directly from low-dynamic-range (LDR) sRGB images captured in low-light conditions [S1]. It solves the problem of standard NeRF's inability to handle the non-linearity, low signal-to-noise ratio, and color distortion introduced by camera ISP processing on sRGB data [S1]. Unlike HDR-NeRF, which requires RAW data with exposure metadata, LLNeRF decomposes the radiance field into view-dependent and view-independent components to jointly enhance illumination and correct colors without ground-truth supervision [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of low-light sRGB images (8-bit/channel, LDR) with known camera intrinsics and extrinsics [S1].
*   **Output:** A radiance field model capable of rendering enhanced, normal-light novel views [S1].

**Data Structures and Network Layout:**
The model decomposes radiance field learning into view-dependent and view-independent components using a multi-branch MLP architecture [S1].
1.  **Density Branch:** A Density MLP takes the hierarchical positional encoding of the sampled point coordinate $\tau$ and outputs volume density $\sigma$ [S1].
2.  **View-Dependent Component Branch ($F_1$):** Takes the positional encoding $\gamma(\tau)$ and viewing direction $\mathbf{d}$ as input, processes them through Feature MLP 1 (8x256) and Feature MLP 2 (1x256), and outputs a single-channel scalar $v$ focused on lighting intensity [S1].
3.  **View-Independent Component Branch ($F_2$):** Takes $\gamma(\tau)$ as input, processes it through a Feature MLP (1x128), and outputs a 3-channel vector $r$ representing the intrinsic color basis [S1].
4.  **Enhancement & Color Branch:** An enhancement function $\phi$ processes $v$, which is then combined with $r$ through a Coeff MLP and Color MLP to produce the final enhanced RGB color $\hat{c}$ [S1].

**Numbered Steps:**
1.  **Ray Sampling:** For each training pixel, generate a ray $r$ with origin $o$ and direction $d$. Sample $N$ points $\tau_i$ along the ray within the near/far planes using stratified sampling [S1].
2.  **Network Forward Pass:**
    *   Compute density $\sigma_i = F_{density}(\tau_i)$ for each sample [S1].
    *   Compute view-dependent component $v_i = F_1(\tau_i, d; \Theta_{F1})$ [S1].
    *   Compute view-independent component $r_i = F_2(\tau_i; \Theta_{F2})$ [S1].
3.  **Color Decomposition:** The raw predicted color $c_i$ is the element-wise product of the components:
    $$ c_i = v_i \bullet r_i $$
    where $v_i$ is a scalar and $r_i$ is a 3-channel vector [S1].
4.  **Enhancement:** Apply an enhancement function $\phi$ to the view-dependent component $v_i$ to produce $\phi(v_i)$, while keeping $r_i$ unchanged [S1].
5.  **Enhanced Color Computation:** Compute the enhanced color $\hat{c}_i$ as:
    $$ \hat{c}_i = \phi(v_i) \bullet r_i $$
    [S1].
6.  **Volume Rendering:** Render the enhanced pixel color $\hat{c}_r$ using the standard alpha-compositing formula with the enhanced colors $\hat{c}_i$ and densities $\sigma_i$:
    $$ \hat{c}_r = \sum_{i=1}^{N} \left(1 - e^{-\sigma_i \delta_i}\right) e^{-\sum_{j<i} \sigma_j \delta_j} \hat{c}_i $$
    where $\delta_i$ is the distance between adjacent samples [S1].
7.  **Optimization:** Optimize the network parameters by minimizing the reconstruction loss between the rendered enhanced color $\hat{c}_r$ and the input low-light image pixel color [S1]. The method operates in an unsupervised manner, learning the enhancement implicitly through the NeRF optimization constraints without ground-truth normal-light supervision [S1].

**Parameters:**
*   Input images: 8-bit/channel sRGB [S1].
*   Positional Encoding: Mip-NeRF implementation using interval splitting and integrated positional encoding [S1].
*   Sampling: Stratified sampling along rays [S1].

**Edge Cases and Pitfalls:**
*   **ISP Non-Linearity:** Standard NeRF assumes linear radiance, but sRGB images undergo gamma correction and tone mapping by the camera ISP, breaking linearity [S1]. LLNeRF addresses this by decomposing the color space [S1].
*   **Noise:** Low-light sRGB images have a low signal-to-noise ratio, and the ISP process blends scene radiance with noise [S1]. The decomposition isolates noise in the view-dependent component, which NeRF can handle better than in raw sRGB space [S1].
*   **View Inconsistency:** Applying 2D low-light enhancement before NeRF training causes view inconsistency across multi-view images [S1]. LLNeRF learns enhancement jointly with the 3D structure, ensuring consistency [S1].

## Operating characteristics
*   **Time Complexity:** Training time is comparable to standard NeRF, involving forward passes through multiple MLPs per sample [S1].
*   **Memory Complexity:** Memory usage is slightly higher than standard NeRF due to the additional MLPs for the decomposed branches [S1].
*   **Strengths:** Works directly on camera-finished sRGB images without requiring RAW data or exposure metadata [S1]. Produces novel views with proper lighting and vivid colors [S1]. Operates in an unsupervised manner, requiring no ground-truth normal-light images [S1].
*   **Limitations:** Performance depends on the quality of the decomposition and the enhancement function $\phi$ [S1].
*   **When to use:** When only low-light sRGB images are available and RAW data is not accessible [S1].
*   **When not to use:** When RAW data with exposure metadata is available, as HDR-NeRF may be more appropriate [S1].

## Background
LLNeRF was proposed in "Lighting up NeRF via Unsupervised Decomposition and Enhancement" (ICCV 2023) [S1]. It addresses the limitations of previous NeRF variants that required RAW data (e.g., RawNeRF, HDR-NeRF) or suffered from view inconsistency when pre-processing low-light images with 2D enhancement methods [S1]. The method builds on the standard NeRF architecture for scene representation and uses the Mip-NeRF implementation for positional encoding [S1].

## Sources
[S1] Lighting up NeRF via Unsupervised Decomposition and Enhancement, https://doi.org/10.1109/iccv51070.2023.01161, fetched 2026-10-29
