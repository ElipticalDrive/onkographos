# Low-Light NeRF (LLNeRF)
## Overview
Low-Light NeRF (LLNeRF) is an unsupervised method that synthesizes normal-light novel views directly from low-dynamic-range (LDR) sRGB images captured in low-light conditions [S1]. It solves the problem of training Neural Radiance Fields on camera-processed images where the Image Signal Processor (ISP) has introduced non-linearity, noise, and color distortion, which standard NeRF cannot handle [S1]. Unlike HDR-NeRF, which requires RAW data with exposure metadata, LLNeRF operates on standard sRGB inputs without ground-truth supervision [S1]. It sets itself apart by decomposing the radiance field into view-dependent lighting intensity and view-independent intrinsic color, allowing for joint enhancement and reconstruction [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ low-light sRGB images (8-bit/channel, LDR) of a static scene, along with their corresponding camera poses and intrinsic parameters [S1, G].
*   **Output:** A trained implicit radiance field model capable of rendering enhanced, normal-light novel views [S1].

**Data Structures:**
The model architecture modifies the standard NeRF MLP structure to support decomposition [S1].
1.  **Density MLP ($F_{density}$):** Takes hierarchical positional encoding of position $\tau$ and outputs density $\sigma$ (1 channel) [S1].
2.  **Feature MLP 1 ($F_1$):** Takes position $\tau$ and viewing direction $d$, and outputs a view-dependent lighting intensity $v$ (single-channel) [S1].
3.  **Feature MLP 2 ($F_2$):** Takes position $\tau$ and outputs a view-independent intrinsic color basis $r$ [S1].
4.  **Enhancement Model ($\phi$):** A function applied to $v$ to enhance lighting intensity [S1].

**Numbered Steps:**
1.  **Sampling:** For a given ray $r$, sample $K$ points $\tau_i$ along the ray segment [G].
2.  **Encoding:** Apply hierarchical positional encoding $\psi(\cdot)$ to each point $\tau_i$ and viewing direction $d$ [S1].
3.  **Decomposition:** Query the network to decompose the color at each point:
    *   Compute view-dependent component: $v_i = F_1(\tau_i, d; \Theta_{F1})$ [S1].
    *   Compute view-independent component: $r_i = F_2(\tau_i; \Theta_{F2})$ [S1].
4.  **Enhancement:** Apply the enhancement function $\phi$ to the view-dependent component: $\hat{v}_i = \phi(v_i)$ [S1].
5.  **Recombination:** Compute the enhanced color $\hat{c}_i$ by combining the enhanced view-dependent component and the view-independent component:
    $$ \hat{c}_i = \hat{v}_i \bullet r_i $$
    where $\bullet$ denotes element-wise multiplication [S1].
6.  **Rendering:** Render the pixel color $\hat{c}_r$ using the standard volume rendering integral with the enhanced colors $\hat{c}_i$ and the standard density $\sigma_i$:
    $$ \hat{c}_r = \sum_{i=1}^{K} w_i \hat{c}_i = \sum_{i=1}^{K} \left( T_i (1 - e^{-\sigma_i \delta_i}) \right) \hat{c}_i $$
    where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ is the accumulated transmittance, $\delta_i$ is the distance between samples, and $w_i$ is the weight [S1].
7.  **Optimization:** Minimize the reconstruction loss between the rendered enhanced image $\hat{c}_r$ and the input low-light image $c_r$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_ray(ray_origin, ray_direction, num_samples):
    # Sample points along ray [G]
    t = linspace(ray_origin.t_near, ray_origin.t_far, num_samples)
    points = ray_origin + ray_direction * t
    # Encode positions and directions [S1]
    pos_enc = positional_encoding(points)
    dir_enc = directional_encoding(ray_direction)
    # Decompose [S1]
    v = F1(pos_enc, dir_enc)  # Single-channel intensity
    r = F2(pos_enc)            # Intrinsic color basis
    # Enhance and recombine [S1]
    v_enhanced = enhancement_model(v)
    c_enhanced = v_enhanced * r
    # Render with density [S1]
    sigma = F_density(pos_enc)
    weights = compute_transmittance_weights(sigma, t)
    return sum(weights * c_enhanced)
```

**Formulas:**
*   Decomposition:
    $$ v = F_1(\tau, d; \Theta_{F1}) $$
    $$ r = F_2(\tau; \Theta_{F2}) $$
    $$ c = v \bullet r $$
    $$ \hat{c} = \phi(v) \bullet r $$
    where $v$ is a single-channel representation focused on lighting intensity, $r$ represents the intrinsic color basis, and $\phi$ is the enhancement function [S1].

**Parameters:**
*   Input images: 8-bit/channel sRGB [S1].
*   Positional Encoding: Mip-NeRF implementation [S1].

**Edge Cases and Pitfalls:**
*   **ISP Non-linearity:** Standard NeRF fails on low-light sRGB images because the camera ISP process changes linearity and blends scene radiance with noise, resulting in low signal-to-noise ratio and color distortion [S1].
*   **View Inconsistency:** Combining existing 2D low-light enhancement methods with NeRF causes view inconsistency because 2D methods do not maintain multi-view consistency [S1].
*   **Generalization:** Learning-based enhancement methods may not generalize well to in-the-wild scenes [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Works on camera-finished sRGB images without RAW data or exposure metadata; unsupervised; jointly enhances illumination, reduces noise, and corrects distorted colors [S1].
*   **Limitations:** Relies on the assumption that lighting is the dominant factor varying across views; specific architecture of the enhancement model $\phi$ is not detailed [S1].
*   **When to use:** When only low-light sRGB images are available and RAW data is not accessible [S1].
*   **When not to use:** When RAW data is available (HDR-NeRF may be more appropriate) or when ground-truth normal-light images are available for supervised training [S1].

## Background
LLNeRF was proposed to address the limitations of standard NeRF and RAW-NeRF when dealing with low-light sRGB images [S1]. Standard NeRF requires high-quality input images, while RAW-NeRF requires RAW data with exposure metadata [S1]. Existing low-light enhancement methods fail to maintain multi-view consistency when applied prior to NeRF training [S1]. LLNeRF was introduced in "Lighting up NeRF via Unsupervised Decomposition and Enhancement" [S1].

## Sources
[S1] Lighting up NeRF via Unsupervised Decomposition and Enhancement, https://doi.org/10.1109/iccv51070.2023.01161, fetched 2026-10-29
