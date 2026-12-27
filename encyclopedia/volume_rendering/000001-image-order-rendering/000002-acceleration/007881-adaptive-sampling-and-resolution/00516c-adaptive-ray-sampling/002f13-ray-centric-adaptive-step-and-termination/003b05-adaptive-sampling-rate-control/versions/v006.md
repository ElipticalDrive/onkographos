# Adaptive Sampling Rate Control

Also called: Sampling Rate Control, Viewport Adaptive Resolution, dt_scale control

## Overview
Adaptive Sampling Rate Control modulates the density of volume queries (slices or samples) along rays to balance rendering performance and image fidelity [S1, unofficial][S2]. It solves the problem of undersampling artifacts during zoom or anisotropic data distortion by dynamically adjusting the step size or slice count based on view geometry and data properties [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume texture data, view and projection matrices, user-defined sampling rate parameters (scalar or vector), and optionally a slider index or checkbox state for viewport resolution [S1, unofficial][S2].
*   **Output:** Rendered image with adjusted sampling density [S1, unofficial][S2].

**Data Structures:**
*   **Sampling Rate Vector:** A 3-component vector $(r_x, r_y, r_z)$ representing the sampling density along each data dimension [S2]. The default is $(1, 1, 1)$, implying one slice per voxel [S2].
*   **dt_scale:** A uniform float representing the inverse of the sampling rate [S1, unofficial].
*   **Slider State:** An integer index $0$–$5$ mapping to discrete rates [S1, unofficial].

**Steps:**
1.  **Determine Base Sampling Rate:** Map slider index 0–5 to sampling rates: 0.25, 0.5, 1.0, 2.0, 4.0, 8.0 [S1, unofficial]. Alternatively, set the rate vector $\mathbf{r}$ via `setSamplingRate(r)` [S2]. Alternatively, toggle viewport adaptive resolution via `viewport.setAdaptiveResolution(isChecked)` and call `viewport.setMaxResolution()` [S1, unofficial].
2.  **Calculate Minimum Slices:** Find the longest ray length $L_{max}$ through the volume in the view direction [S2]. Determine the highest frequency component $f_{max}$ of the texel values along that ray [S2]. Compute the minimum number of data slices as twice the highest frequency component count [S2]. Practically, setting the number of slices equal to the volume's dimensions in texels works well due to pixel-fill limitations [S2].
3.  **Compute Shader Parameter:** Calculate `dt_scale` as the inverse of the selected sampling rate $R$ [S1, unofficial]. Pass `dt_scale` as a uniform float to the rendering shader [S1, unofficial].
4.  **Render:** The shader uses `dt_scale` to modulate the ray step size $\Delta t$ [S1, unofficial].

**Formulas:**
*   $\text{dt\_scale} = \frac{1.0}{R}$ where $R$ is the selected sampling rate [S1, unofficial].
*   $N_{min} = 2 \cdot f_{max}$ where $f_{max}$ is the highest frequency component of texel values along the longest ray [S2].

**Parameters:**
*   **Sampling Rate ($R$):** Scalar or vector. Typical values are $1.0$ (default) and $3.32$ for anisotropic medical data like `CT.Head.char.tif` [S2].
*   **dt_scale:** Inverse of $R$. Passed to the shader [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Undersampling Artifacts:** Appear when zooming into volume data if the sampling rate is not increased [S2].
*   **Anisotropic Data:** Requires varying sampling rates along different dimensions (e.g., $(1, 1, 3.32)$) to compensate for non-uniform voxel spacing [S2].
*   **Performance:** High sampling rates significantly increase frame time; for a $256 \times 256 \times 128$ volume, 3–6 samples per voxel can take nearly a second per frame [S3].

## Subtopics

### Dense Sampling for Multidimensional Transfer Functions
A strategy requiring dense sampling (3–6 samples per voxel) to ensure smooth boundaries when using multidimensional transfer functions, as neighboring voxels may differ in additional dimensions [S3]. It lowers the sample rate during interaction for performance and rerenders at higher rates after actions are completed [S3]. Chosen when smooth transfer function boundaries are critical despite high computational cost [S3].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples per ray [S3]. High sampling rates (e.g., 3–6 samples/voxel) can lead to frame times of nearly one second for moderately sized volumes ($256 \times 256 \times 128$) [S3].
*   **Memory Complexity:** Low; primarily depends on the volume texture storage and frame buffer [S2].
*   **Strengths:** Simple to implement via slider or uniform parameters; effective for anisotropic data and zoom scenarios [S1, unofficial][S2].
*   **Limitations:** Does not adapt to local scene complexity automatically; requires manual tuning or global heuristics; high rates are computationally expensive [S2, S3].
*   **When to Use:** Interactive volume roaming, time-varying volumes, or anisotropic datasets where global density adjustment is sufficient [S1, unofficial][S2].
*   **When Not to Use:** Scenes requiring high-fidelity edge rendering without manual intervention, or real-time applications with strict frame budgets where high sampling rates are prohibitive [S2, S3].

## Background
Originating from texture mapping render actions in SGI OpenGL environments, this method was designed to split the cost of downloading textures over multiple frames for applications like volume roaming and time-varying volumes [S2]. It is commonly used in medical imaging visualization tools where anisotropic data (e.g., CT scans) requires specific sampling rates along different axes to maintain image quality [S2]. The concept of dense sampling for multidimensional transfer functions was further developed to handle the increased sensitivity of boundary rendering in higher-dimensional transfer function spaces [S3].

## Sources
[S1] termijn/webgl-volumerendering, https://github.com/termijn/webgl-volumerendering, fetched 2026-10-27 (unofficial)
[S2] Chapter 4. Texture Mapping Render Action, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch04.html, fetched 2026-10-27
[S3] Multidimensional Transfer Functions for Interactive Volume ..., https://www.academia.edu/5403340/Multidimensional_Transfer_Functions_for_Interactive_Volume_Rendering, fetched 2026-11-01
