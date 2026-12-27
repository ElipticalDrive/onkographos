# Adaptive Sampling Rate Control

Also called: Sampling Rate Control, Viewport Adaptive Resolution, dt_scale control

## Overview
Adaptive Sampling Rate Control manages the density of samples along a ray to balance rendering performance and image quality, primarily by adjusting the step size $\Delta t$ or the number of slices used for polygonization-based rendering [S2]. It solves the problem of undersampling artifacts when zooming into volume data or rendering anisotropic datasets [S2]. The approach applies a global or viewport-based sampling multiplier to control the resolution of the sampling grid relative to the voxel dimensions [S1, unofficial][S2].

## How it works
**Inputs:**
*   Volume data [S2].
*   Sampling rate vector $\mathbf{r} = (r_x, r_y, r_z)$ [S2].
*   Optional slider index for discrete rates [S1, unofficial].

**Outputs:**
*   Rendered image with reduced undersampling artifacts [S2].
*   Effective step size $\Delta t$ or slice count for the rendering pass [S1, unofficial][S2].

**Data Structures:**
*   **Sampling Rate Vector:** A 3-tuple $(r_x, r_y, r_z)$ where each component represents the number of samples per voxel along that axis [S2]. Default is $(1, 1, 1)$ [S2].
*   **dt_scale:** A uniform float passed to the shader, defined as the inverse of the sampling rate [S1, unofficial].

**Steps:**
1.  **Determine Base Resolution:** Calculate the theoretical minimum data slice spacing [S2]. This involves finding the longest ray cast through the volume in the view direction and identifying the highest frequency component of the texel values [S2]. The minimum number of slices is double this frequency count [S2].
2.  **Apply Sampling Rate:**
    *   If using polygonization/slicing: Set the number of slices based on the sampling rate vector $\mathbf{r}$ [S2]. For anisotropic data, adjust $\mathbf{r}$ to compensate for dimension differences (e.g., $\mathbf{r} = (1, 1, 3.32)$ for the `Phantom/CT.Head.char.tif` dataset) [S2].
    *   If using ray marching: Compute `dt_scale` from the desired sampling rate [S1, unofficial]. Map a slider index $i \in [0, 5]$ to rates $\{0.25, 0.5, 1.0, 2.0, 4.0, 8.0\}$ and pass $1.0/\text{rate}$ as `dt_scale` to the shader [S1, unofficial].
3.  **Render:** Execute the volume rendering loop using the adjusted step size or slice count [S1, unofficial][S2].
4.  **Viewport Adaptation (Optional):** Toggle viewport adaptive resolution via `viewport.setAdaptiveResolution(isChecked)` and set maximum resolution limits to manage performance during interaction [S1, unofficial].

**Formulas:**
*   **Minimum Slices:** $N_{min} = 2 \times f_{max}$, where $f_{max}$ is the highest frequency component of texel values along the longest view ray [S2].
*   **dt_scale:** $dt\_scale = 1 / \text{sampling\_rate}$ [S1, unofficial].

**Parameters:**
*   **Sampling Rate ($\mathbf{r}$):** Default $(1, 1, 1)$ [S2].
*   **dt_scale:** Uniform float controlling ray step size [S1, unofficial].
*   **Slider Mapping:** Indices 0-5 map to rates 0.25-8.0 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Undersampling Artifacts:** Occur when zooming in if the sampling rate is not increased [S2].
*   **Anisotropic Data:** Requires varying sampling rates per dimension to prevent distortion or artifacts [S2].
*   **Performance:** High sampling rates significantly increase frame time. For example, 3-6 samples per voxel can take nearly a second for a $256 \times 256 \times 128$ volume [S3].

## Subtopics

### Dense Sampling for Multidimensional Transfer Functions
A strategy requiring dense sampling (3–6 samples per voxel) to ensure smooth boundaries when using multidimensional transfer functions, as neighboring voxels may differ in additional dimensions [S3]. It is chosen when high-quality frozen renderings are needed with complex transfer functions [S3]. During interaction, the rate is lowered for performance and rerendered at high rates after actions [S3].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples [S3].
*   **Memory Complexity:** Not given in the sources. [S2, S3]
*   **Performance:** High sampling rates (e.g., 3-6 samples/voxel) can result in frame times of nearly 1 second for moderate volumes ($256^2 \times 128$) [S3].
*   **Strengths:** Simple to implement via global multipliers; effective for anisotropic data and multidimensional transfer functions [S2, S3].
*   **Limitations:** Global adjustment requires manual tuning for anisotropic data [S2].
*   **When to Use:** When rendering anisotropic data, using multidimensional transfer functions, or when a simple global quality/performance trade-off is sufficient [S2, S3].
*   **When Not to Use:** Not given in the sources. [S2, S3]

## Background
The concept of controlling sampling rate for volume polygonization and ray marching has been part of volume rendering toolkits since at least the early 2000s, with specific implementations in SGI's OpenGL Volume Rendering toolkit (TMRenderAction) [S2]. The need for dense sampling in the context of multidimensional transfer functions was highlighted in research by Kindlmann et al., emphasizing that higher-dimensional transfer functions require finer sampling to avoid boundary artifacts [S3].

## Sources
[S1] termijn/webgl-volumerendering, https://github.com/termijn/webgl-volumerendering, fetched 2026-10-27 (unofficial)
[S2] Chapter 4. Texture Mapping Render Action, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch04.html, fetched 2026-10-27
[S3] Multidimensional Transfer Functions for Interactive Volume ..., https://www.academia.edu/5403340/Multidimensional_Transfer_Functions_for_Interactive_Volume_Rendering, fetched 2026-11-01
