# Radiometric Self-Calibration

Also called: Color Calibration, Color Calibration Network, Exposure and Sensor Bias Estimation, Gain and Bias Calibration, Response Curve Optimization, Sensor Bias Estimation

## Overview
Radiometric Self-Calibration compensates for sensory differences between cameras and photometric errors during radiance-field reconstruction by optimizing per-camera gain, bias, and background parameters [S1, S2, S3]. It ensures that identical radiance values are converted to consistent pixel values across different sensors, correcting for intensity mismatches and color channel discrepancies [S3]. The method optimizes exposure and sensor bias during reconstruction to correct photometric errors [S2].

## How it works
**Inputs:** A set of training images $\{I_{\text{rgb}}^{(k)}\}$ from cameras $k$, their corresponding poses, and a radiance field model that renders an image $\widehat{I}_{\text{rgb}}^{(k)}$ for a given view [S1, S3].
**Outputs:** Optimized per-camera gain $g_k$, bias $b_k$, and optionally a static background image $I_{\text{rgb}}^{(\text{bg})}$ for each camera [S3].

**Data Structures:**
*   **Gain/Bias Parameters:** For each camera $k$ and color channel, store a scalar gain $g_{k,c}$ and bias $b_{k,c}$ [S3].
*   **Background Image:** For each camera $k$, store a static RGB image $I_{\text{rgb}}^{(\text{bg})}$ of the same resolution as the training images [S3].
*   **Rendered Volume Color:** The output of the radiance field raymarching, denoted $I_{\text{rgb}}(\mathbf{p})$, and opacity $I_\alpha(\mathbf{p})$ for pixel $\mathbf{p}$ [S3].

**Steps:**
1.  **Initialization:** Initialize gains $g$ to 1.0 and biases $b$ to 0.0 [G]. Initialize background images $I_{\text{rgb}}^{(\text{bg})}$ to black or the mean color of the training images. Not given in the sources.
2.  **Pre-computation (Optional):** If using a color calibration network as described in [S1], fit the model on an additional sequence containing all camera views and fix these parameters for subsequent steps [S1].
3.  **Optimization Loop:** For each iteration:
    a. Sample a batch of pixels from the training images [S3].
    b. For each pixel $\mathbf{p}$ in camera $k$:
        i. Raymarch through the radiance field to obtain volume color $I_{\text{rgb}}(\mathbf{p})$ and opacity $I_\alpha(\mathbf{p})$ [S3].
        ii. Apply radiometric correction to the volume color: $C_{\text{corr}} = g_k I_{\text{rgb}}(\mathbf{p}) + b_k$ [S3].
        iii. Merge with the background image: $\widehat{I}_{\text{rgb}}(\mathbf{p}) = (1 - I_\alpha(\mathbf{p})) I_{\text{rgb}}^{(\text{bg})}(\mathbf{p}) + C_{\text{corr}}$ [S3].
    c. Compute the loss between $\widehat{I}_{\text{rgb}}(\mathbf{p})$ and the ground truth $I_{\text{rgb}}^{(k)}(\mathbf{p})$ (e.g., MSE) [S3].
    d. Backpropagate to update the radiance field weights, gains $g_k$, biases $b_k$, and background images $I_{\text{rgb}}^{(\text{bg})}$ [S3].
4.  **Response Curve Optimization (Optional):** Enable response curve optimization to further improve reconstruction quality by modeling non-linear sensor responses [S2].

**Formulas:**
The final rendered pixel value for camera $k$ at pixel $\mathbf{p}$ is:
$$ \widehat{I}_{\text{rgb}}(\mathbf{p}) = (1 - I_\alpha(\mathbf{p})) I_{\text{rgb}}^{(\text{bg})}(\mathbf{p}) + \left( g_k I_{\text{rgb}}(\mathbf{p}) + b_k \right) $$
where:
*   $\widehat{I}_{\text{rgb}}(\mathbf{p})$ is the final image pixel [S3].
*   $I_\alpha(\mathbf{p})$ is the opacity exiting the volume [S3].
*   $I_{\text{rgb}}^{(\text{bg})}(\mathbf{p})$ is the background pixel [S3].
*   $I_{\text{rgb}}(\mathbf{p})$ is the volume color [S3].
*   $g_k, b_k$ are per-camera gain and bias [S3].

**Parameters:**
*   **Learning Rate for Background Images:** $10^{-1}$ [S3].
*   **Learning Rate for Gain and Bias:** $10^{-3}$ [S3].
*   **Batch Size:** 16 pixels (randomly sampled) [S3].
*   **Iterations:** Approximately 500,000, depending on dataset size [S3].

**Edge Cases and Pitfalls:**
*   **Static Backgrounds:** If the background is not static, the assumption that $I_{\text{rgb}}^{(\text{bg})}$ is constant across views will fail, leading to artifacts [S3].
*   **Sensor Non-Linearities:** Simple gain and bias may not suffice for sensors with complex response curves; response curve optimization is needed in such cases [S2].
*   **Shutter Miscalibration:** Different color channels may decay at different rates with varying shutter speeds, requiring per-channel scaling factors [S1, S2].

## Subtopics

### [Exposure Correction Strategy](8760-exposure-correction-strategy.md)
This strategy corrects inconsistent exposure across training views caused by auto-exposure behavior in modern cameras. It generalizes to novel viewpoints by mimicking the exposure setting of the closest source view, assuming nearby locations share similar global lighting. Unlike affine transformation approaches, it uses a simpler mimicry strategy.

### [Shutter Miscalibration Correction](17231-shutter-miscalibration-correction.md)
This technique compensates for sensor-specific color channel mismatches when processing images with varying shutter speeds. It addresses non-linear sensor response artifacts distinct from simple black-level offsets by applying learned per-channel scaling factors.

### Geometric Self-Calibration
Optimization of geometric parameters, such as detector orientation and source position, during reconstruction to correct for calibration errors [S2]. It can recover from significant initial calibration errors, such as a 15 dB degradation caused by Gaussian noise in position and rotation [S2].

### Background Image Merging
Estimation of a static per-camera background image $I_{\text{rgb}}^{(\text{bg})}$ to capture stationary objects outside the reconstruction volume, reducing artifacts from calibration errors or view-dependent effects [S3]. The final image is computed as $\widehat{I}_{\text{rgb}}(\mathbf{p}) = (1 - I_\alpha(\mathbf{p})) I_{\text{rgb}}^{(\text{bg})}(\mathbf{p}) + (g I_{\text{rgb}}(\mathbf{p}) + b)$ [S3].

## Operating characteristics
*   **Time Complexity:** Adds minimal overhead per iteration as it involves only scalar multiplication and addition per pixel [S3]. The main cost is the additional backpropagation through the gain, bias, and background parameters [S3].
*   **Memory Complexity:** Requires storing one background image per camera and two scalars (gain, bias) per camera per channel [S3].
*   **Performance:** Enabling exposure and sensor bias estimation improves reconstruction by approximately 1 dB [S2]. Geometric self-calibration can recover from 15 dB degradation [S2].
*   **Strengths:** Corrects for hardware-specific photometric inconsistencies, improving visual quality and quantitative metrics (PSNR, SSIM) [S1, S3].
*   **Limitations:** Assumes static backgrounds for the background merging variant [S3]. May not fully correct complex non-linear sensor responses without additional optimization steps [S2].
*   **When to Use:** When training data comes from multiple cameras with different sensors or when auto-exposure causes inconsistent lighting across views [S1, S3].

## Background
Radiometric self-calibration originated in the context of multi-view stereo and radiance field reconstruction to address the lack of color calibration between cameras [S3]. It was introduced in "Neural Volumes: Learning Dynamic Renderable Volumes from Images" (2019) to handle intensity differences between cameras [S3]. Later works extended it to dynamic scenes [S1] and tomography [S2], incorporating exposure correction and response curve optimization.

## Sources
[S1] Learning Compositional Radiance Fields of Dynamic Human Heads, https://arxiv.org/abs/2012.09955v1, fetched 2026-10-26
[S2] NeAT: Neural Adaptive Tomography, https://doi.org/10.48550/arxiv.2202.02171, fetched 2026-10-26
[S3] Neural Volumes: Learning Dynamic Renderable Volumes from Images, https://arxiv.org/abs/1906.07751, fetched 2026-10-26
