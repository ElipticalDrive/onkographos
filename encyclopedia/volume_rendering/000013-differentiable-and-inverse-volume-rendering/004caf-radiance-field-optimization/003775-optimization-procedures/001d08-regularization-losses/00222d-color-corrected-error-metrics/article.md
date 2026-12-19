# Color-Corrected Error Metrics


## Overview
Color-Corrected Error Metrics are an evaluation procedure designed to mitigate the impact of photometric variations—such as autoexposure shifts, white balance changes, and RGB clipping—on view synthesis accuracy in unconstrained "in the wild" datasets like Tanks and Temples [S1]. Unlike standard photometric losses that assume fixed camera response, this method fits a per-image quadratic polynomial to map rendered RGB values to ground truth, thereby neutralizing global brightness and color shifts before computing metrics like PSNR, SSIM, or LPIPS [S1]. This allows for quantitative comparison between models trained with different photometric assumptions (e.g., those that explicitly model appearance embeddings versus those that do not) [S1].

## How it works
**Inputs:**
*   Rendered image $R \in [0, 1]^{H \times W \times 3}$ [G].
*   Ground truth image $I \in [0, 1]^{H \times W \times 3}$ [G].
*   A mask $M_{sat}$ identifying saturated (clipped) pixels in $I$ [S1].

**Outputs:**
*   Corrected error metric value (e.g., PSNR, SSIM) computed on the color-corrected rendered image [S1].

**Data Structures:**
*   No persistent data structures are required; the correction is computed per-image during evaluation [G].

**Steps:**
1.  **Mask Saturated Pixels:** Identify pixels in the ground truth image $I$ that are saturated (clipped) [S1].
2.  **Solve Least Squares Problem:** For each image, solve for the coefficients of a quadratic polynomial expansion that maps the rendered RGB values $R$ to the ground truth $I$ [S1].
    *   Let the quadratic expansion for channel $c$ be:
        $$ \hat{I}_{ij}^c = a_c + b_c R_{ij}^c + d_c (R_{ij}^c)^2 $$
        where $a_c, b_c, d_c$ are the coefficients for channel $c$, and $(i,j)$ indexes the pixel [S1].
    *   The coefficients are found by minimizing the sum of squared errors over all non-saturated pixels:
        $$ \min_{a_c, b_c, d_c} \sum_{(i,j) \notin M_{sat}} \left( I_{ij}^c - (a_c + b_c R_{ij}^c + d_c (R_{ij}^c)^2) \right)^2 $$
3.  **Apply Correction:** Compute the corrected rendered image $\tilde{R}$ using the fitted coefficients:
    $$ \tilde{R}_{ij}^c = a_c + b_c R_{ij}^c + d_c (R_{ij}^c)^2 $$
4.  **Compute Metric:** Calculate the desired error metric (e.g., PSNR, SSIM) between $\tilde{R}$ and $I$ [S1].

**Parameters:**
*   Polynomial degree: 2 (quadratic) [S1].
*   Saturated pixel threshold: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Saturated Pixels:** Ignoring saturated pixels is critical; including them would bias the polynomial fit towards the clipped values, failing to correct the underlying photometric error [S1].
*   **Ill-posedness:** Without color correction, evaluating view synthesis on images with varying autoexposure is ill-posed, as the model cannot be expected to replicate arbitrary camera settings [S1].
*   **Metric Discrepancy:** While color correction makes models quantitatively comparable, it may hide perceptual differences in color fidelity that are not captured by the polynomial fit [S1].

## Subtopics

### [Textural Complexity Objective](13002-textural-complexity-objective.md)
The Textural Complexity Objective ($T$) is a metric used in active view planning for radiance-field optimization to identify camera poses that capture regions with high photometric variation. Unlike geometric metrics that analyze 3D mesh structure, $T$ operates on 2D image projections, leveraging the fact that textural characteristics are readily discernible in 2D even if 3D geometry is ambiguous. It serves as a component of Color-Corrected Error Metrics, helping to mitigate photometric variations such as autoexposure shifts or white balance changes in "in the wild" datasets by prioritizing views with rich texture.

### Bradford Chromatic Adaptation for White Balance
A post-processing white balance technique using Bradford chromatic adaptation to map from a Planck/CIE-daylight illuminant to D65 [S2, unofficial]. It applies the Bradford chromatic adaptation transform to the scene-linear image before tone mapping [S2, unofficial]. This differs from simple gray-world or white-patch algorithms by providing a more physically grounded color constancy correction [S2, unofficial].

### Phys3DGS Relighting Evaluation
For synthetic data, this method explicitly computes a 3-channel rescale factor for base color by taking the median value of all pixel-wise ratios between the model's prediction and ground truth [S3, unofficial]. For real captures, this rescale procedure is omitted, and only qualitative results are presented as no ground truth on base color is provided [S3, unofficial]. The PBR rendering pipeline operates in linear (HDR) space, and the final result is clipped to [0, 1] and mapped to SRGB just before calculating photometric loss or evaluation [S3, unofficial].

### Color perturbation augmentation
A data augmentation technique simulating variable lighting and exposure by applying a random scale and shift transformation to RGB pixel values across training images [S4]. For each training image $I_i \in [0, 1]^{800 \times 800 \times 3}$, scale $s_{ij}$ and offset $b_{ij}$ are sampled uniformly for each channel $j$: $s_{ij} \sim \mathcal{U}(0.8, 1.2)$ and $b_{ij} \sim \mathcal{U}(-0.2, 0.2)$ [S4]. The perturbed image is computed as $\tilde{I}_{ij} = \min(1, \max(0, s_{ij} I_{ij} + b_{ij}))$ [S4]. Perturbations are applied to all training images except the first, which serves as the reference view [S4]. On the Lego dataset, this perturbation alone decreases NeRF's PSNR by approximately 10 dB on average compared to the original unperturbed dataset [S4].

### Camera Localization Evaluation
Verification of camera localization performance on NeRF synthetic dataset scenes using reprojection error vs photometric error [S5, unofficial]. Using reprojection error improves performance more than using photometric error alone, consistent with iNeRF results [S5, unofficial]. In scenes with insufficient color uniqueness (e.g., Materials), reprojection error may degrade performance due to mismatches between corresponding points [S5, unofficial]. In scenes with many local solutions for photometric errors (e.g., Mic, Ship), reprojection error does not avoid local solutions and does not improve performance [S5, unofficial]. A potential improvement is to propagate unique features other than color to empty regions in the same way as color fields [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Enables fair quantitative comparison between models trained on datasets with varying photometric conditions [S1]. Neutralizes global brightness and color shifts that are not part of the scene geometry [S1].
*   **Limitations:** Does not correct for local photometric inconsistencies (e.g., specular highlights, shadows) that are not captured by a global quadratic polynomial [S1]. May mask perceptual color errors if the polynomial fit is poor [S1].
*   **When to Use:** When evaluating view synthesis on "in the wild" datasets with uncontrolled lighting or camera settings [S1].
*   **When Not to Use:** When the goal is to evaluate the model's ability to replicate specific camera settings or when ground truth is strictly controlled and free of photometric variation [S1].

## Background
The challenge of photometric variation in "in the wild" datasets was highlighted by the observation that camera autoexposure and auto white balance can vary between images, and many images are overexposed, resulting in clipped RGB values [S1]. This makes evaluation difficult as measuring the accuracy of a view synthesis algorithm becomes an ill-posed task when faced with photometric variation [S1]. Martin-Brualla et al. investigated this challenge by constructing specialized training and evaluation procedures [S1]. The Color-Corrected Error Metrics described here were constructed to address this issue orthogonally to the challenges posed by the unbounded nature of a scene, allowing for quantitative comparison between models like Stable View Synthesis (SVS) and the GLO model variant [S1].

## Sources
[S1] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S2] Add volumetric rendering, advanced materials, and imager effects, https://github.com/MihrimatriX/photon-engine/pull/3, fetched 2026-10-28 (unofficial)
[S3] Phys3DGS: Physically-based 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2409.10335, fetched 2026-10-26 (unofficial)
[S4] NeRF in the Wild: Neural Radiance Fields for Unconstrained Photo Collections, https://doi.org/10.1109/cvpr46437.2021.00713, fetched 2026-10-26
[S5] Neural Density-Distance Fields, https://doi.org/10.48550/arXiv.2207.14455, fetched 2026-10-27 (unofficial)
