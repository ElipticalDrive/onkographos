# Color-Corrected Error Metrics
## Overview
Color-Corrected Error Metrics are an evaluation procedure designed to mitigate the impact of photometric variations—such as autoexposure shifts, white balance changes, and RGB clipping—in "in the wild" datasets like Tanks and Temples [S1]. By fitting a per-image color transformation before computing error, these metrics render quantitative comparisons between different view synthesis models (e.g., SVS vs. GLO) robust to lighting inconsistencies that would otherwise make evaluation ill-posed [S1]. This approach is distinct from training-time augmentations [S4] or perceptual losses [Perceptual Loss Training](2000-perceptual-loss-training.md) by strictly applying a correction during the metric calculation phase to isolate geometric and radiometric accuracy from camera-specific photometric artifacts [G].

## How it works
**Inputs:**
1. Rendered image $R$ containing RGB values [G].
2. Ground-truth image $I$ containing RGB values [G].
3. Mask $M$ indicating saturated or invalid pixels [S1].

**Outputs:**
Corrected rendered image $R'$ and final error metric values (e.g., PSNR, SSIM, LPIPS) [S1].

**Data Structures:**
*   **Pixel Vectors:** For each valid pixel $p$, let $r_p \in \mathbb{R}^3$ be the rendered RGB vector and $i_p \in \mathbb{R}^3$ be the ground-truth RGB vector [G].
*   **Polynomial Basis:** A quadratic expansion of the RGB values [S1]. For a 3-channel input, the basis vector $b(r_p)$ contains terms for the 3 channels, their squares, and their cross-products [G].

**Steps:**
1. **Filter Valid Pixels:** Identify all pixels $p$ where $M_p = 1$ (non-saturated) [S1].
2. **Construct Design Matrix:** For each valid pixel $p$, construct a basis vector $b(r_p)$ [G]. For a quadratic expansion of RGB, the basis typically includes $\{r_p^1, r_p^2, r_p^3, (r_p^1)^2, (r_p^2)^2, (r_p^3)^2, r_p^1 r_p^2, r_p^1 r_p^3, r_p^2 r_p^3\}$ plus a bias term (1) if an additive offset is included in the polynomial [G].
3. **Solve Least Squares:** Solve for the transformation matrix $T \in \mathbb{R}^{3 \times D}$ that minimizes the squared error between the transformed rendering and the ground truth:
   $$ \min_T \sum_{p: M_p=1} \| T \cdot b(r_p) - i_p \|^2 $$
   This is solved independently for each RGB channel using standard linear algebra solvers (e.g., normal equations or QR decomposition) [G].
4. **Apply Correction:** Compute the corrected rendered image $R'$ where each pixel $r'_p = T \cdot b(r_p)$ [G].
5. **Compute Metric:** Calculate the final error metric (e.g., PSNR, SSIM, LPIPS) between $R'$ and $I$ [S1].

**Parameters:**
*   **Polynomial Order:** Quadratic [S1].
*   **Saturation Threshold:** Not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **Saturated Pixels:** Must be explicitly ignored during the least squares fit to prevent the optimizer from trying to match clipped values, which would distort the color correction [S1].
*   **Ill-posedness:** If the scene is uniformly colored or lacks texture, the least squares problem may be ill-conditioned [G].

## Subtopics

### [Textural Complexity Objective](13002-textural-complexity-objective.md)
The Textural Complexity Objective ($T$) is a metric used in active view planning for radiance-field optimization to identify camera poses that capture regions with high photometric variation. Unlike geometric metrics that analyze 3D mesh structure, $T$ operates on 2D image projections, leveraging the fact that textural characteristics are readily discernible in 2D even if 3D geometry is ambiguous. It serves as a component of Color-Corrected Error Metrics, helping to mitigate photometric variations such as autoexposure shifts or white balance changes in "in the wild" datasets by prioritizing views with rich texture.

### Bradford Chromatic Adaptation for White Balance
A post-processing white balance technique using Bradford chromatic adaptation to map from a Planck/CIE-daylight illuminant to D65 [S2, unofficial]. It applies the Bradford chromatic adaptation transform directly to the scene-linear image before tone mapping [S2, unofficial]. This differs from simple gray-world or white-patch algorithms by providing a physically-based chromatic adaptation model [S2, unofficial].

### Phys3DGS Relighting Evaluation
For synthetic data, this method explicitly computes a 3-channel rescale factor for base color by taking the median value of all pixel-wise ratios between the model's prediction and ground truth [S3, unofficial]. For real captures, this rescale procedure is omitted, and only qualitative results are presented as no ground truth on base color is provided [S3, unofficial]. The PBR rendering pipeline operates in linear (HDR) space, and the final result is clipped to $[0, 1]$ and mapped to sRGB just before calculating photometric loss or evaluation [S3, unofficial].

### Color perturbation augmentation
A data augmentation technique simulating variable lighting and exposure by applying random affine transformations to RGB pixel values across training images [S4]. For each training image $I_i \in [0, 1]^{800 \times 800 \times 3}$, scale $s_{ij}$ and offset $b_{ij}$ are sampled uniformly for each channel $j$: $s_{ij} \sim \mathcal{U}(0.8, 1.2)$ and $b_{ij} \sim \mathcal{U}(-0.2, 0.2)$ [S4]. The transformation is applied as $\tilde{I}_{ij} = \min(1, \max(0, s_{ij} I_{ij} + b_{ij}))$ [S4]. Perturbations are applied to all training images except the first, which serves as the reference view [S4]. On the Lego dataset, this perturbation alone decreases NeRF's PSNR by approximately 10 dB on average compared to the original unperturbed dataset [S4].

### Camera Localization Evaluation
Verification of camera localization performance on NeRF synthetic dataset scenes using reprojection error vs photometric error [S5, unofficial]. Using reprojection error improves performance more than using photometric error alone, consistent with iNeRF results [S5, unofficial]. In scenes with insufficient color uniqueness (e.g., Materials), reprojection error may degrade performance due to mismatches between corresponding points [S5, unofficial]. In scenes with many local solutions for photometric errors (e.g., Mic, Ship), reprojection error does not avoid local solutions and does not improve performance [S5, unofficial]. A potential improvement is to propagate unique features other than color to empty regions in the same way as color fields [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Robust to autoexposure and white balance variations; allows fair comparison between models trained on different photometric assumptions [S1].
*   **Limitations:** Assumes the photometric variation can be modeled by a polynomial transformation of the RGB values [S1].
*   **When to use:** Evaluating view synthesis on "in the wild" datasets with uncontrolled lighting (e.g., Tanks and Temples) [S1].
*   **When not to use:** Not given in the sources. [G]

## Background
The method was introduced to evaluate view synthesis models on "in the wild" datasets like Tanks and Temples where camera parameters are not fixed [S1]. Martin-Brualla et al. investigated similar challenges with specialized training and evaluation procedures, but the specific quadratic polynomial fitting procedure for evaluation metrics was detailed in the Mip-NeRF 360 paper to neutralize photometric variation during benchmarking [S1]. The method addresses the issue that measuring view synthesis accuracy becomes ill-posed when the model must replicate unknown camera autoexposure settings [S1].

## Sources
[S1] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S2] Add volumetric rendering, advanced materials, and imager effects, https://github.com/MihrimatriX/photon-engine/pull/3, fetched 2026-10-28 (unofficial)
[S3] Phys3DGS: Physically-based 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2409.10335, fetched 2026-10-26 (unofficial)
[S4] NeRF in the Wild: Neural Radiance Fields for Unconstrained Photo Collections, https://doi.org/10.1109/cvpr46437.2021.00713, fetched 2026-10-26
[S5] Neural Density-Distance Fields, https://doi.org/10.48550/arXiv.2207.14455, fetched 2026-10-27 (unofficial)
