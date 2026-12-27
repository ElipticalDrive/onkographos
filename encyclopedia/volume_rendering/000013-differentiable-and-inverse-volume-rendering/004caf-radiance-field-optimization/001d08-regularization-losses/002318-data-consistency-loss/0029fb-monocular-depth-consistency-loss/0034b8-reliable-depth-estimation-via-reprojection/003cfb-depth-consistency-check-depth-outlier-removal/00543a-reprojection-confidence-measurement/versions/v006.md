# Reprojection Confidence Measurement

Also called: Warping-based confidence

## Overview
Reprojection Confidence Measurement is a method to measure depth accuracy and locate outliers by warping pixels from source images to target images and comparing similarities [S1, unofficial]. It solves the problem of wrong depth supervisions caused by moving objects, ill-posed views, and occlusions in neural rendering pipelines [S1, unofficial]. It sets itself apart from sibling methods like [Probabilistic Depth Testing](11488-probabilistic-depth-testing.md) by explicitly using photometric and feature-level consistency of warped images rather than probabilistic depth distributions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Source image $I_s$, target image $I_t$, source depth map $D_s$, source camera parameters $P_s$, target camera parameters $P_t$ [S1, unofficial].
*   **Outputs:** Confidence maps $C_{rgb}$, $C_{ssim}$, $C_{vgg}$ [S1, unofficial].

**Data Structures:**
*   Pixel coordinates $X = (x, y, d)$, where $(x, y)$ are 2D image coordinates and $d$ is the depth value [S1, unofficial].
*   Camera parameters $P$ containing intrinsic and extrinsic matrices [G].

**Steps:**
1.  **Warping:** Reproject pixels from the source view to the target view using the source depth [S1, unofficial]. For a pixel $X_s = (x_s, y_s, d_s)$ in the source image, compute its 3D position and project it to the target camera plane:
    $$X_t = \psi(\psi^{-1}(X_s, P_s), P_t)$$
    where $\psi$ maps 3D points to the camera plane and $\psi^{-1}$ maps 2D points to 3D points using the depth [S1, unofficial].
2.  **Sampling:** Sample the target image $I_t$ at the warped coordinates $X_t$ to obtain the warped source image $\hat{I}_s$:
    $$\hat{I}_s = I_t(X_t)$$ [G].
3.  **Feature Extraction:** Extract features from the source image $F_s = F_s(I_s)$ and the warped image $\hat{F}_s = F_t(X_t)$ using a pre-trained VGG network [S1, unofficial].
4.  **Confidence Calculation:** Compute three confidence metrics:
    *   **RGB Confidence:** Measures pixel-wise intensity difference [S1, unofficial].
        $$C_{rgb} = 1 - |I_s - \hat{I}_s|$$
    *   **SSIM Confidence:** Measures patch structure similarity [S1, unofficial].
        $$C_{ssim} = \text{SSIM}(I_s, \hat{I}_s)$$
    *   **VGG Confidence:** Measures feature-level similarity [S1, unofficial].
        $$C_{vgg} = 1 - ||F_s - \hat{F}_s||$$

**Parameters:**
*   The receptive fields of these confidence maps gradually expand from pixels to local patches to non-local regions [S1, unofficial].
*   SSIM uses the standard structural similarity index [G].
*   VGG features are from a pre-trained network (Simonyan & Zisserman, 2015) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Occlusions:** Pixels occluded in the target view will have large reprojection errors, correctly lowering confidence [S1, unofficial].
*   **Moving Objects:** Dynamic objects cause inconsistencies between source and target views, reducing confidence [S1, unofficial].
*   **Ill-posed Views:** Large baseline or poor overlap may lead to unreliable warping [S1, unofficial].

## Subtopics

### [Geometry Confidence Measurement](15151-geometry-confidence-measurement.md)
Measures geometry consistency of depths and flows across different views to identify outliers in multi-view stereo and neural rendering pipelines. It sets itself apart from sibling methods by explicitly combining geometric reprojection errors with optical flow consistency, rather than relying solely on photometric or feature similarity. It builds on Reprojection Confidence Measurement by adding a flow-based constraint to detect motion inconsistencies that reprojection alone might miss [G]. Choose it when motion or parallax artifacts need explicit flow-based validation alongside geometric reprojection.

### [Trust Prediction Network](24037-trust-prediction-network.md)
A lightweight convolutional neural network that predicts temporal trust values for accumulated and denoised path histories in stochastic Gaussian splatting denoising. It differs from sibling methods like Geometry Confidence Measurement by focusing specifically on the reliability of reprojection-based temporal accumulation rather than geometric surface validity. Choose it when temporal jitter or spurious disocclusion resets need dynamic weighting based on motion and photometric consistency.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Robust to outliers caused by motion and occlusions; uses multi-level similarity (pixel, patch, feature) [S1, unofficial].
*   **Limitations:** Not given in the sources. [G]

## Background
Originated in S-NeRF: Neural Radiance Fields for Street Views [S1, unofficial]. It is used in street view neural rendering to jointly optimize depth and appearance while handling dynamic scenes [S1, unofficial].

## Sources
[S1] S-NeRF: Neural Radiance Fields for Street Views, https://doi.org/10.48550/arxiv.2303.00749, fetched 2026-10-29 (unofficial)
