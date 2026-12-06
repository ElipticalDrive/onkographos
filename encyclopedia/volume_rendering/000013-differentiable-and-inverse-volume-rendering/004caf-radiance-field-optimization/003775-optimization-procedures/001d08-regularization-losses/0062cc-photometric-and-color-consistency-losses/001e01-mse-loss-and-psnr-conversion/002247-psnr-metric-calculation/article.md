# PSNR Metric Calculation

Also called: PSNR Calculation, PSNR Metric, Peak Signal-to-Noise Ratio

## Overview
Peak Signal-to-Noise Ratio (PSNR) evaluates the photometric quality of reconstructed images or volumes by comparing predicted pixel values against ground-truth references [S2, unofficial][S4]. It quantifies the mean squared error (MSE) between two images on a logarithmic decibel (dB) scale, where higher values indicate better fidelity [S2, unofficial][S4]. Unlike structural metrics such as SSIM, PSNR treats all pixel errors equally based on magnitude, making it sensitive to large smooth regions but less responsive to perceptual details like specular highlights [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Two images (or volumes) of identical dimensions: the ground-truth image $Y$ and the predicted/reconstructed image $\hat{Y}$ [S5, unofficial].
- **Output:** A single scalar value representing the PSNR in decibels (dB) [S2, unofficial].

**Data Structures:**
- Images are stored as 2D arrays (for 2D images) or 3D arrays (for volumes) with shape $(H, W, C)$, where $H$ is height, $W$ is width, and $C$ is the number of channels (typically 3 for RGB) [G].
- For 3D volumes, the input is a 3D array $(D, H, W, C)$ or $(D, H, W)$, where $D$ is depth [G]. The metric is often computed per slice or over the entire volume depending on the specific variant [G].

**Parameters:**
- **MAX:** The maximum possible pixel value of the image [S4]. For normalized float images in $[0, 1]$, $\text{MAX} = 1.0$ [S2, unofficial]. For 8-bit integer images, $\text{MAX} = 255$ [G].
- **eps:** A small constant added to the MSE to prevent $\log(0)$ [S3, unofficial]. Typical value is $10^{-10}$ [S3, unofficial].

**Steps:**
1. **Validation:** Ensure that the input images $Y$ and $\hat{Y}$ have identical spatial dimensions (width and height) and channel counts. If dimensions mismatch, the metric is undefined or returns an error/infinity [S6, unofficial].
2. **Compute MSE:** Calculate the Mean Squared Error between $Y$ and $\hat{Y}$ [S5, unofficial].
   $$ \text{MSE} = \frac{1}{H \cdot W \cdot C} \sum_{h=1}^{H} \sum_{w=1}^{W} \sum_{c=1}^{C} (Y_{h,w,c} - \hat{Y}_{h,w,c})^2 $$
   where $Y_{h,w,c}$ and $\hat{Y}_{h,w,c}$ are the pixel values at index $(h, w, c)$ [S4][S5, unofficial].
3. **Compute PSNR:** Apply the logarithmic transformation [S1, unofficial][S4].
   $$ \text{PSNR} = 10 \log_{10} \left( \frac{\text{MAX}^2}{\text{MSE}} \right) $$
   Alternatively, using the identity $10 \log_{10}(x^2) = 20 \log_{10}(x)$:
   $$ \text{PSNR} = 20 \log_{10} \left( \frac{\text{MAX}}{\sqrt{\text{MSE}}} \right) $$
   To avoid numerical instability when MSE is zero (perfect prediction), add a small epsilon to the denominator [S3, unofficial]:
   $$ \text{PSNR} = 10 \log_{10} \left( \frac{\text{MAX}^2}{\text{MSE} + \epsilon} \right) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_psnr(target: list, predicted: list, max_val: float = 1.0, eps: float = 1e-10) -> float:
    """
    Calculate Peak Signal-to-Noise Ratio between two images/volumes.
    
    Args:
        target: Ground truth image/volume as a nested list or array.
        predicted: Reconstructed image/volume as a nested list or array.
        max_val: Maximum possible pixel value (e.g., 1.0 for [0,1] floats).
        eps: Small constant to prevent log(0).
        
    Returns:
        PSNR value in dB.
    """
    # Validate dimensions
    if len(target) != len(predicted):
        raise ValueError("Images must have the same height.")
    for i in range(len(target)):
        if len(target[i]) != len(predicted[i]):
            raise ValueError("Images must have the same width.")
        for j in range(len(target[i])):
            if len(target[i][j]) != len(predicted[i][j]):
                raise ValueError("Images must have the same number of channels.")

    height = len(target)
    width = len(target[0])
    channels = len(target[0][0])
    total_pixels = height * width * channels

    mse_sum = 0.0
    for h in range(height):
        for w in range(width):
            for c in range(channels):
                diff = target[h][w][c] - predicted[h][w][c]
                mse_sum += diff * diff

    mse = mse_sum / total_pixels
    psnr = 10 * math.log10((max_val ** 2) / (mse + eps))
    return psnr
```

**Edge Cases and Pitfalls:**
- **Zero MSE:** If the prediction is identical to the target, MSE is 0, leading to infinite PSNR. In practice, a small epsilon is added to the denominator [S2, unofficial][S3, unofficial].
- **Dimension Mismatch:** If input images have different sizes, the metric is undefined. Implementations should check and raise an error or return infinity [S6, unofficial].
- **Dynamic Range:** The value of MAX must match the data range. Using MAX=255 for normalized [0,1] data will yield incorrect results [G].
- **Perceptual Irrelevance:** PSNR averages over all pixels, weighting large smooth regions heavily. It ignores small but perceptually important features like specular highlights or fine textures (e.g., grass blades) [S1, unofficial].
- **Interpretation:** A difference of 3 dB corresponds to a halving of the squared error; 6 dB corresponds to a quartering [S1, unofficial].

## Subtopics

### [3D Evaluation Metrics](2903-3d-evaluation-metrics.md)
3D Evaluation Metrics quantify the fidelity of reconstructed volumetric or radiance-field representations against ground-truth references, addressing the problem of assessing both geometric accuracy and photometric consistency in 3D reconstruction. Unlike sibling methods that focus on specific aspects like mesh topology [Mesh Reconstruction Evaluation](2909-mesh-reconstruction-evaluation.md) or surface orientation [Normal Consistency](3050-normal-consistency.md), this category encompasses a suite of metrics including PSNR, SSIM, and mIoU to provide a comprehensive assessment of reconstruction quality. It extends evaluation to 3D volumes and multi-view consistency compared to PSNR Metric Calculation, and provides specific algorithmic definitions rather than just aggregated results like Benchmark Performance Numbers.

### [Noise Floor Estimation via MAD](3105-noise-floor-estimation-via-mad.md)
Estimates the noise standard deviation $\sigma$ of a volume to determine the irreducible error floor, which is necessary for calculating the theoretical maximum PSNR. It distinguishes itself from standard global variance by applying robust Median Absolute Deviation (MAD) estimators to high-frequency residuals, resisting bias from signal structures that would distort standard deviation calculations.

### [Benchmark Performance Numbers](3471-benchmark-performance-numbers.md)
Benchmark performance numbers compile reported evaluation metrics for radiance-field optimization methods, primarily using the Mip-NeRF 360 dataset's room-scale scenes. The compilation tracks photometric quality (PSNR, LPIPS) alongside resource costs (training time, inference FPS, primitive count) to contextualize method comparisons. It highlights discrepancies where perceptual metrics diverge from pixel-wise error and warns against cherry-picked or training-set metrics. Builds on PSNR Metric Calculation and relates to 3D Evaluation Metrics, Noise Floor Estimation via MAD, and PSNR Difference Metric for Ablation.

### [PSNR Difference Metric for Ablation](5656-psnr-difference-metric-for-ablation.md)
The PSNR Difference Metric for Ablation quantifies the performance degradation caused by removing a specific component from a rendering pipeline by comparing the Peak Signal-to-Noise Ratio (PSNR) of the ablated configuration against the full method. It isolates the error ratio independent of the bit depth (MAX), as MAX cancels out in the logarithmic difference, providing a scale-invariant measure of quality loss.

### PSNR Loss
Computes the Peak Signal-to-Noise Ratio between predicted and target images, used as a regression metric during training [S7, unofficial].
Formula: $\text{PSNR} = 20 \log_{10}\left(\frac{\text{max\_val}}{\sqrt{\text{MSE}}}\right)$
Parameter: `max_val` (default 1.0): maximum possible pixel value in the target image [S7, unofficial].

### Color PSNR (YUV)
Computes color degradation by converting RGB to YUV and combining per-component PSNR values [S8].
Steps:
1. Associate points in the distorted content to reference points using nearest neighbor algorithm [S8].
2. Convert RGB color values to YUV color space per ITU-R BT.709-3 [S8].
3. Compute PSNR for Y, U, and V components separately [S8].
4. Combine components using weighted average: $PSNRYUV = \frac{6 \cdot PSNRY + PSNRU + PSNRV}{8}$ [S8].

### Masked PSNR Calculation
Calculates the Peak Signal-to-Noise Ratio (PSNR) between rendered and ground truth images, restricted to pixels defined by a binary mask [S9, unofficial].
Steps:
1. Load the rendered image, ground truth image, and mask image [S9, unofficial].
2. Iterate through all image filenames in the rendered images directory [S9, unofficial].
3. Construct paths for the ground truth image, rendered image, and mask (appending '.png' to the filename) [S9, unofficial].
4. Segment both images using the mask, keeping only pixels where the mask value is non-zero [S9, unofficial].
5. Normalize the segmented pixel values to the range [0, 1] by dividing by 255.0 [S9, unofficial].
6. Convert the normalized segmented arrays to PyTorch tensors [S9, unofficial].
7. Compute the PSNR metric using the `PeakSignalNoiseRatio` class with a data range of 1.0 [S9, unofficial].
Parameter: `data_range`: The dynamic range of the input data, set to 1.0 for normalized [0, 1] images [S9, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the total number of pixels (or voxels) in the image/volume. The computation involves a single pass to calculate squared differences and a constant-time logarithmic operation [G].
- **Memory Complexity:** $O(1)$ auxiliary space if computed incrementally, or $O(N)$ if storing intermediate squared differences [G].
- **Measured Performance:** PSNR is widely used in radiance-field optimization benchmarks. For example, on the Mip-NeRF 360 dataset, methods are compared based on PSNR values, with higher PSNR indicating better reconstruction [S1, unofficial]. Typical target PSNR for NeRF on Blender scenes is 31–33 dB [S2, unofficial].
- **Scaling:** PSNR scales logarithmically with the inverse of MSE. A 3 dB increase corresponds to a halving of the squared error [S1, unofficial].
- **Strengths:** Simple to compute, widely understood, and provides a single scalar value for easy comparison. It is sensitive to pixel-wise accuracy [G].
- **Limitations:** Does not correlate well with human perception, especially for images with fine details or textures. It weights large smooth regions more heavily than small bright features [S1, unofficial]. It is sensitive to noise and artifacts that may not be perceptually significant [G].
- **When to Use:** When pixel-wise accuracy is the primary concern, and for comparing methods in standardized benchmarks where PSNR is the established metric [G].
- **When Not to Use:** When perceptual quality is more important than pixel-wise accuracy, or when the image contains significant structural details that PSNR may overlook [G].

## Background
PSNR is widely used in academic papers comparing different rendering pipelines, such as 3D Gaussian Splatting, Mip-NeRF, and InstantNGP [S1, unofficial]. The metric is particularly prevalent in novel view synthesis and volume rendering literature for evaluating photometric fidelity [S2, unofficial].

## Sources
[S1] An Architectural Review of the 3D Gaussian Splatting Rendering Pipeline, https://doi.org/10.5281/zenodo.21739653, fetched 2026-10-26 (unofficial)
[S2] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S3] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S4] Discretized Gaussian Representation for Tomographic Reconstruction, https://doi.org/10.1109/ICCV51701.2025.02325, fetched 2026-10-27
[S5] ayush-chauhan-1202/physics-aware-ct-reconstruction, https://github.com/ayush-chauhan-1202/physics-aware-ct-reconstruction, fetched 2026-10-27 (unofficial)
[S6] andersblomqvist/unity-nanovdb-renderer, https://github.com/andersblomqvist/unity-nanovdb-renderer, fetched 2026-10-27 (unofficial)
[S7] suvadityamuk/NeRF-Experiments, https://github.com/suvadityamuk/NeRF-Experiments, fetched 2026-10-27 (unofficial)
[S8] A novel methodology for quality assessment of voxelized point clouds, https://doi.org/10.1117/12.2322741, fetched 2026-10-30
[S9] Lewis-Stuart-11/3D-Plant-View-Synthesis, https://github.com/Lewis-Stuart-11/3D-Plant-View-Synthesis, fetched 2026-10-27 (unofficial)
