# PSNR Metric Calculation

Also called: PSNR Calculation, PSNR Metric, Peak Signal-to-Noise Ratio

## Overview
Peak Signal-to-Noise Ratio (PSNR) is a standard benchmark metric used to evaluate the photometric quality of reconstructed images or volumes in novel view synthesis and radiance field optimization [S1, unofficial][S2, unofficial][S4]. It quantifies the fidelity of a predicted image $y$ against a ground-truth reference $x$ by converting the Mean Squared Error (MSE) into a logarithmic decibel (dB) scale, where higher values indicate better reconstruction quality [S2, unofficial][S3, unofficial][S4]. Unlike structural metrics such as SSIM, PSNR focuses strictly on pixel-wise intensity errors, making it a fast, objective measure of raw reconstruction accuracy, though it is known to correlate imperfectly with human perception [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Two images (or volumes) $x$ (ground truth) and $y$ (prediction/reconstruction). Both must have identical dimensions $W \times H$ and the same number of channels (typically 3 for RGB) [S6, unofficial].
- **Output:** A single floating-point scalar representing the PSNR in decibels (dB) [S2, unofficial].

**Data Structures:**
- The inputs are treated as arrays of pixel values [S5, unofficial][S6, unofficial]. For standard 8-bit images, values are integers in $[0, 255]$ [G]. For normalized floating-point images (common in neural rendering), values are typically in $[0, 1]$ [S2, unofficial][S9, unofficial].

**Parameters:**
- **MAX:** The maximum possible pixel value. For 8-bit images, $MAX = 255$. For normalized $[0, 1]$ images, $MAX = 1.0$ [S2, unofficial][S4].
- **eps:** A small constant added to the MSE to prevent division by zero or logarithm of zero. Typical value: $10^{-10}$ [S3, unofficial].

**Step-by-Step Method:**

1.  **Validation:** Verify that the input images $x$ and $y$ have identical width and height. If dimensions mismatch, the metric is undefined or returns an error/infinity [S6, unofficial].
2.  **Compute MSE:** Calculate the Mean Squared Error between $x$ and $y$ [S5, unofficial].
    -   For each pixel $i$ (where $i$ ranges from $0$ to $N-1$, and $N = W \times H$), compute the squared difference across all channels (e.g., R, G, B) [S6, unofficial].
    -   Sum these squared differences.
    -   Divide by the total number of pixels $N$ [S6, unofficial].
    $$ \text{MSE}(x, y) = \frac{1}{N} \sum_{i=0}^{N-1} \| x_i - y_i \|^2 $$
    Where $\| \cdot \|$ denotes the Euclidean distance across color channels [S4][S6, unofficial].
3.  **Compute PSNR:** Apply the logarithmic transformation [S3, unofficial].
    $$ \text{PSNR} = 10 \log_{10} \left( \frac{\text{MAX}^2}{\text{MSE}(x, y)} \right) $$
    Alternatively, using the identity $10 \log_{10}(A^2) = 20 \log_{10}(A)$:
    $$ \text{PSNR} = 20 \log_{10} \left( \frac{\text{MAX}}{\sqrt{\text{MSE}(x, y)}} \right) $$
    To ensure numerical stability, replace MSE with $\text{MSE} + \epsilon$ inside the logarithm, where $\epsilon = 10^{-10}$ [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_psnr(image_gt, image_pred, max_val=1.0, eps=1e-10):
    """
    Calculate Peak Signal-to-Noise Ratio between two images.
    
    Args:
        image_gt: Ground truth image array (H, W, C) or (H, W).
        image_pred: Predicted image array (H, W, C) or (H, W).
        max_val: Maximum possible pixel value (e.g., 1.0 for [0,1], 255 for [0,255]).
        eps: Small constant to prevent log(0).
        
    Returns:
        psnr: Float value in dB.
    """
    # 1. Validate dimensions
    if image_gt.shape != image_pred.shape:
        raise ValueError("Images must have identical dimensions.")
    
    # 2. Compute Mean Squared Error (MSE)
    # Calculate squared difference for each pixel/channel
    squared_diff = (image_gt - image_pred) ** 2
    
    # Mean over all pixels and channels
    # If images are (H, W, C), mean() averages over all axes
    mse = squared_diff.mean()
    
    # 3. Compute PSNR
    # Avoid division by zero and log(0)
    psnr = 10 * math.log10((max_val ** 2) / (mse + eps))
    
    return psnr
```

**Edge Cases and Pitfalls:**
- **Zero Error:** If the prediction is identical to the ground truth, MSE is 0 [S2, unofficial]. The formula yields infinity. In practice, `eps` prevents this, resulting in a very large finite number [S2, unofficial].
- **Dynamic Range:** Using the wrong `MAX` value (e.g., 255 for normalized [0,1] data) scales the PSNR incorrectly by $20 \log_{10}(255) \approx 48$ dB [S2, unofficial].
- **Perceptual Mismatch:** PSNR weights large smooth regions heavily and ignores small bright features (like specular highlights) because it averages over all pixels [S1, unofficial]. It does not account for structural similarity or human visual perception [S1, unofficial].

## Subtopics

### [3D Evaluation Metrics](2903-3d-evaluation-metrics.md)
3D Evaluation Metrics quantify the fidelity of reconstructed volumetric or radiance-field representations against ground-truth references, addressing the problem of assessing both geometric accuracy and photometric consistency in 3D reconstruction. Unlike sibling methods that focus on specific aspects like mesh topology [Mesh Reconstruction Evaluation](2909-mesh-reconstruction-evaluation.md) or surface orientation [Normal Consistency](3050-normal-consistency.md), this category encompasses a suite of metrics including PSNR, SSIM, and mIoU to provide a comprehensive assessment of reconstruction quality. It extends evaluation to 3D volumes and multi-view consistency compared to [PSNR Metric Calculation](2742-psnr-metric-calculation.md), and provides specific algorithmic definitions rather than just aggregated results like [Benchmark Performance Numbers](3471-benchmark-performance-numbers.md).

### [Noise Floor Estimation via MAD](3105-noise-floor-estimation-via-mad.md)
Estimates the noise standard deviation $\sigma$ of a volume to determine the irreducible error floor, which is necessary for calculating the theoretical maximum PSNR. It distinguishes itself from standard global variance by applying robust Median Absolute Deviation (MAD) estimators to high-frequency residuals, resisting bias from signal structures that would distort standard deviation calculations.

### [Benchmark Performance Numbers](3471-benchmark-performance-numbers.md)
Benchmark performance numbers provide standardized quantitative comparisons of radiance field optimization methods, primarily reporting average Peak Signal-to-Noise Ratio (PSNR) and Learned Perceptual Image Patch Similarity (LPIPS) on the Mip-NeRF 360 room-scale dataset. They differ from single-scene metrics by aggregating results across multiple scenes and warning evaluators to verify test-set performance, perceptual similarity, and resource constraints like inference FPS, model size, and memory footprint.

### [PSNR Difference Metric for Ablation](5656-psnr-difference-metric-for-ablation.md)
The PSNR Difference Metric for Ablation quantifies the performance degradation caused by removing a specific component from a rendering pipeline by comparing the Peak Signal-to-Noise Ratio (PSNR) of the ablated configuration against the full method. It isolates the error ratio independent of the bit depth (MAX), as MAX cancels out in the logarithmic difference, providing a scale-invariant measure of quality loss.

### PSNR Loss
Computes the Peak Signal-to-Noise Ratio between predicted and target images, used as a regression metric during training [S7, unofficial].
**Formula:**
$$ \text{PSNR} = 20 \log_{10}\left(\frac{\text{max\_val}}{\sqrt{\text{MSE}}}\right) $$
**Parameter:**
- `max_val` (default 1.0): maximum possible pixel value in the target image [S7, unofficial].

### Color PSNR (YUV)
Computes color degradation by converting RGB to YUV and combining per-component PSNR values [S8].
**Steps:**
1. Associate points in the distorted content to reference points using nearest neighbor algorithm [S8].
2. Convert RGB color values to YUV color space per ITU-R BT.709-3 [S8].
3. Compute PSNR for Y, U, and V components separately [S8].
4. Combine components using weighted average: $PSNRYUV = \frac{6 \cdot PSNRY + PSNRU + PSNRV}{8}$ [S8].

### Masked PSNR Calculation
Calculates the Peak Signal-to-Noise Ratio (PSNR) between rendered and ground truth images, restricted to pixels defined by a binary mask [S9, unofficial].
**Steps:**
1. Load the rendered image, ground truth image, and mask image [S9, unofficial].
2. Iterate through all image filenames in the rendered images directory [S9, unofficial].
3. Construct paths for the ground truth image, rendered image, and mask (appending '.png' to the filename) [S9, unofficial].
4. Segment both images using the mask, keeping only pixels where the mask value is non-zero [S9, unofficial].
5. Normalize the segmented pixel values to the range [0, 1] by dividing by 255.0 [S9, unofficial].
6. Convert the normalized segmented arrays to PyTorch tensors [S9, unofficial].
7. Compute the PSNR metric using the `PeakSignalNoiseRatio` class with a data range of 1.0 [S9, unofficial].
**Parameter:**
- `data_range`: The dynamic range of the input data, set to 1.0 for normalized [0, 1] images [S9, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- **Time:** $O(N)$, where $N$ is the total number of pixels (or voxels) in the image/volume. The calculation involves a single pass to compute squared differences and a constant-time logarithmic operation [S4][S6, unofficial].
- **Memory:** $O(1)$ auxiliary memory if computed in a streaming fashion, or $O(N)$ if storing the full difference array before reduction [S4].

**Measured Performance:**
- PSNR is widely reported in radiance field literature [S4]. For example, target PSNR for NeRF paper Blender scenes is 31–33 dB [S2, unofficial].
- A difference of 3 dB corresponds to a halving of the squared error, and 6 dB corresponds to a quartering [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Provides a single scalar value for easy comparison [S4].
- **Limitations:** It is an average over every pixel, weighting large smooth regions heavily and ignoring small bright features like specular highlights or grass blades [S1, unofficial]. It does not correlate well with human perception compared to metrics like SSIM or LPIPS [S1, unofficial].

**When to Use:**
- Use PSNR for quick, objective evaluation of raw pixel fidelity during training or when comparing methods on standard benchmarks where computational cost of perceptual metrics is prohibitive [S2, unofficial][S4].

**When Not to Use:**
- Avoid using PSNR as the sole metric for perceptual quality assessment, especially when structural details or high-frequency textures are critical [S1, unofficial].

## Background
PSNR originated as a standard metric in signal processing and image compression [S4]. In the context of volume rendering and neural radiance fields, it is used as a standard benchmark for image quality in novel view synthesis [S2, unofficial]. The metric is frequently cited in foundational papers such as those introducing NeRF and 3D Gaussian Splatting, often alongside SSIM and LPIPS to provide a more complete picture of reconstruction quality [S1, unofficial][S4].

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
