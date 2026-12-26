# Bloom
Also called: Bloom Effect, Bloom Post-Processing, Cross-shaped bloom, Luminance-based bright pass, Multi-Scale Gaussian Bloom

## Overview
Bloom is a screen-space post-processing effect that identifies bright parts of a display image, blurs them over a pyramid of scales, and adds the result back to the original [S1, unofficial][S3, unofficial]. It differs from [Frustum Raycasting and Blending](3465-frustum-raycasting-and-blending.md) and [Cloud Compositing & Tone Mapping](3628-cloud-compositing-tone-mapping.md) by operating entirely in 2D screen space after rendering, rather than computing volumetric light transport or ray marching [S1, unofficial][S3, unofficial].

## How it works
The method processes a display image (e.g., `.png`, `.ppm`) through a sequence of filtering and compositing steps [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** The final rendered scene image (color buffer) [S1, unofficial].
*   **Output:** The scene image with the bloom glow applied [S1, unofficial][S3, unofficial].

**Steps:**
1.  **Luminance Extraction and Soft Thresholding:** Calculate the luminance of each pixel [G]. Apply a soft threshold to determine which pixels contribute to the bloom [S3, unofficial].
2.  **Multi-Scale Gaussian Blur:** Apply a Gaussian blur to the bright pass over a pyramid of scales, meaning the image is downsampled and blurred at multiple resolutions to create a spread of glow sizes [S1, unofficial][S3, unofficial].
3.  **Compositing:** Add the blurred result back to the original image [S1, unofficial].

**Parameters:**
*   **Soft Threshold:** The luminance cutoff that determines which pixels contribute to the bloom [S3, unofficial].
*   **Bloom Weight:** A multiplier for the intensity of the added bloom, adjustable via a slider without restarting the rendering pipeline [S2].
*   **Number of Scales, Blur Radius, and Standard Deviation ($\sigma$):** Not given in the sources [S1, unofficial][S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Tone Mapping Interaction:** Activating bloom automatically enables Camera->ACES tone mapping in some implementations [S2].
*   **Photo Mode Limitation:** Bloom is disabled in Photo Mode, even at resolutions up to 12000x12000 [S2].
*   **Performance Overhead:** The effect calculates bloom when rendering settings change and uses the same sample count as the top-level render, which can impact performance [S2].
*   **Artifacts:** Bugs may cause dark points or artifacts in the bloom effect if not implemented correctly [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def apply_bloom(scene_image, threshold, bloom_weight, num_scales):
    # Step 1: Luminance extraction and soft thresholding
    # Luminance calculation using standard Rec. 709 weights [G]
    luminance = [[0.2126 * scene_image[r][c][0] + 0.7152 * scene_image[r][c][1] + 0.0722 * scene_image[r][c][2]
                  for c in range(scene_image.width)] for r in range(scene_image.height)]
    # Soft threshold: pixels above threshold contribute, others are zero [S3, unofficial]
    # Implementation uses a linear ramp for soft thresholding as a standard gap [G]
    mask = [[max(0.0, min(1.0, (luminance[r][c] - threshold) / 0.1)) for c in range(scene_image.width)]
            for r in range(scene_image.height)]
    bright_pass = [[[scene_image[r][c][k] * mask[r][c] for k in range(3)] for c in range(scene_image.width)]
                   for r in range(scene_image.height)]

    # Step 2: Multi-scale Gaussian blur over a pyramid of scales [S1, unofficial][S3, unofficial]
    blurred_layers = []
    current_image = bright_pass
    for scale in range(num_scales):
        if scale > 0:
            current_image = downsample_2x2(current_image)
        blurred = gaussian_blur_separable(current_image, kernel_size=5)
        blurred_layers.append(blurred)

    # Step 3: Compositing
    # Add the blurred result back to the original image [S1, unofficial]
    bloom_accumulated = sum_2d_arrays(blurred_layers)
    final_image = add_2d_arrays(scene_image, bloom_accumulated)
    return final_image

def downsample_2x2(image):
    return [[[sum(image[r*2+i][c*2+j][k] for i in range(2) for j in range(2)) / 4.0
              for c in range((len(image[0]) + 1) // 2)]
             for r in range((len(image) + 1) // 2)]

def gaussian_blur_separable(image, kernel_size=5):
    sigma = kernel_size / 6.0
    kernel = [math.exp(-((i - kernel_size//2)**2) / (2 * sigma**2)) for i in range(kernel_size)]
    kernel = [k / sum(kernel) for k in kernel]
    blurred = [[sum(image[r][c - kernel_size//2 + i][k] * kernel[i] for i in range(kernel_size)
                  if 0 <= c - kernel_size//2 + i < len(image[0])) for c in range(len(image[0]))]
               for r in range(len(image))]
    blurred = [[sum(blurred[r - kernel_size//2 + i][c] * kernel[i] for i in range(kernel_size)
                  if 0 <= r - kernel_size//2 + i < len(blurred)) for c in range(len(blurred[0]))]
               for r in range(len(blurred))]
    return blurred

def sum_2d_arrays(arrays):
    if not arrays: return []
    result = [[0.0] * len(arrays[0][0]) for _ in range(len(arrays[0]))]
    for arr in arrays:
        for r in range(len(arr)):
            for c in range(len(arr[0])):
                for k in range(len(arr[0][0])):
                    result[r][c][k] += arr[r][c][k]
    return result

def add_2d_arrays(a, b):
    return [[[a[r][c][k] + b[r][c][k] for k in range(len(a[0][0]))] for c in range(len(a[0]))]
            for r in range(len(a))]
```

## Subtopics

### Stretched Bloom Filter
A post-processing filter variant that stretches the bloom effect, likely along screen axes or motion vectors [S2]. Introduced in version 0.99.1 of MagicaVoxel [S2].

## Operating characteristics
*   **Performance:** The effect calculates bloom when rendering settings change and uses the same sample count as the top-level render, which can impact performance [S2]. Adjusting the bloom weight via a slider does not restart the rendering pipeline, allowing for real-time feedback [S2].
*   **Limitations:** Disabled in Photo Mode, even at resolutions up to 12000x12000 [S2]. May exhibit dark points or artifacts if not implemented correctly [S2].

## Background
The specific implementation described here is found in tools like MagicaVoxel and photon-engine [S2][S3, unofficial]. The effect is often combined with other post-processing techniques such as vignetting and tone mapping [S1, unofficial][S3, unofficial].

## Sources
[S1] Milestone 13: MagicaVoxel look (.vox, DDA voxel grid, sun/sky, bloom, style voxel), https://github.com/adriendjn/mypbr/pull/10, fetched 2026-10-25 (unofficial)
[S2] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
[S3] Add volumetric rendering, advanced materials, and imager effects, https://github.com/MihrimatriX/photon-engine/pull/3, fetched 2026-10-28 (unofficial)
