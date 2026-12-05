# Raw Image Preprocessing Pipeline

Also called: DNG processing, RawNeRF preprocessing

## Overview
This pipeline converts raw camera sensor data into normalized, color-corrected images suitable for training neural radiance fields (NeRF) or 3D Gaussian Splatting [S1]. It solves the problem of inconsistent exposure, color balance, and sensor noise in raw inputs by applying a standardized sequence of demosaicking, white balancing, and tonemapping [S1]. It differs from sibling pipelines by focusing on the low-level sensor signal conversion rather than high-level segmentation, partitioning, or video-specific extraction [G].

## How it works
**Inputs:** Raw image data (CFA pattern), EXIF metadata (WhiteLevel, BlackLevel, AsShotNeutral, ColorMatrix2, ShutterSpeed) [S1].
**Outputs:** Normalized RGB image tensor with values in $[0, 1]$ [S1].

**Data Structures:**
- `z`: Input raw pixel values (integer or float) [S1].
- `w`: WhiteLevel (EXIF field) [S1].
- `b`: BlackLevel (EXIF field) [S1].
- `gwb`: AsShotNeutral vector (3 elements) [S1].
- `C_ccm`: ColorMatrix2 (3x3 matrix) [S1].
- `p`: Percentile for exposure adjustment (default 97) [S1].

**Steps:**

1.  **Normalization to Sensor Range:**
    Subtract black level and normalize by white level [S1].
    $$ z \leftarrow \frac{z - b}{w - b} $$
    This preserves values below zero if the sensor allows negative raw values relative to black [S1].

2.  **Demosaicking:**
    Apply bilinear demosaicking to convert the CFA pattern to full RGB [S1]. This step is applied "when necessary," implying it may be skipped if the input is already full RGB or if a different demosaicking method is preferred for specific sensors [S1].

3.  **White Balance:**
    Apply elementwise gains from the `AsShotNeutral` vector [S1].
    $$ z \leftarrow \frac{z}{gwb} $$
    Here, division is elementwise across the R, G, B channels [S1].

4.  **Color Correction:**
    Apply the combined color correction matrix (Camera RGB to canonical XYZ, then XYZ to sRGB) defined in `ColorMatrix2` [S1].
    $$ z \leftarrow C_{ccm} \cdot z $$
    The matrix $C_{ccm}$ is an XYZ-to-camera-RGB transform under the D65 illuminant [S1].

5.  **Exposure Adjustment:**
    Adjust exposure so that the $p$-th percentile of the image brightness equals 1 [S1]. This effectively scales the image to utilize the dynamic range [S1].
    $$ z \leftarrow \frac{z}{\text{percentile}(z, p)} $$
    Default $p = 97$ [S1].

6.  **Clipping:**
    Clip values to the valid range [S1].
    $$ z \leftarrow \text{clip}(z, 0, 1) $$
    This ensures no values exceed the displayable range before tonemapping [S1].

7.  **Tonemapping (sRGB Gamma):**
    Apply the sRGB gamma curve to each color channel [S1].
    $$ z \leftarrow \gamma_{sRGB}(z) $$
    This maps the linear light values to the non-linear sRGB space [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_raw_image(raw_z, exif_metadata):
    # Extract EXIF values
    w = exif_metadata['WhiteLevel']
    b = exif_metadata['BlackLevel']
    gwb = exif_metadata['AsShotNeutral']  # Vector [gr, gg, gb]
    C_ccm = exif_metadata['ColorMatrix2']  # 3x3 Matrix
    p = 97  # Default percentile

    # Step 1: Normalize to sensor range
    z = [(x - b) / (w - b) for x in raw_z]

    # Step 2: Demosaicking (if input is CFA)
    # Standard bilinear demosaicking algorithm [G]
    z = bilinear_demosaick(z)

    # Step 3: White Balance (elementwise division)
    z = [c / gwb[i % 3] for i, c in enumerate(z)]

    # Step 4: Color Correction (matrix-vector multiplication per pixel)
    z = [C_ccm @ z[i:i+3] for i in range(0, len(z), 3)]

    # Step 5: Exposure Adjustment
    brightness = [sum(z[i:i+3]) / 3.0 for i in range(0, len(z), 3)]
    sorted_b = sorted(brightness)
    k = (len(sorted_b) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(sorted_b) - 1)
    threshold = sorted_b[f] + (k - f) * (sorted_b[c] - sorted_b[f])
    if threshold > 0:
        z = [x / threshold for x in z]

    # Step 6: Clip to [0, 1]
    z = [max(0.0, min(1.0, x)) for x in z]

    # Step 7: sRGB Gamma
    z = [apply_srgb_gamma(x) for x in z]

    return z

def bilinear_demosaick(cfa):
    # Standard bilinear demosaicking algorithm [G]
    pass

def apply_srgb_gamma(x):
    if x > 0.0031308:
        return 1.055 * (x ** (1.0 / 2.4)) - 0.055
    return 12.92 * x
```

**Edge Cases:**
Not given in the sources.

## Subtopics

### Aria Synthetic Environments Preprocessing
This variant prepares fisheye images and depths for 3D Gaussian Splatting (3DGS) optimization in the Aria Synthetic Environments dataset [S2]. It differs from the standard pipeline by handling fisheye distortion and multi-sensor depth fusion [S2]. Steps include: undistorting fisheye images and depth frames, applying a devignetting mask for brightness correction, and fusing sensor depths to generate point clouds for 3DGS initialization [S2].

## Operating characteristics
Not given in the sources.

## Background
Originated in the "NeRF in the Dark" paper by Gharbi et al. (CVPR 2022), this pipeline was designed to enable high dynamic range view synthesis from noisy raw images [S1]. It builds on standard DNG processing specifications (Adobe DNG 1.4.0.0) and integrates exposure control tailored for neural rendering training stability [S1].

## Sources
[S1] NeRF in the Dark: High Dynamic Range View Synthesis from Noisy Raw Images, https://doi.org/10.1109/cvpr52688.2022.01571, fetched 2026-10-26
[S2] SceneSplat++: A Large Dataset and Comprehensive Benchmark for Language Gaussian Splatting, https://zenodo.org/records/19113098, fetched 2026-10-26
