# DICOM Rescale (HU Conversion)
Also called: Gray Value Calibration, Intensity Rescaling, Pixel Value Rescaling, RescaleIntercept, RescaleSlope

## Overview
DICOM Rescale converts raw DICOM pixel values to standardized physical units, most commonly Hounsfield Units (HU), using slope and intercept parameters stored in the image header [S1, unofficial]. Unlike generic [Volume Normalization](1823-volume-normalization.md) which maps data to a statistical range, this method maps data to a fixed physical domain defined by the scanner calibration [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A volume tensor $V$ of raw pixel values (typically 16-bit signed integers), and two scalar parameters from the DICOM header: `RescaleSlope` ($m$) and `RescaleIntercept` ($b$) [S1, unofficial].
- Output: A volume tensor $V'$ where each voxel $v'$ is in physical units (HU) [S1, unofficial].

**Data Structures:**
- `RescaleSlope` ($m$): DICOM tag `(0x0028,0x1053)`. Type: `short` (16-bit signed integer). Typical value: $1$. Stored as `m_nRescaleSlope` [S1, unofficial].
- `RescaleIntercept` ($b$): DICOM tag `(0x0028,0x1052)`. Type: `short` (16-bit signed integer). Typical value: $0$. Stored as `m_nRescaleIntercept` [S1, unofficial].

**Steps:**
1. Retrieve `RescaleSlope` ($m$) and `RescaleIntercept` ($b$) from the DICOM metadata [S1, unofficial].
2. Validate that the input data pointer is not null [S1, unofficial].
3. For each voxel $v$ in the input volume:
   - Compute the physical value: $v' = (v + b) \times m$ [S1, unofficial].
   - Store $v'$ in the output volume [S1, unofficial].

**Formula:**
$$ v' = (v + b) \times m $$
Where:
- $v$ is the raw pixel value [S1, unofficial].
- $b$ is `RescaleIntercept` [S1, unofficial].
- $m$ is `RescaleSlope` [S1, unofficial].
- $v'$ is the resulting Hounsfield Unit value [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rescale_hu(p_data: list[int], n_size: int, n_intercept: int, n_slope: int) -> None:
    # Implementation matches the C++ reference in [S1, unofficial].
    if p_data is None or n_size == 0:
        return
    for i in range(n_size):
        p_data[i] = (p_data[i] + n_intercept) * n_slope
```

**Parameters:**
- `nIntercept` (short): DICOM tag (0x0028,0x1052). Typical value: $0$ [S1, unofficial].
- `nSlope` (short): DICOM tag (0x0028,0x1053). Typical value: $1$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Null Pointer:** If the input data pointer is NULL, the function must return immediately without modifying data [S1, unofficial].
- **Precision:** Not given in the sources. The provided reference implementation operates on `short` integers and performs integer arithmetic [S1, unofficial].

## Subtopics

### DICOM Preprocessing
A specific pipeline variant that follows HU conversion with sorting and normalization [S2, unofficial].
- **Steps:**
  1. Sort DICOM slices by `ImagePositionPatient` Z-coordinate [S2, unofficial].
  2. Convert HU using per-slice `RescaleSlope` and `RescaleIntercept` [S2, unofficial].
  3. Clip HU values to the range $[-1000, 400]$ [S2, unofficial].
  4. Normalize to $[0, 1]$ using the formula: $v_{norm} = \frac{HU - (-1000)}{400 - (-1000)}$ [S2, unofficial].
- **When to choose:** When preparing data for neural network training (e.g., TensoRF) where a fixed, normalized input range is required [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of voxels [S1, unofficial]. The operation is a simple element-wise arithmetic transformation [S1, unofficial].
- **Memory Complexity:** $O(N)$ if a new volume is allocated for the output; $O(1)$ auxiliary space if performed in-place [S1, unofficial].
- **Strengths:** Standardized physical units allow for consistent tissue classification across different scanners and studies [S1, unofficial].
- **Limitations:** Only applicable to DICOM data with valid rescale tags. Does not handle non-linear calibration curves (though most CT scanners use linear scaling) [S1, unofficial].

## Background
The method originates from the DICOM standard (Digital Imaging and Communications in Medicine), which defines tags `(0028,1052)` for Rescale Intercept and `(0028,1053)` for Rescale Slope [S1, unofficial]. It is a fundamental step in medical image preprocessing, ensuring that pixel values represent physical density (Hounsfield Units) rather than arbitrary scanner gain settings [S1, unofficial].

## Sources
[S1] TechCloud-x/IGS, https://github.com/TechCloud-x/IGS, fetched 2026-10-26 (unofficial)
[S2] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
