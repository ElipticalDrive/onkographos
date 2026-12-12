# DICOM Rescale (HU Conversion)
Also called: Gray Value Calibration, Intensity Rescaling, Pixel Value Rescaling, RescaleIntercept, RescaleSlope

## Overview
DICOM Rescale converts raw DICOM pixel values to standardized physical units, typically Hounsfield Units (HU), using slope and intercept parameters stored in the image header [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A volume tensor $V$ of raw pixel values, and two scalar parameters from the DICOM header: `RescaleSlope` ($m$) and `RescaleIntercept` ($b$) [S1, unofficial].
- Output: A volume tensor $V'$ where each voxel $v'_{i}$ is the physical value in HU [S1, unofficial].

**Data Structures:**
- `RescaleSlope` (short): DICOM tag (0x0028,0x1053) [S1, unofficial].
- `RescaleIntercept` (short): DICOM tag (0x0028,0x1052) [S1, unofficial].
- Typical values: $m=1$, $b=0$ [S1, unofficial].

**Steps:**
1. Retrieve `RescaleSlope` ($m$) and `RescaleIntercept` ($b$) from the DICOM header [S1, unofficial].
2. Validate that the input data pointer is not null [S1, unofficial].
3. For each voxel $v$ in the volume: compute the physical value $v' = (v + b) \times m$ [S1, unofficial].
4. Store $v'$ in the output volume [S1, unofficial].

**Formula:**
$$ v' = (v + b) \times m $$
Where:
- $v$ is the raw pixel value.
- $b$ is `RescaleIntercept`.
- $m$ is `RescaleSlope`.
- $v'$ is the resulting HU value [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rescale_hu(p_data: list[int], n_size: int, n_intercept: int, n_slope: int) -> list[float]:
    """
    Converts raw DICOM pixel values to Hounsfield Units.
    
    Args:
        p_data: List of raw pixel values (short integers).
        n_size: Number of voxels.
        n_intercept: RescaleIntercept (DICOM tag 0x0028,0x1052).
        n_slope: RescaleSlope (DICOM tag 0x0028,0x1053).
        
    Returns:
        List of float values in HU.
    """
    if p_data is None:
        return []
        
    result = [0.0] * n_size
    for i in range(n_size):
        result[i] = (p_data[i] + n_intercept) * n_slope
        
    return result
```

**Edge Cases and Pitfalls:**
- A null pointer check is required before processing; if the data pointer is null, the function returns immediately without modifying data [S1, unofficial].

## Subtopics

### DICOM Preprocessing
This variant sorts DICOM slices by `ImagePositionPatient` Z-coordinate, converts HU using per-slice `RescaleSlope` and `RescaleIntercept` DICOM tags, clips HU values to $[-1000, 400]$, and normalizes to $[0, 1]$ using $v_{\text{norm}} = (HU - (-1000)) / (400 - (-1000))$ [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method originates from the DICOM standard, which defines Rescale Slope and Intercept tags to map stored pixel values to physical units [S1, unofficial].

## Sources
[S1] TechCloud-x/IGS, https://github.com/TechCloud-x/IGS, fetched 2026-10-26 (unofficial)
[S2] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
