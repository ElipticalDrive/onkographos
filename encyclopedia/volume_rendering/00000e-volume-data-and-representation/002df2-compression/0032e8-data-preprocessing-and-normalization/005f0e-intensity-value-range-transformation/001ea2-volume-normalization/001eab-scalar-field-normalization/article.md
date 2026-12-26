# Scalar Field Normalization

Also called: Data Normalization, Global Min-Max Scaling, Min-Max Normalization, Scalar Field Normalization for Color Mapping, Scaling to 0-1

## Overview
Scalar Field Normalization maps raw voxel intensities from an arbitrary input range to a standardized output range, typically $[0, 1]$ or $[a, b]$, using a linear transformation based on global extrema [S2, S8, unofficial]. It solves the problem of incompatible data types and dynamic ranges for downstream processing, such as display, MIP calculations, or universal thresholding for object distinction [S2, S8, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume tensor $V$ of raw scalar values (e.g., `short`, `int`, or `float`) with dimensions $W \times H \times D$ [S2, S8, unofficial].
*   **Output:** A volume tensor $V_{norm}$ of floating-point values (typically `float32`) in the range $[0, 1]$ (or $[a, b]$) [S2, S3, unofficial].

**Data Structures:**
*   The input volume is stored as a contiguous array or 3D grid [S2, S6, unofficial].
*   The output volume is stored in the same layout but with floating-point precision [S2, S3, unofficial].

**Steps:**
1.  **Cast to Float:** Convert the input volume data to a floating-point type (e.g., `float32`) to prevent precision loss during division [S2, S3, S4, unofficial].
2.  **Compute Extrema:** Iterate over all voxels in the volume to find the global minimum ($V_{min}$) and maximum ($V_{max}$) values [S2, S6, unofficial].
3.  **Handle Degeneracy:** If $V_{max} == V_{min}$, the denominator is zero, so return a volume of zeros to avoid division by zero [S3, unofficial].
4.  **Normalize:** For each voxel value $V_{raw}$, compute the normalized value $V_{norm}$ using the defined formula [S2, S8, unofficial].
5.  **Clamp:** Clamp the result to $[0, 1]$ to handle potential precision errors or out-of-bounds sampling [S2, S5, unofficial].
6.  **Store:** Write the normalized float back into the output buffer [S2, unofficial].

**Formulas:**
$$ V_{norm} = a + \frac{(b - a)(V_{raw} - V_{min})}{V_{max} - V_{min}} $$
For the standard $[0, 1]$ range ($a=0, b=1$):
$$ V_{norm} = \frac{V_{raw} - V_{min}}{V_{max} - V_{min}} $$
Where $V_{raw}$ is the raw voxel value [S2, S8, unofficial]. $V_{min}$ and $V_{max}$ are the minimum and maximum values in the volume [S2, S8, unofficial]. $a$ and $b$ are the lowest and highest normalized values, typically $0$ and $1$ [S8, unofficial].

**Parameters:**
*   $V_{min}$: The global minimum value in the input volume [S2, S6, unofficial].
*   $V_{max}$: The global maximum value in the input volume [S2, S6, unofficial].
*   $a$: The lowest normalized value (typical value: 0) [S8, unofficial].
*   $b$: The highest normalized value (typical value: 1) [S8, unofficial].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If all voxels have the same value, $V_{max} - V_{min} = 0$, so the algorithm must check for this and return a constant array (e.g., zeros) [S3, unofficial].
*   **Precision:** Input data should be cast to `float32` before normalization to ensure accurate division [S3, unofficial].
*   **Coordinate Bounds:** If sampling from a padded volume, coordinates outside the dataset bounds should return 0 or a default value [S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scalar_field_normalization(volume: list, a: float = 0.0, b: float = 1.0) -> list:
    """
    Normalizes a 3D volume tensor to the range [a, b] using global min-max scaling.
    Assumes input is already cast to float32 [S2, S3, unofficial].
    
    Args:
        volume: 3D list of raw scalar values.
        a: Lower bound of output range.
        b: Upper bound of output range.
        
    Returns:
        3D list of normalized float values.
    """
    # Step 1: Find global min and max
    min_val = float('inf')
    max_val = float('-inf')
    
    # Iterate over all voxels to find extrema [S2, S6, unofficial]
    for z in range(len(volume)):
        for y in range(len(volume[0])):
            for x in range(len(volume[0][0])):
                val = float(volume[z][y][x])
                if val < min_val:
                    min_val = val
                if val > max_val:
                    max_val = val
                    
    # Step 2: Handle degeneracy (constant volume or empty) [S3, unofficial]
    if max_val == min_val:
        height = len(volume)
        width = len(volume[0])
        depth = len(volume[0][0])
        return [[[0.0 for _ in range(depth)] for _ in range(width)] for _ in range(height)]
    
    # Step 3: Compute range
    range_val = max_val - min_val
    
    # Step 4: Normalize each voxel [S2, S8, unofficial]
    normalized_volume = [[[0.0 for _ in range(len(volume[0][0]))] for _ in range(len(volume[0]))] for _ in range(len(volume))]
    
    for z in range(len(volume)):
        for y in range(len(volume[0])):
            for x in range(len(volume[0][0])):
                raw_val = float(volume[z][y][x])
                norm_val = a + (b - a) * (raw_val - min_val) / range_val
                # Step 5: Clamp to [0, 1] as required for display and MIP [S2, S5, unofficial]
                norm_val = max(0.0, min(1.0, norm_val))
                normalized_volume[z][y][x] = norm_val
                    
    return normalized_volume
```

## Subtopics

### [Scaling](2287-scaling.md)
Scaling applies a linear transformation to scalar field data by shifting values with an additive constant and scaling them by a multiplicative factor, optionally casting the result to a different data type. It differs from [Percentile-based Normalization](5158-percentile-based-normalization.md) by relying on global constants or simple moment-based statistics rather than robust statistical bounds, making it computationally cheaper but sensitive to extreme values [G]. Choose it when computational speed is prioritized and the data lacks severe outliers.

### [Percentile-based Normalization](5158-percentile-based-normalization.md)
Percentile-based Normalization scales scalar field data to a target range (typically $[0, 1]$ or $[0, 255]$) by using robust statistical bounds (percentiles) rather than absolute global extrema. It differs from [Scaling](2287-scaling.md) and [Scalar Field Normalization](1842-scalar-field-normalization.md) by ignoring the absolute minimum and maximum in favor of percentile thresholds. Choose it when the data contains significant outliers that would otherwise compress the dynamic range of the majority of the data.

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the total number of voxels, as it requires two passes: one to find min/max and one to normalize [S2, S6, unofficial].
*   **Memory Complexity:** $O(N)$ for storing the output volume [S2, unofficial]. If done in-place, $O(1)$ auxiliary space is needed beyond the input/output buffers [G].
*   **Measured Performance and Scaling:** Not given in the sources [G].
*   **Strengths:** Enables universal thresholding (e.g., 0.5) for object distinction [S8, unofficial]; required for display and MIP calculations [S2, unofficial].
*   **Limitations:** Not given in the sources [G].
*   **When to Use:** When downstream algorithms require a specific range for color mapping or thresholding [S2, S8, unofficial].
*   **When Not to Use:** When the data contains significant outliers that obscure the details of the majority of the data; in such cases, [Percentile-based Normalization](5158-percentile-based-normalization.md) is preferred [G].

## Background
Scalar Field Normalization is a fundamental preprocessing step in volume rendering and scientific visualization [G]. It was used in early volume rendering systems to map raw CT scan data (e.g., short integer voxel values) to floating-point values for display and MIP calculations [S2, unofficial]. It is also used in surface rendering techniques like TWEENER and GRIZ to map field variables (pressure, effective stress, vorticity) onto surface color, requiring global min/max over spatial and temporal domains [S7, unofficial]. The method is cited in the context of segmentation-assisted object distinction, where normalization allows a universal threshold (0.5) to distinguish objects by reassigning voxels above and below the threshold [S8, unofficial]. Origin (who, when, which paper) is not given in the sources [G].

## Sources
[S1] mversiotech/volume-rendering-demo, https://github.com/mversiotech/volume-rendering-demo, fetched 2026-10-26 (unofficial)
[S2] dishitayadav/Visual-Computing-Project, https://github.com/dishitayadav/Visual-Computing-Project, fetched 2026-10-26 (unofficial)
[S3] wskingdom/DGR, https://github.com/wskingdom/DGR, fetched 2026-10-26 (unofficial)
[S4] imanfs/inverse-problems-CT-scans - GitHub, https://github.com/imanfs/inverse-problems-CT-scans, fetched 2026-10-27 (unofficial)
[S5] Torbenhjl/Marching-Tetrahedra-on-CT-headscan, https://github.com/Torbenhjl/Marching-Tetrahedra-on-CT-headscan, fetched 2026-10-27 (unofficial)
[S6] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
[S7] Visualization methods for high-resolution, transient, 3-D, finite element situations, https://digital.library.unt.edu/ark:/67531/metadc686501/?q=tensor field visualization volume, fetched 2026-10-29 (unofficial)
[S8] Segmentation Assisted Object Distinction for Direct Volume Rendering, https://doi.org/10.22044/jadm.2019.7207.1854, fetched 2026-10-29 (unofficial)
