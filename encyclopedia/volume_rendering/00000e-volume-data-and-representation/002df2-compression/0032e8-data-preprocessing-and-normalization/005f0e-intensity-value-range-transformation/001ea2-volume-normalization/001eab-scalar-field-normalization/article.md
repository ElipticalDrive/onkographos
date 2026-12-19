# Scalar Field Normalization

Also called: Data Normalization, Global Min-Max Scaling, Min-Max Normalization, Scalar Field Normalization for Color Mapping, Scaling to 0-1

## Overview
Scalar Field Normalization maps raw voxel intensities from an arbitrary input range $[V_{min}, V_{max}]$ to a standardized output range, typically $[0, 1]$ or $[a, b]$, using a linear transformation based on global extrema [S2, S8, unofficial]. It solves the problem of incompatible data types and dynamic ranges for downstream processing, such as display, MIP calculations, or universal thresholding for object distinction [S2, S8, unofficial].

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
3.  **Handle Degeneracy:** If $V_{max} == V_{min}$, the denominator is zero. In this case, return a volume of zeros to avoid division by zero [S3, unofficial].
4.  **Normalize:** For each voxel value $V_{raw}$, compute the normalized value $V_{norm}$ using the defined formula.
5.  **Store:** Write the normalized float back into the output buffer [S2, unofficial].

**Formulas:**
$$ V_{norm} = a + \frac{(b - a)(V_{raw} - V_{min})}{V_{max} - V_{min}} $$
For the standard $[0, 1]$ range ($a=0, b=1$):
$$ V_{norm} = \frac{V_{raw} - V_{min}}{V_{max} - V_{min}} $$
Where $V_{raw}$ is the raw voxel value, $V_{min}$ is the global minimum in the volume, $V_{max}$ is the global maximum in the volume, $a$ is the lowest normalized value, and $b$ is the highest normalized value [S2, S8, unofficial].

**Parameters:**
*   $V_{min}$: The global minimum value in the input volume [S2, S6, unofficial].
*   $V_{max}$: The global maximum value in the input volume [S2, S6, unofficial].
*   $a$: The lowest normalized value (typical value: 0) [S8, unofficial].
*   $b$: The highest normalized value (typical value: 1) [S8, unofficial].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If all voxels have the same value, $V_{max} - V_{min} = 0$. The algorithm must check for this and return a constant array (e.g., zeros) [S3, unofficial].
*   **Precision:** Input data should be cast to `float32` before normalization to ensure accurate division [S3, unofficial].
*   **Coordinate Bounds:** If sampling from a padded volume, coordinates outside the dataset bounds should return 0 or a default value [S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scalar_field_normalization(volume: list[list[list[float]]], a: float = 0.0, b: float = 1.0) -> list[list[list[float]]]:
    """
    Normalizes a 3D volume tensor to the range [a, b] using global min-max scaling.
    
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
    
    # Iterate over all voxels to find extrema
    for z in range(len(volume)):
        for y in range(len(volume[0])):
            for x in range(len(volume[0][0])):
                val = volume[z][y][x]
                if val < min_val:
                    min_val = val
                if val > max_val:
                    max_val = val
                    
    # Step 2: Handle degeneracy (constant volume or empty)
    if max_val == min_val:
        # Return zeros to avoid division by zero [S3, unofficial]
        height = len(volume)
        width = len(volume[0])
        depth = len(volume[0][0])
        return [[[0.0 for _ in range(depth)] for _ in range(width)] for _ in range(height)]
    
    # Step 3: Compute range
    range_val = max_val - min_val
    
    # Step 4: Normalize each voxel
    normalized_volume = [[[0.0 for _ in range(len(volume[0][0]))] for _ in range(len(volume[0]))] for _ in range(len(volume))]
    
    for z in range(len(volume)):
        for y in range(len(volume[0])):
            for x in range(len(volume[0][0])):
                raw_val = volume[z][y][x]
                # Formula: a + (b - a) * (raw - min) / (max - min) [S8, unofficial]
                norm_val = a + (b - a) * (raw_val - min_val) / range_val
                normalized_volume[z][y][x] = norm_val
                    
    return normalized_volume
```

## Subtopics

### [Scaling](2287-scaling.md)
Scaling transforms scalar field data by applying an additive shift followed by a multiplicative scale factor, optionally casting the result to a different data type. It solves the problem of mapping raw intensity or coordinate values into a specific range or distribution required for downstream processing, such as normalization, optimization stability, or precision preservation in single-precision rendering. Unlike [Percentile-based Normalization](5158-percentile-based-normalization.md), which uses robust statistical bounds to handle outliers, Scaling relies on global constants or simple statistical moments (mean, RMS). It differs from [Power Transformation](2346-power-transformation.md) by applying a linear transformation rather than a non-linear curve [G].

### [Percentile-based Normalization](5158-percentile-based-normalization.md)
Percentile-based Normalization scales scalar field data to a target range (typically [0, 1] or [0, 255]) by using robust statistical bounds (percentiles) rather than absolute global extrema. This method solves the problem of outlier-driven contrast loss, where a few extreme values compress the dynamic range of the majority of the data. It differs from [Scaling](2287-scaling.md) and [Scalar Field Normalization](1842-scalar-field-normalization.md) by ignoring the absolute minimum and maximum in favor of percentile thresholds.

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the total number of voxels, as it requires two passes: one to find min/max and one to normalize [S2, S6, unofficial].
*   **Memory Complexity:** $O(N)$ for storing the output volume [S2, unofficial]. If done in-place, $O(1)$ auxiliary space is needed beyond the input/output buffers [G].
*   **Strengths:** Simple to implement; preserves the full dynamic range of the data; enables universal thresholding (e.g., 0.5) for object distinction [S8, unofficial]; required for display and MIP calculations [S2, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to Use:** When the full physical range of the data is important; when downstream algorithms require a specific range (e.g., [0, 1]) for color mapping or thresholding [S2, S8, unofficial].
*   **When Not to Use:** When the data contains significant outliers that obscure the details of the majority of the data; in such cases, [Percentile-based Normalization](5158-percentile-based-normalization.md) is preferred [G].

## Background
Scalar Field Normalization is a fundamental preprocessing step in volume rendering and scientific visualization [G]. It was used in early volume rendering systems to map raw CT scan data (e.g., short integer voxel values) to floating-point values for display and MIP calculations [S2, unofficial]. It is also used in surface rendering techniques like TWEENER and GRIZ to map field variables (pressure, effective stress, vorticity) onto surface color, requiring global min/max over spatial and temporal domains [S7, unofficial]. The method is cited in the context of segmentation-assisted object distinction, where normalization allows a universal threshold (0.5) to distinguish objects by reassigning voxels above and below the threshold [S8, unofficial].

## Sources
[S1] mversiotech/volume-rendering-demo, https://github.com/mversiotech/volume-rendering-demo, fetched 2026-10-26 (unofficial)
[S2] dishitayadav/Visual-Computing-Project, https://github.com/dishitayadav/Visual-Computing-Project, fetched 2026-10-26 (unofficial)
[S3] wskingdom/DGR, https://github.com/wskingdom/DGR, fetched 2026-10-26 (unofficial)
[S4] imanfs/inverse-problems-CT-scans - GitHub, https://github.com/imanfs/inverse-problems-CT-scans, fetched 2026-10-27 (unofficial)
[S5] Torbenhjl/Marching-Tetrahedra-on-CT-headscan, https://github.com/Torbenhjl/Marching-Tetrahedra-on-CT-headscan, fetched 2026-10-27 (unofficial)
[S6] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
[S7] Visualization methods for high-resolution, transient, 3-D, finite element situations, https://digital.library.unt.edu/ark:/67531/metadc686501/?q=tensor field visualization volume, fetched 2026-10-29 (unofficial)
[S8] Segmentation Assisted Object Distinction for Direct Volume Rendering, https://doi.org/10.22044/jadm.2019.7207.1854, fetched 2026-10-29 (unofficial)
