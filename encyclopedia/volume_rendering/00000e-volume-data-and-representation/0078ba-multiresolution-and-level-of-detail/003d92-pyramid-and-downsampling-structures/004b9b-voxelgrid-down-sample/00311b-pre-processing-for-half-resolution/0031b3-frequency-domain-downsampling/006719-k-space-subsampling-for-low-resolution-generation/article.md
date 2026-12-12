# K-space subsampling for low-resolution generation

Also called: k-space cropping, low-resolution volume generation

## Overview
Generates a low-resolution volumetric representation from a high-resolution input by subsampling the central region of its Fourier transform (k-space) and reconstructing via inverse transform [S1, unofficial]. It differs from spatial downsampling by retaining only low-frequency components, serving as a frequency-domain alternative to spatial pooling [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: A 3D volumetric array `volume` of shape `(D, H, W)` [S1, unofficial].
- Output: A 3D array `reconstructed` normalized to the range `[-1, 1]` [S1, unofficial].

**Data Structures**
- `volume`: Input tensor/array [S1, unofficial].
- `k_space`: Complex-valued array resulting from the FFT [S1, unofficial].
- `selected_k_space`: Sub-array of `k_space` containing the central frequencies [S1, unofficial].
- `reconstructed_image`: Complex-valued array from the inverse FFT [S1, unofficial].
- `reconstructed`: Final output array [S1, unofficial].

**Parameters**
- `scale`: Integer downsampling factor (e.g., 2, 4, 8) that controls the size of the central k-space crop by dividing the base crop size [S1, unofficial].
- `central_fraction`: Float, default `0.5`, representing the fraction of the full k-space dimensions used to calculate the base crop size before dividing by `scale` [S1, unofficial].

**Steps**
1. **Compute FFT and Shift**: Apply the FFT and shift the zero-frequency component to the center [S1, unofficial].
   $$ k\_space = \text{fftshift}(\text{fftn}(volume)) $$
2. **Calculate Center Coordinates**: Determine the center indices of the k-space array [S1, unofficial].
   $$ center\_dep = \lfloor D / 2 \rfloor, \quad center\_row = \lfloor H / 2 \rfloor, \quad center\_col = \lfloor W / 2 \rfloor $$
3. **Determine Crop Sizes**: Calculate the base dimensions for the central crop using `central_fraction` [S1, unofficial].
   $$ central\_deps = \lfloor 0.5 \times D \rfloor, \quad central\_rows = \lfloor 0.5 \times H \rfloor, \quad central\_cols = \lfloor 0.5 \times W \rfloor $$
4. **Extract Central K-Space Region**: Slice the k-space array to retain only the low-frequency components using bounds defined by the center coordinates adjusted by the base crop size divided by `scale` [S1, unofficial].
   $$ start\_dep = center\_dep - \lfloor central\_deps / scale \rfloor, \quad end\_dep = center\_dep + \lfloor central\_deps / scale \rfloor $$
   Analogous bounds apply for rows and columns [S1, unofficial].
5. **Reconstruct via Inverse FFT**: Shift the zero-frequency component back and compute the inverse transform [S1, unofficial].
   $$ reconstructed\_image = \text{ifftn}(\text{fftshift}(selected\_k\_space)) $$
6. **Normalize**: Normalize the reconstructed volume to `[-1, 1]` [S1, unofficial].
   - Let $M = \max(|reconstructed\_image|)$ and $m = \min(|reconstructed\_image|)$ [S1, unofficial].
   - If $M \neq 0$ and $M \neq m$:
     $$ reconstructed = 2 \times \frac{|reconstructed\_image| - m}{M - m} - 1 $$
   - Else:
     $$ reconstructed = |reconstructed\_image| $$

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def k_space_subsampling(volume, scale=2, central_fraction=0.5):
    # 1. Compute FFT and shift
    k_space = np.fft.fftshift(np.fft.fftn(volume))
    
    # 2. Calculate center coordinates
    deps, rows, cols = k_space.shape
    center_dep = deps // 2
    center_row = rows // 2
    center_col = cols // 2
    
    # 3. Determine crop sizes
    central_deps = int(central_fraction * deps)
    central_rows = int(central_fraction * rows)
    central_cols = int(central_fraction * cols)
    
    # 4. Extract central k-space region
    dep_start = center_dep - central_deps // scale
    dep_end = center_dep + central_deps // scale
    row_start = center_row - central_rows // scale
    row_end = center_row + central_rows // scale
    col_start = center_col - central_cols // scale
    col_end = center_col + central_cols // scale
    
    selected_k_space = k_space[dep_start:dep_end, row_start:row_end, col_start:col_end]
    
    # 5. Reconstruct via inverse FFT
    reconstructed_image = np.fft.ifftn(np.fft.fftshift(selected_k_space))
    
    # 6. Normalize
    abs_image = np.abs(reconstructed_image)
    max_val = np.max(abs_image)
    min_val = np.min(abs_image)
    
    if max_val != 0 and max_val != min_val:
        reconstructed = 2 * (abs_image - min_val) / (max_val - min_val) - 1
    else:
        reconstructed = abs_image
        
    return reconstructed
```

**Edge Cases and Pitfalls**
- **Division by Zero**: If the maximum absolute value of the reconstructed image is 0, or if the maximum equals the minimum, normalization is skipped and the absolute values are returned directly to avoid division by zero [S1, unofficial].
- **Slice Boundaries**: Integer division (`//`) in slice bounds may result in slight asymmetries in the cropped region, especially for odd dimensions [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources. [S1, unofficial]
- **Memory Complexity**: Not given in the sources. [S1, unofficial]
- **Strengths and Limitations**: Not given in the sources. [S1, unofficial]
- **When to use**: Not given in the sources. [S1, unofficial]
- **When not to use**: Not given in the sources. [S1, unofficial]

## Background
Originates from the `EndtoEndCompression` repository [S1, unofficial]. It leverages the property that most signal energy in natural images and volumes is concentrated in the low-frequency components of the Fourier domain [S1, unofficial].

## Sources
[S1] asheibanifard/EndtoEndCompression, https://github.com/asheibanifard/EndtoEndCompression, fetched 2026-10-27 (unofficial)
