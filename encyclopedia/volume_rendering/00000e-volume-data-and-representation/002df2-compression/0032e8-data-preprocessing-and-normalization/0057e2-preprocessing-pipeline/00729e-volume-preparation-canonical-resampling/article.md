# Volume Preparation & Canonical Resampling

Also called: DICOM to NIfTI conversion pipeline, NIfTI cache preparation

## Overview
This method converts a source volume to a canonical NIfTI format, downsamples it to a maximum dimension of 320 per axis, computes a display range via percentiles, and saves the result to an immutable cache [S1, unofficial]. It focuses on geometric normalization and display-range calculation, differing from sibling pipelines that handle segmentation, partitioning, or video extraction [S1, unofficial].

## How it works
**Inputs:** A source 3D volume [S1, unofficial].
**Outputs:** A canonical NIfTI file and display range parameters [S1, unofficial].

**Data Structures:**
The output is a NIfTI-1 or NIfTI-2 object containing:
- `data`: 3D array of `float32` values [S1, unofficial].
- `affine`: 4x4 transformation matrix mapping voxel indices to world coordinates [S1, unofficial].
- `display_range`: Tuple `(lo, hi)` of `float32` values [S1, unofficial].

**Steps:**

1.  **Load and Validate:**
    Load the source volume. Validate that the volume is 3-dimensional, the minimum dimension size is at least 2, and the total number of voxels does not exceed $512^3 \times 2$ [S1, unofficial].

2.  **Canonical Orientation:**
    Convert the volume to the closest canonical orientation using `nibabel.as_closest_canonical` [S1, unofficial].

3.  **Downsampling:**
    Downsample the volume to a target dimension where no axis exceeds `max_dimension` (320), preserving voxel-center geometry and physical field of view [S1, unofficial]. Let $S$ be the current shape $(D, H, W)$ and $T$ be the target shape $(D', H', W')$. For each axis $i \in \{0, 1, 2\}$, if $S_i > 320$, set $T_i = 320$; otherwise, $T_i = S_i$. Compute the scaling ratio for each axis as $r_i = (S_i - 1) / (T_i - 1)$. Update the affine scaling matrix by modifying `affine[:3, :3]` accordingly, and resample the data with linear interpolation (`order=1`) [S1, unofficial].

4.  **Data Cleaning and Display Range Calculation:**
    Convert the resampled data to `float32` and replace any `NaN` values with `0` [S1, unofficial]. Sample the data to compute percentiles efficiently by determining a stride: $\text{stride} = \max(1, \lfloor \text{total\_voxels} / 500,000 \rfloor)$. Extract samples at this stride and filter for positive values only. If the number of positive samples is less than 100, fall back to using the full dataset for percentile calculation [S1, unofficial]. Compute the 0.5th percentile ($p_{low}$) and 99.5th percentile ($p_{high}$) of the selected values [S1, unofficial]. If $p_{high} \le p_{low}$, set $p_{high} = p_{low} + 1$ to ensure a valid display range [S1, unofficial]. Store $(p_{low}, p_{high})$ as the display range [S1, unofficial].

5.  **Save:**
    Save the processed volume and metadata to an immutable cache file in NIfTI format [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates

def prepare_volume(source_data, source_affine, max_dimension=320, max_voxels=512**3 * 2,
                   percentile_low=0.5, percentile_high=99.5, resample_order=1):
    # 1. Validate
    if source_data.ndim != 3:
        raise ValueError("Volume must be 3D")
    if min(source_data.shape) < 2:
        raise ValueError("Minimum dimension must be >= 2")
    if source_data.size > max_voxels:
        raise ValueError(f"Total voxels {source_data.size} exceeds limit {max_voxels}")

    # 2. Canonical Orientation
    img = nib.Nifti1Image(source_data, source_affine)
    canonical_img = nib.as_closest_canonical(img)
    canonical_data = canonical_img.get_fdata()
    canonical_affine = canonical_img.affine

    # 3. Downsample
    shape = canonical_data.shape
    target_shape = []
    ratios = []
    for i, dim in enumerate(shape):
        target_dim = max_dimension if dim > max_dimension else dim
        target_shape.append(target_dim)
        ratios.append((dim - 1) / (target_dim - 1) if target_dim > 1 else 1.0)
    target_shape = tuple(target_shape)

    # Map coordinates from target grid to canonical grid
    target_coords = np.mgrid[0:target_shape[0], 0:target_shape[1], 0:target_shape[2]]
    target_coords = target_coords.reshape(3, -1).T
    mapped_coords = np.column_stack([
        target_coords[:, 0] * ratios[0],
        target_coords[:, 1] * ratios[1],
        target_coords[:, 2] * ratios[2]
    ])
    coords = mapped_coords.T
    coords[0] = np.clip(coords[0], 0, shape[0] - 1)
    coords[1] = np.clip(coords[1], 0, shape[1] - 1)
    coords[2] = np.clip(coords[2], 0, shape[2] - 1)

    resampled_data = map_coordinates(canonical_data, coords, order=resample_order, mode='nearest')
    resampled_data = resampled_data.reshape(target_shape)

    # Update affine scaling matrix
    new_affine = canonical_affine.copy()
    for i in range(3):
        new_affine[:3, i] *= ratios[i]

    # 4. Data Cleaning and Display Range
    data_float = resampled_data.astype(np.float32)
    data_float[np.isnan(data_float)] = 0.0

    total_voxels = data_float.size
    stride = max(1, total_voxels // 500000)
    flat_data = data_float.flatten()[::stride]
    positive_values = flat_data[flat_data > 0]

    if positive_values.size < 100:
        samples = data_float
    else:
        samples = positive_values

    lo, hi = np.percentile(samples, [percentile_low, percentile_high])
    if hi <= lo:
        hi = lo + 1.0

    # 5. Save
    new_img = nib.Nifti1Image(data_float, new_affine)
    return new_img, (lo, hi)
```

**Parameters:**
- `max_dimension`: 320. Maximum allowed dimension per axis after downsampling [S1, unofficial].
- `max_voxels`: $512^3 \times 2$. Hard limit on total voxel count for input validation [S1, unofficial].
- `percentile_low`: 0.5. Lower bound for display range calculation [S1, unofficial].
- `percentile_high`: 99.5. Upper bound for display range calculation [S1, unofficial].
- `resample_order`: 1. Linear interpolation order for downsampling [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Affine Misalignment:** Downsampling without adjusting the affine scaling matrix causes spatial misalignment. This is handled by computing the ratio based on $(S_i - 1) / (T_i - 1)$ and updating the affine matrix accordingly [S1, unofficial].
- **Display Range Failure:** Volumes with no positive values or flat distributions may result in invalid display ranges (e.g., $hi \le lo$). This is handled by falling back to the full sample if positive values are fewer than 100, and enforcing $hi = lo + 1$ if percentiles are equal [S1, unofficial].

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Performance:** Optimized for speed by sampling data for percentile calculation rather than sorting the entire volume. The hard limit on input voxels ($512^3 \times 2$) prevents excessive memory usage on very large inputs [S1, unofficial].
**Strengths:** Not given in the sources.
**Limitations:** Not given in the sources.

## Background
**Origin:** Not given in the sources.
**History and Development:** Not given in the sources.
**Usage:** Not given in the sources.

## Sources
[S1] lev1nson/OpenMRI, https://github.com/lev1nson/OpenMRI, fetched 2026-10-26 (unofficial)
