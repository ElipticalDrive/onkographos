# Volume Utility Functions

## Overview
Volume Utility Functions provide atomic operations for preparing, validating, and inspecting 3D volume data prior to rendering or compression [S1, S2, unofficial][S3][S4, S5, S6, unofficial]. They standardize tensor dimensions, normalize intensity scales for Hounsfield Units, and correct geometric inconsistencies [S1, unofficial]. Unlike [Preprocessing Pipeline](6733-preprocessing-pipeline.md) which orchestrates high-level workflows, these functions operate as independent primitives [G]. They differ from [Intensity/Value Range Transformation](17795-intensity-value-range-transformation.md) by implementing specific normalizations for medical imaging standards and voxel resampling rather than generic range mapping [G].

## How it works
The method comprises seven distinct utility functions. Each function takes specific inputs, performs deterministic transformations, and returns validated or normalized data structures.

### `make_nd`
Ensures a volume tensor has a specific number of dimensions by prepending singleton dimensions [S1, unofficial].
* **Inputs:** `t` (tensor or array), `n` (integer target dimension count).
* **Outputs:** `t_out` (tensor with `t_out.ndim == n`).
* **Steps:**
  1. Let `current_ndim = len(t.shape)`.
  2. If `n < current_ndim`, raise a `ValueError`.
  3. Calculate `num_prepend = n - current_ndim`.
  4. For `i` from `0` to `num_prepend - 1`, prepend a dimension of size `1` at axis `0`.
  5. Return `t`.
* **Edge cases:** Fails on `n < t.ndim`. Handles both NumPy and PyTorch tensor shapes identically [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def make_nd(t, n):
    """Prepends singleton dimensions to tensor t until it is n-dimensional."""
    current_ndim = len(t.shape)
    if n < current_ndim:
        raise ValueError(f"Target dimensions {n} is less than current dimensions {current_ndim}")
    num_prepend = n - current_ndim
    for _ in range(num_prepend):
        t = t.reshape((1,) + t.shape)
    return t
```

### `normalize_hounsfield`
Normalizes a volume containing Hounsfield Units (HU) to the range $[0, 1]$ [S1, unofficial].
* **Inputs:** `vol` (volume array), `dtype` (optional output type).
* **Outputs:** `vol_norm` (normalized volume in $[0, 1]$).
* **Steps:**
  1. Convert `vol` to `float32`.
  2. Divide all voxel values by `4095`.
     $$ v_{norm} = \frac{v}{4095} $$
  3. Clamp values to $[0, 1]$.
     $$ v_{final} = \max(0.0, \min(1.0, v_{norm})) $$
  4. If `dtype` is specified, cast `vol_final` to `dtype`.
  5. Return `vol_final`.
* **Edge cases:** Preserves input shape. Handles both NumPy arrays and PyTorch tensors [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clamp(x, a, b):
    return max(a, min(b, x))

def normalize_hounsfield(vol, dtype=None):
    """Normalizes volume by 4095 and clamps to [0, 1]."""
    vol = vol.astype('float32')
    vol_norm = vol / 4095.0
    vol_clamped = np.clip(vol_norm, 0.0, 1.0) # [G] Standard array clipping operation
    if dtype is not None:
        vol_clamped = vol_clamped.astype(dtype)
    return vol_clamped
```

### `normalize_voxel_scale`
Resamples a volume to a new shape based on a target voxel scale using trilinear interpolation [S1, unofficial].
* **Inputs:** `vol` (volume array), `vox_scl` (target voxel scale array of shape `[3]`).
* **Outputs:** `vol_resampled` (resampled volume).
* **Steps:**
  1. Determine `current_spacing` from volume metadata or assume unit spacing `[1.0, 1.0, 1.0]` [G].
  2. Calculate `new_shape` for each axis $i \in \{0, 1, 2\}$:
     $$ new\_dim_i = \lfloor vol.shape[i] \times \frac{current\_spacing_i}{vox\_scl_i} \rfloor $$
  3. Resample `vol` to `new_shape` using trilinear interpolation.
  4. Return `vol_resampled`.
* **Edge cases:** Requires accurate current spacing metadata; incorrect spacing causes geometric distortion [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def normalize_voxel_scale(vol, vox_scl, current_spacing=None):
    """Resamples volume to new shape based on voxel scale using trilinear interpolation."""
    if current_spacing is None:
        current_spacing = [1.0, 1.0, 1.0] # [G] Assumes unit spacing if metadata is missing
    new_shape = [int(vol.shape[i] * current_spacing[i] / vox_scl[i]) for i in range(3)]
    # [G] Standard trilinear resampling implementation omitted; maps vol to new_shape
    vol_resampled = resample_trilinear(vol, new_shape)
    return vol_resampled
```

### Region Normalization and Validation
Clamps region coordinates to valid chunk bounds and checks for empty regions [S2, unofficial].
* **Inputs:** `region` (tuple `[min_x, min_y, min_z, max_x, max_y, max_z]`), `height` (max Y dimension), `chunk_size` (max X/Z dimension), `first_index` (minimum valid index, typically `0`).
* **Outputs:** `clamped_region` (validated coordinates), `is_empty` (boolean).
* **Steps:**
  1. Extract `min_x, min_y, min_z, max_x, max_y, max_z` from `region`.
  2. Clamp minimums: `min_x = max(first_index, min_x)`, `min_z = max(first_index, min_z)`, `min_y = max(first_index, min_y)`.
  3. Clamp maximums: `max_x = min(chunk_size, max_x)`, `max_z = min(chunk_size, max_z)`, `max_y = min(height, max_y)`.
  4. Check emptiness: If `min_x >= max_x` OR `min_y >= max_y` OR `min_z >= max_z`, set `is_empty = True`.
  5. Return `(min_x, min_y, min_z, max_x, max_y, max_z), is_empty`.
* **Edge cases:** Handles out-of-bounds chunk requests by silently clamping to valid ranges [S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clamp_region(region, height, chunk_size, first_index=0):
    """Clamps region coordinates to valid chunk bounds and checks for empty regions."""
    min_x, min_y, min_z, max_x, max_y, max_z = region
    min_x = max(first_index, min_x)
    min_z = max(first_index, min_z)
    min_y = max(first_index, min_y)
    max_x = min(chunk_size, max_x)
    max_z = min(chunk_size, max_z)
    max_y = min(height, max_y)
    is_empty = (min_x >= max_x) or (min_y >= max_y) or (min_z >= max_z)
    return (min_x, min_y, min_z, max_x, max_y, max_z), is_empty
```

### Memory Alignment / Word Alignment
Rounds up a byte count to the nearest word size [S3].
* **Inputs:** `byteCount` (integer), `wordSize` (integer alignment size).
* **Outputs:** `aligned_count` (rounded up byte count).
* **Steps:**
  1. Calculate `rem = byteCount % wordSize`.
  2. If `rem == 0`, return `byteCount`.
  3. Else, return `byteCount + (wordSize - rem)`.
* **Edge cases:** Handles `wordSize` powers of two efficiently via bitwise operations in C++ implementations [S3].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def align_up(byteCount, wordSize):
    """Rounds up byteCount to the nearest wordSize."""
    remainder = byteCount % wordSize
    if remainder == 0:
        return byteCount
    return byteCount + (wordSize - remainder)
```

### Scale Unpacking
Decodes packed scale data from a buffer into floating-point log-scale values [S4, unofficial].
* **Inputs:** `src` (byte buffer), `coordCount` (integer, typically `pointCount * 3`).
* **Outputs:** `out` (array of float32 log-scale values).
* **Steps:**
  1. Initialize `out` array of size `coordCount`.
  2. For `i` from `0` to `coordCount - 1`:
     $$ out[i] = \frac{src[i]}{16.0} - 10.0 $$
  3. Return `out`.
* **Edge cases:** Assumes `src` contains exactly `coordCount` bytes. Division by `16.0` and subtraction of `10.0` are fixed constants [S4, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def unpack_scales(src, coord_count):
    """Decodes packed scale data from a buffer into floating-point log-scale values."""
    out = [0.0] * coord_count
    for i in range(coord_count):
        out[i] = src[i] / 16.0 - 10.0
    return out
```

### Modality Detection via Intensity Threshold
Heuristically classifies loaded volume data as CT or MRI based on minimum scalar value [S6, unofficial].
* **Inputs:** `vol` (volume array).
* **Outputs:** `modality` (string `'CT'` or `'MRI'`).
* **Steps:**
  1. Calculate `min_val = min(vol)`.
  2. If `min_val < -500`, return `'CT'`.
  3. Else, return `'MRI'`.
* **Edge cases:** Threshold `-500` is a heuristic; atypical scans may misclassify [S6, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def detect_modality(vol):
    """Heuristically classifies loaded volume data as CT or MRI based on minimum scalar value."""
    min_val = min(vol.flatten())
    if min_val < -500:
        return 'CT'
    else:
        return 'MRI'
```

## Subtopics

### [Volume Resize and Save](2904-volume-resize-and-save.md)
Resizes a 3D volume using bilinear interpolation, normalizes intensity values to the $[0, 1]$ range, and optionally saves the data as PNG slices or a raw uint16 file. It differs from [Image Resizing Utilities](11843-image-resizing-utilities.md) by including specific normalization and fixed rotation steps, and from [Vector Normalization](3145-vector-normalization.md) by handling 3D tensor structures and file I/O [G].

### [Volume Size Fixing](2929-volume-size-fixing.md)
Corrects the Z dimension (frame count) of a volume dataset when the stored metadata `image_size[2]` is inconsistent with the actual binary data length.

### [Vector Normalization](3145-vector-normalization.md)
Computes the unit vector of a 3D input or identifies its dominant axis, serving as a prerequisite for compression, rendering, and geometric operations. It differs from [Octahedral Normal Encoding](5029-octahedral-normal-encoding.md) by producing a full 3D float vector rather than a compressed 2D representation, and from [VolPack Normal Vector Encoding/Decoding](5078-volpack-normal-vector-encoding-decoding.md) by not using specific texture storage formats [G]. It handles degenerate zero-length vectors by returning a zero vector or leaving the input unchanged, depending on the implementation variant.

### [Half-Precision Float Conversion](3267-half-precision-float-conversion.md)
Converts between 32-bit IEEE 754 single-precision floats and 16-bit binary16 half-precision floats, and vice versa. It reduces memory bandwidth and storage for volume data while avoiding undefined behavior from type punning.

### [VolPack Normal Vector Encoding/Decoding](5078-volpack-normal-vector-encoding-decoding.md)
Compresses a normalized 3D surface normal into a single 16-bit integer for efficient storage and transmission in volume rendering pipelines. It replaces three floating-point components with one integer, which is then decoded back to double-precision components for shading calculations.

### [Image Resizing Utilities](11843-image-resizing-utilities.md)
Provides a suite of deterministic functions for manipulating image arrays, including resizing (downsampling, upsampling, rescaling), type conversion, and geometric adjustments. They solve the problem of preparing image data for downstream processing by ensuring correct data types, dimensions, and divisibility constraints.

### [VTK Image Data Construction from NumPy](15604-vtk-image-data-construction-from-numpy.md)
Imports volume data from NumPy arrays or NIfTI files into VTK, ensuring correct memory layout, data spacing, and origin configuration for normalized volume rendering. It differs from generic array conversion by explicitly handling geometric metadata to prevent visual artifacts such as volumes appearing too thin.

### [Volume Histogram Computation](20360-volume-histogram-computation.md)
Calculates the frequency distribution of voxel intensities within a specified volume-of-interest (VOI) across a distributed network. It serves as a foundational statistical tool for subsequent volume processing tasks, such as automatic thresholding, edge detection, and the generation of histogram equalization tables for grey-scale transforms. Unlike local filters that operate on individual voxels or neighborhoods, this method aggregates data from all processing elements (PEs) to provide a complete statistical view of the dataset.

### NIfTI Analysis and Multi-Channel Debugging
A Python script `analyze.py` for inspecting NIfTI files, displaying metadata, voxel statistics, multi-channel analysis, and winner-takes-all (argmax) labelmap simulation [S5, unofficial].
* **Steps:**
  1. `load_nifti(path)`: Load NIfTI file using nibabel, get `fdata` as `np.float32`.
  2. `describe_nifti(img, data, name)`: Print file path, dtype, shape, num dimensions, voxel size (mm), affine 4x4 matrix, axis orientation, finite voxel statistics (min, max, mean, std, non-zero count), and header key fields (descrip, datatype, bitpix, scl_slope, scl_inter, qform_code, sform_code, xyzt_units, toffset, intent_name, intent_code, cal_min, cal_max).
  3. `describe_multichannel(data, name)`: If data is 4D, print central voxel values across all channels, argmax channel, and per-channel statistics (min, max, mean, std, non-zero voxels, percentage, value at center, distinct values sample).
  4. `describe_multichannel_as_winner_map(data, name)`: If data is 4D, compute `winner_channel = np.argmax(data, axis=3)` and `winner_value = np.max(data, axis=3)`. Create `hard_labels`: if `winner_value > 0`, label is `winner_channel + 1`, else `0`. Print histogram of winning labels with counts and percentages.

## Operating characteristics
* **Time Complexity:** `make_nd` runs in $O(1)$ as dimension expansion is metadata-only in NumPy/PyTorch [G]. `normalize_hounsfield` and `detect_modality` run in $O(N)$ where $N$ is the number of voxels [G]. `normalize_voxel_scale` runs in $O(N)$ or $O(N \log N)$ depending on the interpolation backend [G]. `clamp_region`, `align_up`, and `unpack_scales` run in $O(1)$, $O(1)$, and $O(K)$ respectively, where $K$ is the number of scale values [G].
* **Memory Complexity:** Most functions require $O(N)$ for the output volume or $O(1)$ for metadata-only operations like `make_nd` and `clamp_region` [G].
* **Strengths:** Handles common medical imaging standards (HU) deterministically [S1, unofficial]. Provides robust validation for chunk-based processing to prevent out-of-bounds access [S2, unofficial]. Simple, lightweight operations suitable for preprocessing pipelines [G].
* **Limitations:** `normalize_hounsfield` assumes a fixed HU range of $0$ to $4095$, which may not fit all CT scanners or post-processing steps [S1, unofficial]. `normalize_voxel_scale` requires accurate current spacing metadata, which may be missing or incorrect in some datasets [G]. Modality detection relies on a heuristic threshold that may misclassify atypical scans [S6, unofficial].
* **When to use:** Use `make_nd` when feeding volumes into models expecting a specific tensor rank [G]. Use `normalize_hounsfield` for standard CT data normalization [S1, unofficial]. Use `clamp_region` when processing chunks of large volumes [S2, unofficial]. Use `detect_modality` for automatic pipeline branching based on data type [S6, unofficial].

## Background
Volume Utility Functions are derived from various open-source volume rendering and medical imaging preprocessing repositories. The core functions `make_nd`, `normalize_hounsfield`, and `normalize_voxel_scale` are implemented in the `flashdrr` project [S1, unofficial]. Region normalization logic originates from the `mc-meshing` repository [S2, unofficial]. Memory alignment utilities are part of the OpenVDB `nanovdb::math` namespace [S3]. Scale unpacking is utilized in the `spz` project [S4, unofficial]. NIfTI analysis and debugging tools are provided by the `vrdf-sdk` repository [S5, unofficial]. Modality detection via intensity thresholding is implemented in the `medviewer` application [S6, unofficial].

## Sources
[S1] pcarnah/flashdrr, https://github.com/pcarnah/flashdrr, fetched 2026-10-26 (unofficial)
[S2] nerima-games/mc-meshing, https://github.com/nerima-games/mc-meshing, fetched 2026-10-28 (unofficial)
[S3] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
[S4] nianticlabs/spz, https://github.com/nianticlabs/spz, fetched 2026-10-27 (unofficial)
[S5] guillaume-schneider/vrdf-sdk, https://github.com/guillaume-schneider/vrdf-sdk, fetched 2026-10-26 (unofficial)
[S6] caitlin-leonard/medviewer, https://github.com/caitlin-leonard/medviewer, fetched 2026-10-27 (unofficial)
