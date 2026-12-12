# Volume Loading and Preprocessing

Also called: CT Volume Loading

## Overview
Volume Loading and Preprocessing ingests raw volumetric data from heterogeneous storage formats, applies intensity scaling and type conversion, and aligns spatial coordinates to prepare datasets for rendering [S1, S3, unofficial][S4][S5, S6, unofficial]. It differs from sibling methods by explicitly handling coordinate system transformations (e.g., IJK to RAS) and adaptive brick/grid normalization before GPU upload [S1, S3, unofficial][S4][S5, S6, unofficial].

## How it works
### MONAI-based CT Volume Loading
This approach uses the MONAI library to load, transform, and prepare CT volumes for deep learning-based rendering [S1, unofficial].

**Inputs and Outputs:**
- Input: DICOM directory or NIfTI file.
- Output: PyTorch tensor on CUDA device with shape `(1, C, D, H, W)` and values in `[0, 1]`.

**Data Structures:**
- `torch.Tensor`: 5D tensor, batch dimension 1, channel dimension 1.

**Steps:**
1. **Load Image:** Use `LoadImage` transform to read the volume [S1, unofficial].
2. **Ensure Channel First:** Use `EnsureChannelFirst` to guarantee the tensor has a channel dimension [S1, unofficial].
3. **Resample:** Use `Spacing` transform to resample the volume to a target voxel spacing (e.g., `[2.5, 2.5, 3.0]` mm) [S1, unofficial].
4. **Scale Intensity:** Use `ScaleIntensityRange` to map Hounsfield Unit (HU) values from `[-3024, 3024]` to `[0, 1]`, clipping values outside this range [S1, unofficial].
5. **Ensure Type:** Use `EnsureType` to convert the data to a PyTorch tensor [S1, unofficial].
6. **Add Batch Dimension:** Apply `unsqueeze(0)` to add the batch dimension [S1, unofficial].
7. **Coordinate Alignment:** Extract the IJK to RAS affine matrix from the volume metadata and compute its inverse (RAS to IJK) [S1, unofficial].
8. **Device Transfer:** Move the tensor to the CUDA device [S1, unofficial].

**Parameters:**
- `Spacing`: Target voxel spacing in mm, e.g., `[2.5, 2.5, 3.0]` [S1, unofficial].
- `ScaleIntensityRange`: Input range `[-3024, 3024]`, output range `[0, 1]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
from monai.transforms import LoadImage, EnsureChannelFirst, Spacing, ScaleIntensityRange, EnsureType

def load_ct_volume_monai(filepath, target_spacing=(2.5, 2.5, 3.0)):
    # 1. Load Image
    loader = LoadImage(image_only=True)
    volume = loader(filepath)
    # 2. Ensure Channel First
    ensure_ch = EnsureChannelFirst()
    volume = ensure_ch(volume)
    # 3. Resample to target spacing
    spacing_transform = Spacing(pixdim=target_spacing)
    volume = spacing_transform(volume)
    # 4. Scale Intensity Range (HU to [0, 1])
    scale_transform = ScaleIntensityRange(a_min=-3024, a_max=3024, b_min=0.0, b_max=1.0)
    volume = scale_transform(volume)
    # 5. Ensure Type (Tensor)
    ensure_type = EnsureType(data_type="tensor")
    volume = ensure_type(volume)
    # 6. Add Batch Dimension
    volume = volume.unsqueeze(0)
    # 7. Extract Affine and compute RAS to IJK inverse
    affine = volume.affine
    ras2ijk = torch.linalg.inv(affine)
    # 8. Move to CUDA
    volume = volume.cuda()
    return volume, ras2ijk
```

### VTK-based DICOM Preprocessing
This approach uses the Visualization Toolkit (VTK) to read DICOM files and preprocess them for GPU volume rendering [S5, unofficial].

**Inputs and Outputs:**
- Input: Directory containing DICOM files.
- Output: `vtkImageData` with unsigned short scalar type, ready for shift-scale filtering.

**Data Structures:**
- `vtkDICOMImageReader`: Reader object.
- `vtkImageShiftScale`: Filter object for type conversion.

**Steps:**
1. **Initialize Reader:** Create `vtkDICOMImageReader` instance [S5, unofficial].
2. **Set Directory:** Point reader to the DICOM directory [S5, unofficial].
3. **Set Scalar Type:** Configure reader to expect unsigned short data [S5, unofficial].
4. **Set Spacing:** Set data spacing to `(1, 1, 1)` [S5, unofficial].
5. **Set Byte Order:** Set byte order to little endian [S5, unofficial].
6. **Initialize ShiftScale:** Create `vtkImageShiftScale` filter [S5, unofficial].
7. **Connect Pipeline:** Connect reader output to shift scale input [S5, unofficial].
8. **Set Output Type:** Configure shift scale to output unsigned short [S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import vtk

def load_dicom_vtk(directory_path):
    # 1. Initialize Reader
    reader = vtk.vtkDICOMImageReader()
    # 2. Set Directory
    reader.SetDirectoryName(directory_path)
    # 3. Set Scalar Type
    reader.SetDataScalarTypeToUnsignedShort()
    # 4. Set Spacing
    reader.SetDataSpacing(1, 1, 1)
    # 5. Set Byte Order
    reader.SetDataByteOrderToLittleEndian()
    # 6. Initialize ShiftScale
    shift_scale = vtk.vtkImageShiftScale()
    # 7. Connect Pipeline
    shift_scale.SetInputConnection(reader.GetOutputPort())
    # 8. Set Output Type
    shift_scale.SetOutputScalarTypeToUnsignedShort()
    # Execute pipeline
    reader.Update()
    shift_scale.Update()
    return shift_scale.GetOutput()
```

### Brick Loading Pre-processing
This method applies pre-processing steps in a brick-loading thread to convert volume data to unsigned 8-bit integers and filter values before GPU upload [S3, unofficial].

**Inputs and Outputs:**
- Input: Brick data (higher precision, e.g., 16-bit).
- Output: Unsigned 8-bit integer brick data or `EMPTY` marker.

**Data Structures:**
- FIFO Queue: Stores received brick data [S3, unofficial].

**Steps:**
1. **Drain Queue:** At the start of each frame, drain a user-defined number of bricks from the FIFO queue [S3, unofficial].
2. **Apply Pre-processing:** Convert each brick value to `[0, 255]` range using one or more of the following methods [S3, unofficial]:
   - **Scale:** Divide each value by a user-defined constant.
   - **ScaleToMax:** Divide each value by the channel's approximate maximum value (determined from the lowest resolution representation) [S3, unofficial].
   - **LogTransform:** Take the common logarithm of each value.
3. **Apply Thresholds:** If user-defined `min` and `max` thresholds (in `[0, 1]`) are set, set any value outside `[min * 255, max * 255]` to zero [S3, unofficial].
4. **Check for Empty:** If a brick contains only zero values after pre-processing, transmit a special `EMPTY` value instead of the brick data to optimize transfer [S3, unofficial].

**Parameters:**
- `min`, `max`: User-defined thresholds in `[0, 1]` [S3, unofficial].
- Pre-processing method: Chosen by user at initialization [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def preprocess_brick(brick_data, method, user_constant=None, max_val=None, min_thresh=0.0, max_thresh=1.0):
    if method == 'scale':
        processed = brick_data / user_constant
    elif method == 'scaleToMax':
        processed = brick_data / max_val
    elif method == 'logTransform':
        processed = np.log10(np.maximum(brick_data, 1e-10))
        p_min, p_max = np.min(processed), np.max(processed)
        if p_max > p_min:
            processed = (processed - p_min) / (p_max - p_min) * 255.0
        else:
            processed = np.zeros_like(processed)
    else:
        processed = brick_data
    lower_bound = min_thresh * 255
    upper_bound = max_thresh * 255
    processed = np.where((processed < lower_bound) | (processed > upper_bound), 0, processed)
    processed_uint8 = processed.astype(np.uint8)
    if np.all(processed_uint8 == 0):
        return "EMPTY"
    return processed_uint8
```

## Subtopics

### [DICOM CT Projection Loading and Geometry Extraction](2661-dicom-ct-projection-loading-and-geometry-extraction.md)
This method loads raw CT projection data from a directory of DICOM files, extracts scanner geometry parameters, applies Hounsfield Unit (HU) calibration, and constructs a geometry object suitable for tomographic reconstruction. It specifically addresses the challenge of interpreting non-standard DICOM metadata (such as angle definitions and flying focal spot offsets) to correctly map 2D detector coordinates to 3D ray paths. It differs from standard CT loading by explicitly handling cylindrical-to-rectangular coordinate conversion for the ray transform and correcting for pixel-center vs. pixel-corner detector geometry.

### [DICOM Slice Processing](5072-dicom-slice-processing.md)
This method loads DICOM image slices from a directory, extracts intensity metadata, and sorts the slices into a spatially coherent 3D volume order. It solves the problem of disorganized or unordered slice files by establishing a consistent Z-axis ordering and global intensity range, which is a prerequisite for subsequent volume reconstruction or rendering. It differs from [DICOM CT Projection Loading and Geometry Extraction](2661-dicom-ct-projection-loading-and-geometry-extraction.md) by operating on reconstructed 2D axial slices rather than raw projection data, and from [Configurable Preload](16545-configurable-preload.md) by focusing specifically on DICOM metadata parsing and sorting logic rather than generic memory mapping strategies [G].

### [Configurable Preload](16545-configurable-preload.md)
Configurable Preload is a volume loading strategy that allows the application to explicitly define the order in which volume data is retrieved, rather than relying on a fixed default sequence. It solves the problem of inefficient data access patterns (such as end-to-end sweeps) by enabling interleaved or progressive loading orders that improve cache locality and reduce perceived load time. It differs from sibling methods by operating at the volume-level retrieval configuration stage, allowing the loader to prioritize specific subsets of images before filling in the gaps.

### Brick Density Volume Loading
This method loads CT or Ocean data into a grid structure, handling normalization and index bounds checking [S2, unofficial]. It initializes a `BrickGrid` with resolution `vol_res.x()`, `vol_res.y()`, `vol_res.z()` [S2, unofficial]. For CT file loading, it iterates over the Y axis from 0 to `floor(vol_res.y())`, computing offset and loading each slice [S2, unofficial]. For Ocean Data loading, it parses a SciData file, normalizes locations to `[0,1]` based on `minLoc/maxLoc`, normalizes O2 concentration to `[0,1]` based on `minO2/maxO2`, and sets voxel values [S2, unofficial]. Parameters include `iso_min` and `iso_max` (thresholds for CT data, defaulting to 0 and `USHRT_MAX`) and `m_density_mult` (multiplier applied to density values in `BrickDensityRegion`) [S2, unofficial]. A key pitfall is index bounds checking: the `set()` method checks if `i, j, k` are within `m_brickData` dimensions and exits if out of bounds [S2, unofficial].

### Brick Loading Pre-processing
This method applies pre-processing steps in a brick-loading thread to convert volume data to unsigned 8-bit integers and filter values before GPU upload [S3, unofficial]. It divides each value by a user-defined constant (`scale`), by the channel's approximate maximum value determined from the lowest resolution representation (`scaleToMax`), or applies a common logarithm (`logTransform`) [S3, unofficial]. User-defined `min` and `max` thresholds in `[0, 1]` clamp values outside `[min * 255, max * 255]` to zero [S3, unofficial]. Bricks containing only zero values after pre-processing transmit a special `EMPTY` value instead of brick data to optimize transfer [S3, unofficial].

### Volume Data Provider Contract and Fallback Pipeline
This method defines the data flow pipeline for volume rendering, handling resolution reduction and refusal logic [S4]. The explicit provider payload mapping, resolver or registry wiring, and tests are required for new surface `renderMode` [S4]. The `DefaultVolume3DDataProvider.load` contract accepts only `vtkVolume3d` and `vtkGeometry3d` [S4]. The non-volume branch loads geometry and returns a geometry payload [S4]. The data flow pipeline follows `webgpuVolume3d` → `vtkVolume3d` → `(3D: refuse) / (MPR: cpu)` with data paths `full resolution` → `reduced level` → `slab or bricks` → `refuse` [S4].

### DICOM Data Preprocessing
This method reads DICOM images and preprocesses them for volume rendering using `vtkDICOMImageReader` and `vtkImageShiftScale` for type conversion [S5, unofficial]. It initializes the DICOM reader, sets the directory, configures scalar data type to unsigned short, sets data spacing to `(1, 1, 1)`, and sets byte order to little endian [S5, unofficial]. It initializes the shift scale filter, connects the reader output to the shift scale input, and sets the output scalar type to unsigned short [S5, unofficial].

### JET Tomography Data Fetching and Preprocessing
This method fetches and preprocesses JET tomography data, handling time sorting and data transposition [S6, unofficial]. It loops over UIDs `['jetppf', 'bolom']` and iterates `i` from 1 to 99 [S6, unofficial]. It fetches data using `ppf.ppfget(pulse, 'bolt', 'pr%02d' % i, reshape=1)` and breaks if `ier != 0` [S6, unofficial]. It extracts time `t` from metadata, flips and transposes the data array, and appends data and time to lists [S6, unofficial]. Finally, it sorts `tomo` and `tomo_t` by time using `np.argsort(t)` [S6, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Measured Performance:** Not given in the sources [G].
- **Scaling:** Brick loading scales with resolution by processing bricks independently [S3, unofficial]. MONAI loading scales with GPU memory capacity [S1, unofficial].
- **Strengths:** Handles various input formats, normalizes data, aligns coordinates [S1, S3, unofficial][S4][S5, S6, unofficial].
- **Limitations:** Can be memory-intensive for high-resolution volumes. Preprocessing steps can introduce artifacts if not chosen carefully [G].
- **When to use:** Use when input data is heterogeneous or requires normalization [G]. Use brick loading for large volumes that don't fit in memory [G]. Use MONAI for deep learning-based rendering [G]. Use VTK for VTK-based rendering pipelines [G].

## Background
Volume Loading and Preprocessing is a fundamental step in volume rendering pipelines [G]. The methods described here originate from various research and engineering projects, including flashdrr [S1, unofficial], Mr-Voxel [S2, unofficial], Skalierbares Webbasiertes Volume Rendering [S3, unofficial], Cornerstone3D [S4], vtk-based-volume-rendering [S5, unofficial], and plasma-tomography [S6, unofficial]. These methods address the specific challenges of their respective domains, such as medical imaging, web-based rendering, and plasma physics [G].

## Sources
[S1] pcarnah/flashdrr, https://github.com/pcarnah/flashdrr, fetched 2026-10-26 (unofficial)
[S2] cgibson/Mr-Voxel, https://github.com/cgibson/Mr-Voxel, fetched 2026-10-27 (unofficial)
[S3] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S4] docs(volume3d): analysis of the three Volume3D render paths and an improvement plan, https://github.com/cornerstonejs/cornerstone3D/pull/2853, fetched 2026-10-26
[S5] superfan666/vtk-based-volume-rendering, https://github.com/superfan666/vtk-based-volume-rendering, fetched 2026-10-27 (unofficial)
[S6] diogoff/plasma-tomography, https://github.com/diogoff/plasma-tomography, fetched 2026-10-27 (unofficial)
