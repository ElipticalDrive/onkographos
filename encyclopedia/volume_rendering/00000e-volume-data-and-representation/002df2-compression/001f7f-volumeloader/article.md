# VolumeLoader

Also called: Volumetric Data Loader

## Overview
VolumeLoader is a method for loading and preprocessing volumetric data from various medical imaging formats, handling loading, optional resampling, and coordinate system alignment [S1, unofficial]. It serves as the bridge between heterogeneous storage formats and the rendering pipeline, ensuring consistent data types and value ranges [S1, unofficial]. It differs from sibling methods by explicitly handling coordinate system transformations and adaptive normalization before GPU upload [S1, S3, unofficial][S4, unofficial][S5, unofficial].

## How it works
The method operates as a pipeline that validates input, loads raw data, optionally resamples, normalizes intensity, and transfers data to the target device [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   `source_path`: Path to the volumetric data file (e.g., `.npy`, `.nii`, `.gz`, raw binary) [S1, unofficial].
    *   `target_shape`: Optional tuple `(D, H, W)` for resampling. If `None`, original dimensions are kept [S1, unofficial].
    *   `device`: Target device for the output tensor (e.g., `cpu`, `cuda`) [S1, unofficial].
    *   `downscale_factor`: Optional integer factor. If $>1$, volume is resampled to $(D//factor, H//factor, W//factor)$ [S1, unofficial].
    *   `storage_dtype`: Target data type for the output tensor. Must be one of `{'fp32', 'fp16', 'bf16'}` [S1, unofficial].
    *   `enable_overflow_guard`: Boolean flag. If `True`, automatically resamples very large volumes to avoid downstream operations failing on $>16$M voxels [S1, unofficial].
*   **Outputs:**
    *   A tensor of shape `target_shape` (or original if not resampled) on `device` with `storage_dtype` [S1, unofficial].

### Data Structures
The internal state maintains the following fields:
*   `target_shape`: `Optional[Tuple[int, int, int]]`
*   `device`: `torch.device` or equivalent
*   `downscale_factor`: `int`
*   `storage_dtype`: `str`
*   `enable_overflow_guard`: `bool`

### Steps
1.  **Initialization:** Initialize `VolumeLoader` with `target_shape`, `device`, `downscale_factor`, `storage_dtype`, and `enable_overflow_guard` [S1, unofficial].
2.  **Validation:** Validate that `storage_dtype` is one of `{'fp32', 'fp16', 'bf16'}`. Raise `ValueError` if invalid [S1, unofficial].
3.  **Raw Data Loading:**
    *   If the file extension is `.nii` or `.gz`, load using `nibabel` and convert to a `float32` NumPy array [S1, unofficial].
    *   If the file extension is `.npy`, load using `numpy` [S1, unofficial].
    *   [G] For other formats (e.g., raw binary, DICOM), delegate to specific format readers (see Subtopics) to produce a `float32` NumPy array.
4.  **Overflow Guard Check:** If `enable_overflow_guard` is `True`, check the total voxel count $N = D \times H \times W$. If $N > 16,000,000$, set `downscale_factor` to the smallest integer such that the resampled volume has $\le 16,000,000$ voxels [S1, unofficial].
5.  **Resampling:**
    *   If `target_shape` is provided or `downscale_factor` $> 1$, resample the loaded array to the target dimensions.
    *   For `downscale_factor` $f$, new shape is $(\lfloor D/f \rfloor, \lfloor H/f \rfloor, \lfloor W/f \rfloor)$ [S1, unofficial].
6.  **Normalization:**
    *   Apply min-subtraction normalization. Let $v_{min}$ be the minimum value in the volume.
    *   Normalized value $v' = v - v_{min}$ [S1, unofficial].
    *   [G] Standard min-max scaling to $[0, 1]$ is not used; this method strictly uses min-subtraction [S1, unofficial].
7.  **Type Conversion:** Cast the normalized array to `storage_dtype` [S1, unofficial].
8.  **Device Transfer:** Move the tensor to the specified `device` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

class VolumeLoader:
    def __init__(self, target_shape=None, device='cpu', downscale_factor=1, 
                 storage_dtype='fp32', enable_overflow_guard=False):
        self.target_shape = target_shape
        self.device = device
        self.downscale_factor = downscale_factor
        self.storage_dtype = storage_dtype
        self.enable_overflow_guard = enable_overflow_guard
        
        valid_dtypes = {'fp32', 'fp16', 'bf16'}
        if self.storage_dtype not in valid_dtypes:
            raise ValueError(f"storage_dtype must be one of {valid_dtypes}")

    def load(self, source_path):
        # Step 3: Raw Data Loading
        if source_path.endswith('.nii') or source_path.endswith('.gz'):
            img = nib.load(source_path)
            data = img.get_fdata().astype(np.float32)
        elif source_path.endswith('.npy'):
            data = np.load(source_path).astype(np.float32)
        else:
            # [G] Delegate to specific format reader for other formats
            raise NotImplementedError("Format not supported by generic loader")
            
        # Step 4: Overflow Guard Check
        if self.enable_overflow_guard:
            total_voxels = np.prod(data.shape)
            if total_voxels > 16_000_000:
                factor = int(np.ceil((total_voxels / 16_000_000) ** (1/3)))
                if factor > self.downscale_factor:
                    self.downscale_factor = factor

        # Step 5: Resampling
        if self.target_shape is not None:
            new_shape = self.target_shape
        elif self.downscale_factor > 1:
            new_shape = (
                data.shape[0] // self.downscale_factor,
                data.shape[1] // self.downscale_factor,
                data.shape[2] // self.downscale_factor
            )
        else:
            new_shape = data.shape

        if new_shape != data.shape:
            # [G] Standard trilinear interpolation is applied to resample the array
            zoom_factors = [new_shape[i] / data.shape[i] for i in range(3)]
            data = zoom(data, zoom_factors, order=1)

        # Step 6: Normalization (Min-subtraction)
        v_min = np.min(data)
        data = data - v_min

        # Step 7: Type Conversion
        dtype_map = {
            'fp32': np.float32,
            'fp16': np.float16,
            'bf16': np.float16 # Note: bf16 is not native in numpy, cast to fp16 or use torch
        }
        np_dtype = dtype_map[self.storage_dtype]
        data = data.astype(np_dtype)

        # Step 8: Device Transfer
        import torch
        tensor = torch.from_numpy(data).to(self.device)
        
        return tensor
```

### Parameters with Typical Values
*   `storage_dtype`: `'fp32'` is standard for precision; `'fp16'` or `'bf16'` for memory-constrained GPUs [S1, unofficial].
*   `downscale_factor`: `1` (no downscaling) or `2` for preview [S1, unofficial].
*   `enable_overflow_guard`: `False` by default; `True` for large medical datasets [S1, unofficial].

### Edge Cases and Pitfalls
*   **Precision:** Converting to `fp16` or `bf16` may introduce quantization error. Min-subtraction normalization does not bound values to $[0, 1]$, which may require transfer function adjustments in the renderer [S1, unofficial].
*   **Boundaries:** Resampling near boundaries may introduce artifacts if interpolation is not handled carefully.
*   **Degenerate Input:** If the volume contains only constant values, min-subtraction results in all zeros. This is valid but may cause rendering issues if the transfer function expects non-zero density [S1, unofficial].

## Subtopics

### [Volume Data Loading and Normalization](2157-volume-data-loading-and-normalization.md)
Implements a C++ class for loading 3D and 4D volumetric data from `.npy` files, normalizing scalar values, and managing frame indices for time-varying volumes. It strictly relies on the NumPy binary format and applies a min-subtraction normalization strategy rather than standard min-max scaling to $[0, 1]$. It ingests pre-saved NumPy volume arrays into a rendering pipeline while ensuring consistent data types and value ranges.

### [Raw Volume Data Reader](2259-raw-volume-data-reader.md)
Loads raw binary volume data into memory, parsing dimensions and converting high-precision integer values (typically 8-bit or 16-bit) into normalized floats or GPU-compatible textures. It solves the problem of transferring volumetric datasets into the graphics pipeline by providing a direct binary interface.

### [DICOM Volume Loading and Coordinate Reconstruction](2574-dicom-volume-loading-and-coordinate-reconstruction.md)
Loads a 3D volume from a series of DICOM slice files, converts raw pixel values to physical density (Hounsfield Units normalized to water = 1.0), and reconstructs the correct voxel partition by accounting for DICOM coordinate conventions. It sets itself apart from generic loaders by explicitly handling the conversion from DICOM's middle-of-pixel coordinate system to the corner-point convention required by many rendering engines (e.g., ODL), and by normalizing density relative to water rather than just scaling to $[0, 1]$.

### [VTK Volume Loading & Normalization](2620-vtk-volume-loading-normalization.md)
Parses VTK Structured Points files, extracts voxel data, and normalizes scalar values to an 8-bit unsigned integer range $[0, 255]$. It converts arbitrary-precision medical or scientific volume data into a standardized format suitable for GPU-based raycasting or texture upload. It is distinguished from generic loaders by its specific reliance on the VTK Structured Points header format and its mandatory min-max normalization step, unlike [Raw Volume Data Reader](2259-raw-volume-data-reader.md) which assumes raw binary continuity, or [DICOM Volume Loading and Coordinate Reconstruction](2574-dicom-volume-loading-and-coordinate-reconstruction.md) which handles multi-frame DICOM series.

### [Volume Loading and Preprocessing](2623-volume-loading-and-preprocessing.md)
Ingests raw volumetric data from heterogeneous storage formats, applies intensity scaling and type conversion, and aligns spatial coordinates to prepare datasets for rendering. It differs from sibling methods by explicitly handling coordinate system transformations (e.g., IJK to RAS) and adaptive brick/grid normalization before GPU upload.

### [SOG Volume Reader](3580-sog-volume-reader.md)
The SOG Volume Reader is a recursive algorithm that loads a hierarchical volumetric format (SOG) into a dense 3D grid by parsing a binary header and traversing internal, empty, leaf, and pseudo-leaf node types. It differs from flat raw readers by reconstructing the full voxel array from a compressed octree-like structure, enabling efficient storage of sparse or block-structured medical imaging data.

### [NIfTI Volume Loading and Coordinate Transposition](15603-nifti-volume-loading-and-coordinate-transposition.md)
Loads NIfTI-1 volumetric data files, handling optional gzip compression, header validation, and linear intensity scaling to produce a contiguous `float32` array. It specifically addresses the coordinate system mismatch between NIfTI’s native storage order (typically Z, Y, X) and the standard spatial indexing required by volume rendering pipelines (X, Y, Z). It differs from raw binary readers by handling NIfTI-specific metadata (scaling, offsets) and from DICOM loaders by operating on a single consolidated file format rather than a directory of slices [G].

### AVS FLD Volume Loader
Parses legacy AVS FLD format to extract 3D scalar volume data and dimensions [S2, unofficial]. It reads the first 16 bytes to verify the magic string "# AVS field file", scans for the `\f` byte to determine header length, and decodes header fields (ndim, dim1, dim2, dim3, etc.) using regex splitting [S2, unofficial]. It validates `ndim==3`, `veclen==1`, and `data=="uniform"`, then reads `dim_x * dim_y * dim_z * data_type` bytes, unpacks them (type 1: byte, type 2: short), and reshapes to `(dim_x, dim_y, dim_z)` with Fortran order [S2, unofficial]. Pitfall: Only data types 1 (byte) and 2 (short) are supported; other types raise an exception [S2, unofficial].

### DICOM Node
A node that loads DICOM data, handles mesh escalation to match stored scale, interpolates voxel values, and applies jittering to improve quality during ray casting with few steps [S3, unofficial]. It escalates the mesh according to DICOM data specifications, considers three data types based on byte storage, interpolates values between nearest voxels, and applies jittering (varying ray start distances) to improve quality for low-step ray casting [S3, unofficial]. Parameter: Node color is Grey if empty, Orange if a DICOM file is uploaded [S3, unofficial].

### Custom Volume Data Loading and Rescaling
A method to load medical volume data from a custom text header and raw binary payload, applying a linear rescaling transformation to signed 16-bit voxel values [S5, unofficial]. It parses a colon-separated header for `SizeX`, `SizeY`, `SizeZ`, `RescaleIntercept`, and `RescaleSlope`, reads the raw binary payload, and applies `output = (input + RescaleIntercept) * RescaleSlope` [S5, unofficial]. Pitfall: The rescaling formula is specific to this implementation and may not match standard medical image format conventions [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, for loading and normalization [S1, unofficial]. Resampling adds $O(N_{new})$ complexity [G].
*   **Memory Complexity:** $O(N)$ for storing the loaded volume in memory [G].
*   **Strengths:** Flexible input format support via delegation; handles coordinate system transformations; prevents overflow on large datasets [S1, unofficial].
*   **Limitations:** Min-subtraction normalization does not bound values to $[0, 1]$, requiring renderer-side adjustments; relies on external libraries (nibabel, numpy) for specific formats [S1, unofficial].
*   **When to Use:** When loading heterogeneous volumetric data (NIfTI, NumPy) and needing consistent preprocessing for rendering pipelines [S1, unofficial].
*   **When Not to Use:** When strict $[0, 1]$ normalization is required without post-processing, or when memory is extremely constrained and on-the-fly decompression is needed [G].

## Background
VolumeLoader is implemented in the `vgs` project, which provides a volumetric graphics system [S1, unofficial]. It is designed to support various medical imaging formats, handling loading, optional resampling, and coordinate system alignment [S1, unofficial]. The method is part of a broader family of volume data loading and preprocessing techniques used in medical visualization and scientific rendering [G].

## Sources
[S1] ValentinKraft/vgs, https://github.com/ValentinKraft/vgs, fetched 2026-10-27 (unofficial)
[S2] faviasono/raycastingrendering, https://github.com/faviasono/raycastingrendering, fetched 2026-10-26 (unofficial)
[S3] Node-Based Shader Editor for Volume Rendering in WebGL, https://miccai-sb.github.io/materials/mec2020/2020_UbietoV.pdf, fetched 2026-10-28 (unofficial)
[S4] PeterC-DLS/webgl_volume_demo, https://github.com/PeterC-DLS/webgl_volume_demo, fetched 2026-10-27 (unofficial)
[S5] TechCloud-x/IGS, https://github.com/TechCloud-x/IGS, fetched 2026-10-26 (unofficial)
