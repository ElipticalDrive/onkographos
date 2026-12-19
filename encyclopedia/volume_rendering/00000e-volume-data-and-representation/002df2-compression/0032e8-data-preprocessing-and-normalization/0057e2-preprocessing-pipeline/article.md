# Preprocessing Pipeline

Also called: Data Preprocessing Pipeline, NIfTI Loading and Normalization, VolCon and Compress Pipeline, Volume Preprocessing Pipeline, buildVolumeImage, crop-downsample-convert

## Overview
The Preprocessing Pipeline prepares raw volumetric data for rendering by applying label banding, cropping to the body bounding box, downsampling, adjusting spacing, and optionally converting to 16-bit float before wrapping in VTK `vtkImageData` [S3, unofficial]. It solves the problem of incompatible raw formats and excessive memory footprint by normalizing geometry and intensity ranges [S2, S3, unofficial]. It differs from the [Volume Partitioning Pipeline](11585-volume-partitioning-pipeline.md) by focusing on global normalization and format conversion rather than explicit spatial partitioning, and from [VolumeSegmenter Pipeline](11584-volumesegmenter-pipeline.md) by not grouping bricks via intensity bands [G].

## How it works
**Inputs:** Raw volumetric data (e.g., Analyze `.hdr` + `.img`, NIfTI `.nii`, or slice files); configuration parameters (`PERF` object) [S2, S3, unofficial].
**Outputs:** A normalized `vtkImageData` object ready for GPU ray-casting mappers [S2, S3, unofficial].

**Data Structures:**
*   `PERF`: Configuration object containing:
    *   `crop` (bool): Enable body bounding box cropping [S3, unofficial].
    *   `down` (int): Downsampling factor (stride) [S3, unofficial].
    *   `tex` (str): Texture format flag; `'f16'` triggers 16-bit float conversion [S3, unofficial].
*   `volume`: 3D array of voxel values [S2, S3, unofficial].
*   `spacing`: 3D vector of voxel dimensions $(s_x, s_y, s_z)$ [S2, S3, unofficial].
*   `origin`: 3D vector of world coordinates for the first voxel [S2, S3, unofficial].

**Steps:**
1.  **Load Data:** Load the raw volume using a library like NiBabel [S2, unofficial]. Remove singleton dimensions using `np.squeeze()` [S2, unofficial].
2.  **Label Banding:** If the volume contains label data, apply `bandLabeledHuValues` to map raw values to Hounsfield Units (HU); otherwise, use raw values [S3, unofficial].
3.  **Cropping (Optional):** If `PERF.crop` is true:
    *   Compute the body bounding box using an air threshold `AIR_HU = -500` [S3, unofficial]. Voxels with values $< -500$ are considered background/air [S3, unofficial].
    *   Identify the minimum and maximum indices $(x_{min}, y_{min}, z_{min})$ and $(x_{max}, y_{max}, z_{max})$ where values $\ge -500$ [S3, unofficial].
    *   Crop the volume to this bounding box [S3, unofficial].
    *   Shift the `origin` to preserve world coordinates for the new cropped volume [S3, unofficial].
4.  **Downsampling:** If `PERF.down` > 1:
    *   Apply `strideDownsample` with stride `PERF.down` to the volume dimensions [S3, unofficial].
    *   Update `spacing` by multiplying each component by `PERF.down` to maintain correct physical scale [S3, unofficial].
5.  **Format Conversion:** If `PERF.tex == 'f16'`:
    *   Convert voxel values to 16-bit floating point format [S3, unofficial].
    *   Set the renderer's mapper preference to `preferSizeOverAccuracy` [S3, unofficial].
6.  **Normalization:** Normalize intensity range to float $[0, 1]$ [S2, unofficial].
7.  **VTK Wrapping:** Build a `vtkImageData` object using the new dimensions, updated `spacing`, `origin`, and scalar data [S3, unofficial].
8.  **Binding:** Bind the data to the volume mapper [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import vtk

def has_labels(volume):
    """Check if volume contains integer label data."""
    return volume.dtype.kind in 'iu'

def bandLabeledHuValues(volume):
    """Map integer labels to Hounsfield Unit (HU) values."""
    label_map = {0: -1000, 1: 0, 2: 100, 3: 500}
    for label, hu in label_map.items():
        volume[volume == label] = hu
    return volume

def get_origin(data):
    """Extract origin from header or return default."""
    if hasattr(data, 'header') and hasattr(data.header, 'get_origin'):
        return list(data.header.get_origin())
    return [0.0, 0.0, 0.0]

def get_spacing(data):
    """Extract spacing from header or return default."""
    if hasattr(data, 'header') and hasattr(data.header, 'get_zooms'):
        return list(data.header.get_zooms())
    return [1.0, 1.0, 1.0]

def strideDownsample(volume, stride):
    """Downsample volume by taking every stride-th element."""
    return volume[::stride, ::stride, ::stride]

def preprocess_volume(raw_data, perf_config):
    volume = np.squeeze(raw_data)
    
    if has_labels(volume):
        volume = bandLabeledHuValues(volume)
        
    origin = get_origin(raw_data)
    spacing = get_spacing(raw_data)
    
    if perf_config.get('crop', False):
        AIR_HU = -500
        mask = volume >= AIR_HU
        if not np.any(mask):
            return None
        coords = np.argwhere(mask)
        min_idx = coords.min(axis=0)
        max_idx = coords.max(axis=0)
        volume = volume[min_idx[0]:max_idx[0]+1, min_idx[1]:max_idx[1]+1, min_idx[2]:max_idx[2]+1]
        origin = [origin[i] + min_idx[i] * spacing[i] for i in range(3)]
        
    down_factor = perf_config.get('down', 1)
    if down_factor > 1:
        volume = strideDownsample(volume, down_factor)
        spacing = [s * down_factor for s in spacing]
        
    if perf_config.get('tex') == 'f16':
        volume = volume.astype(np.float16)
        
    v_min = np.min(volume)
    v_max = np.max(volume)
    if v_max > v_min:
        volume = (volume - v_min) / (v_max - v_min)
    else:
        volume = np.zeros_like(volume)
        
    vtk_volume = vtk.vtkImageData()
    vtk_volume.SetDimensions(volume.shape)
    vtk_volume.SetSpacing(spacing)
    vtk_volume.SetOrigin(origin)
    vtk_volume.GetPointData().SetScalars(vtk.vtkFloatArray(volume.flatten()))
    
    return vtk_volume
```

**Edge Cases and Pitfalls:**
*   **Byte Order:** Reinterpreting a `Uint8Array` buffer as `Float32Array` is safe in JavaScript engines because they are natively little-endian, provided metadata validates `byte_order === 'little'` [S3, unofficial]. Using `DataView` for byte-by-byte reading is significantly slower (~15s+ for a 145MB volume) and causes stale canvas frames during dataset switches [S3, unofficial].
*   **Empty Volumes:** If cropping results in an empty volume (no voxels $\ge -500$), the pipeline should handle this gracefully [G].

## Subtopics

### [VolumeSegmenter Pipeline](11584-volumesegmenter-pipeline.md)
The VolumeSegmenter Pipeline is an end-to-end method for compressing large RAW volumetric datasets into compact, spatially mapped bricks organized into selectable logical groups, enabling efficient rendering in WebGL2. It reduces stored and GPU-resident voxel data significantly, though it may increase rendering time due to sparse lookup and ray-marching overhead compared to monolithic source rendering. It differs from the [Volume Partitioning Pipeline](11585-volume-partitioning-pipeline.md) by explicitly grouping bricks via intensity bands and adjacency rather than purely spatial partitioning, and builds on the general [Preprocessing Pipeline](6733-preprocessing-pipeline.md) framework [G].

### [Volume Partitioning Pipeline](11585-volume-partitioning-pipeline.md)
The Volume Partitioning Pipeline preprocesses 3D volumetric data by identifying foreground regions, optionally partitioning them spatially or by intensity, cropping them to tight bounding boxes, and exporting them as compact raw files with associated metadata. It solves the problem of managing large, sparse, or heterogeneous volumes by reducing memory footprint and preparing data for efficient downstream rendering or compression. It differs from sibling methods like [VolumeSegmenter Pipeline](11584-volumesegmenter-pipeline.md) by focusing on explicit partitioning and bounding-box extraction rather than general segmentation.

### [Video Frame Extraction and Preprocessing](15598-video-frame-extraction-and-preprocessing.md)
This method extracts and preprocesses equidistant frames from laparoscopic surgical video to create a clean input dataset for 3D scene reconstruction. It discards frames with severe exposure issues or motion blur detected via adjacent camera pose differences, and crops redundant black borders.

### [Raw Image Tile Processing](16085-raw-image-tile-processing.md)
Raw Image Tile Processing is a pipeline stage that generates 2D mipmaps for image tiles emitted by an Electron Microscope (EM) as they arrive, chopping them into sub-tiles for efficient storage and resampling. It solves the problem of managing large, high-throughput raw image data streams by decoupling storage formatting from registration and alignment. Unlike its siblings, which may focus on segmentation or partitioning, this method specifically handles the immediate tiling and optional compression of incoming EM image tiles, forwarding only metadata to the volume construction stage while keeping actual data transmission on-demand.

### [Raw Image Preprocessing Pipeline](17228-raw-image-preprocessing-pipeline.md)
This pipeline converts raw camera sensor data into normalized, color-corrected images suitable for training neural radiance fields (NeRF) or 3D Gaussian Splatting. It solves the problem of inconsistent exposure, color balance, and sensor noise in raw inputs by applying a standardized sequence of demosaicking, white balancing, and tonemapping. It differs from sibling pipelines by focusing on the low-level sensor signal conversion rather than high-level segmentation, partitioning, or video-specific extraction [G].

### [Data Pre-processing for Animation](17236-data-pre-processing-for-animation.md)
This method prepares time-series volume datasets for efficient playback by reducing spatial resolution and consolidating temporal data into a single file. It solves the problem of insufficient graphics memory when rendering high-resolution animations by resampling individual time steps to fit within hardware constraints and concatenating them for sequential access. It differs from [Temporal Sampling for Animation](19571-temporal-sampling-for-animation.md) by focusing on spatial downsampling and file concatenation rather than selecting a discrete subset of frames for playback.

### [Image Filtering and Quality Control](21355-image-filtering-and-quality-control.md)
Image filtering and quality control preprocesses raw image collections to remove artifacts, noise, and transient objects that compromise 3D reconstruction accuracy. It differs from sibling pipelines by focusing on per-image validity and aesthetic/semantic quality rather than geometric partitioning or segmentation [11584-volumesegmenter-pipeline.md][11585-volume-partitioning-pipeline.md].

### [Volume Preparation & Canonical Resampling](22570-volume-preparation-canonical-resampling.md)
This method converts a source volume to a canonical NIfTI format, downsamples it to a maximum dimension of 320 per axis, computes a display range via percentiles, and saves the result to an immutable cache. It focuses on geometric normalization and display-range calculation, differing from sibling pipelines that handle segmentation, partitioning, or video extraction.

#### Slice Preprocessing
Slice Preprocessing is a preprocessing phase used for creating cropped slices to be distributed across the network for rendering [S5, unofficial]. Each raw data slice is read once [S5, unofficial]. Non-empty regions are segmented using a mask volume, cropped and written to disc memory [S5, unofficial]. Out-of-core region growing is used if no mask has been provided [S5, unofficial]. Concurrently, data extent information is consolidated into a series of slab-projection slices [S5, unofficial].

#### Feature Map Preprocessing for Visualization
Feature Map Preprocessing for Visualization is a procedure to transform and normalize feature maps from encoders (LSeg or SAM) for visualization by centering, projecting, and scaling values to a consistent range [S6].
**Steps:**
1.  Use `sklearn.decomposition.PCA` with 3 components (RGB channels) [S6].
2.  Calculate PCA mean by sampling every third element along $h \times w$ vectors (dim 512 for LSeg, 256 for SAM) [S6].
3.  Center features with PCA mean and project onto PCA components [S6].
4.  Normalize transformed features based on min/max values with outliers removed to standardize range [S6].
**Parameters:**
*   Number of PCA components: 3 [S6].
*   LSeg feature dimension: 512 [S6].
*   SAM feature dimension: 256 [S6].
*   LSeg feature map size: $360 \times 480$ [S6].

#### Spectral Domain OCT Preprocessing
Spectral Domain OCT Preprocessing is a preprocessing algorithm that generates low-resolution volumes from raw spectral domain OCT data using FFTs, preparing data for the reconstruction stage [S7].
**Steps:**
1.  Subtract the mean of each A-scan to center the data [S7].
2.  Perform an FFT for each A-scan with a depth size of 8192 voxels [S7].
3.  Apply logarithm scaling to enhance visualization [S7].
4.  Flip both horizontal and vertical axes [S7].
5.  Apply range-based pixel normalization [S7].
**Parameters:**
*   FFT depth size: 8192 voxels per A-scan [S7].
**Pitfalls:**
*   Z-dimension after FFT is constrained to half-size due to complex-to-float translation [S7].
**Numbers:**
*   Full-resolution volume requires 90,000 FFTs ($300 \times 300$); low-resolution requires 3,600 FFTs ($60 \times 60$) [S7].

## Operating characteristics
*   **Time Complexity:** Depends on the volume size $N$ and downsampling factor $D$ [S1][S3, unofficial]. Cropping is $O(N)$ [S3, unofficial]. Downsampling is $O(N/D^3)$ [S3, unofficial]. FFT-based preprocessing (OCT) is $O(N \log N)$ per A-scan [S7].
*   **Memory Complexity:** The output volume size is reduced by the downsampling factor [S3, unofficial]. The preprocessing pipeline itself requires temporary storage for the raw data and the processed volume [S1][S3, unofficial].
*   **Measured Performance:** On a Core2Duo laptop with 2GB RAM, preprocessing time varies with octree depth and wavelet compression levels [S1].
*   **Strengths:** Normalizes diverse input formats (NIfTI, Analyze) into a standard VTK format [S2, S3, unofficial]. Reduces memory footprint via downsampling and cropping [S3, unofficial]. Handles label banding for consistent intensity ranges [S3, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to Use:** When raw volumetric data is in incompatible formats or too large for direct rendering [S2, S3, unofficial]. When consistent intensity ranges are required for transfer functions [S3, unofficial].
*   **When Not to Use:** When high-resolution detail is critical and downsampling is unacceptable [G]. When spatial partitioning is required for distributed rendering (use [Volume Partitioning Pipeline](11585-volume-partitioning-pipeline.md) instead) [G].

## Background
The multi-resolution data structure computation was developed as a two-stage preprocessing step using tools called VolCon and Compress [S1]. The specific implementation details involving NIfTI loading, cropping, and VTK wrapping are documented in unofficial repositories related to reinforcement learning for volume rendering transfer functions [S3, unofficial] and brain MRI rendering [S2, unofficial]. The general principles of volume preprocessing, including filtering, interpolation, and segmentation, are described in standard volume rendering literature [S4, unofficial].

## Sources
[S1] Giga-Scale Multiresolution Volume Rendering on Distributed Display Clusters, https://doi.org/10.1007/978-3-642-19641-6_10, fetched 2026-10-26
[S2] Ftoutou/brain-mri-3d-renderer, https://github.com/Ftoutou/brain-mri-3d-renderer, fetched 2026-10-26 (unofficial)
[S3] kevinkunkel98/reinforcement-learning-volume-rendering-transfer-function, https://github.com/kevinkunkel98/reinforcement-learning-volume-rendering-transfer-function, fetched 2026-10-27 (unofficial)
[S4] 14 Acceleration Techniques for Volume Rendering Mark W. Jones 14 Acceleration Techniques for Volume Rendering Mark W. Jones, https://docslib.org/doc/3014834/14-acceleration-techniques-for-volume-rendering-mark-w-jones, fetched 2026-10-28 (unofficial)
[S5] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S6] Feature 3DGS: Supercharging 3D Gaussian Splatting to Enable Distilled Feature Fields, https://doi.org/10.1109/cvpr52733.2024.02048, fetched 2026-10-26
[S7] VolRec: 4D real-time volumetric reconstruction of OCT data, https://doi.org/10.1007/s11227-025-06969-6, fetched 2026-10-26
