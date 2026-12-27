# Data Preprocessing and Normalization

Also called: Volume Data Preparation, Intensity Normalization, Geometric Normalization

## Overview
Data Preprocessing and Normalization prepares raw volumetric data for rendering or compression by standardizing intensity scales, geometric dimensions, and data formats [G]. It solves the problem of incompatible raw formats, excessive dynamic ranges, and inconsistent voxel spacing that hinder efficient compression and rendering [G]. Unlike [Intensity/Value Range Transformation](17795-intensity-value-range-transformation.md) which performs generic range mapping, this family includes specific normalizations for medical imaging standards (Hounsfield Units), geometric centering, and multi-channel fusion [G]. It sets itself apart from [Preprocessing Pipeline](6733-preprocessing-pipeline.md) by focusing on atomic utility functions and specific dataset adaptations rather than orchestrating high-level workflows [G].

## Shared principles
All preprocessing and normalization methods in this family share the following mechanism:

1.  **Intensity Standardization:** Raw scalar values are mapped to a standardized domain (typically $[0, 1]$ or $[-1, 1]$) to ensure consistent rendering and compression efficiency [G]. This often involves converting physical units (e.g., Hounsfield Units) or applying global affine transformations based on min/max statistics [G].
2.  **Geometric Normalization:** Spatial coordinates are translated and scaled to fit a canonical bounding box or viewport, preventing clipping and ensuring consistent resolution across different datasets [G].
3.  **Format and Type Conversion:** Data is converted to specific bit-depths (e.g., 8-bit, 16-bit float) and endianness-corrected buffers to match the requirements of downstream compression or rendering engines [G].
4.  **Dimensionality and Resampling:** Volumes are resampled to isotropic voxel sizes or specific target resolutions to handle non-uniform spacing and reduce memory footprint [G].

## Subtopics

### [Volume Utility Functions](2677-volume-utility-functions.md)
Volume Utility Functions provide atomic operations for preparing, validating, and inspecting 3D volume data prior to rendering or compression. They standardize tensor dimensions, normalize intensity scales for Hounsfield Units, and correct geometric inconsistencies. Unlike [Preprocessing Pipeline](6733-preprocessing-pipeline.md) which orchestrates high-level workflows, these functions operate as independent primitives [G]. They differ from [Intensity/Value Range Transformation](17795-intensity-value-range-transformation.md) by implementing specific normalizations for medical imaging standards and voxel resampling rather than generic range mapping [G].

### [Preprocessing Pipeline](6733-preprocessing-pipeline.md)
The Preprocessing Pipeline prepares raw volumetric data for rendering by applying label banding, cropping to the body bounding box, downsampling, adjusting spacing, and optionally converting to 16-bit float before wrapping in VTK `vtkImageData`. It solves the problem of incompatible raw formats and excessive memory footprint by normalizing geometry and intensity ranges. It differs from the [Volume Partitioning Pipeline](11585-volume-partitioning-pipeline.md) by focusing on global normalization and format conversion rather than explicit spatial partitioning, and from [VolumeSegmenter Pipeline](11584-volumesegmenter-pipeline.md) by not grouping bricks via intensity bands [G].

### [TetSplat Pre-processing and Data Layout](7221-tetsplat-pre-processing-and-data-layout.md)
TetSplat Pre-processing and Data Layout quantizes scalar field values to $[0, 1]$, packs them into a binary bitstring, and serializes hierarchical Shell and Solid structures into a single binary stream for efficient storage and transmission. It enables interactive visualization of large tetrahedral meshes by minimizing memory overhead through compact bit-packing and breadth-first serialization with embedded traversal pointers.

### [Dataset Preprocessing (DeepLesion)](7228-dataset-preprocessing-deeplesion.md)
This method prepares tomographic images from the DeepLesion dataset for training generative models by converting raw pixel intensities to Hounsfield Units (HU), segmenting the body from background air, and normalizing spatial dimensions. It differs from general volume normalization by applying a specific, fixed thresholding and cropping pipeline tailored to the wide dynamic range of CT data, rather than statistical normalization of the entire volume.

### [Byte/Short Conversion](11742-byte-short-conversion.md)
Byte/Short Conversion handles endianness correction for 16-bit voxel buffers and quantizes floating-point or 16-bit integer volume data into 8-bit byte representations for storage or transmission. It operates as a fixed-scale quantization or byte-pair swap step, distinct from adaptive normalization or entropy-coding compression.

### [Geometric Normalization](12018-geometric-normalization.md)
Geometric Normalization is a preprocessing step that translates and scales the input grid to prevent screen clipping during volume rendering. It centers the object at the origin and scales it to fit within a specific display resolution. It differs from [Volume Normalization](1823-volume-normalization.md), which typically adjusts scalar values (intensity/color) rather than spatial coordinates [G].

### [Data Fusion via Channel Merging](16846-data-fusion-via-channel-merging.md)
Data Fusion via Channel Merging is a preprocessing technique that merges several data channels (variables) into a single volume file for multi-variable rendering. It solves the problem of managing separate data files for different modalities, which makes it difficult to distinguish intensity overlaps without significant user expertise in color component composition. It sets itself apart from siblings like [Byte/Short Conversion](11742-byte-short-conversion.md) (which handles type conversion) and [Intensity/Value Range Transformation](17795-intensity-value-range-transformation.md) (which handles scaling) by physically concatenating distinct variable arrays into a single voxel structure.

### [Data Preprocessing](17568-data-preprocessing.md)
Data preprocessing converts raw X-ray CT projections to attenuation values, normalizes them globally, and subsamples views for sparse-view tomography. In inverse rendering, it samples supervision points for signed and directional distance functions.

### [Intensity/Value Range Transformation](17795-intensity-value-range-transformation.md)
Intensity/Value Range Transformation is a family of preprocessing techniques that map the scalar intensity values of a volume tensor from an arbitrary input domain to a standardized or restricted output domain. It solves the problem of excessive dynamic ranges, compression inefficiencies, and inconsistent intensity distributions across visualization instances or processing pipelines. Unlike [DICOM Rescale](18529-dicom-rescale-hu-conversion.md) which maps to physical units (HU), or [Dynamic Range Synchronization](22222-dynamic-range-synchronization.md) which aligns multiple volumes, this family performs global affine, piecewise, or non-linear transformations on a single volume's intensity distribution to optimize compression, registration, or rendering [G].

### [VR-prep](21366-vr-prep.md)
VR-prep is a data preprocessing and normalization workflow that transforms medical imaging datasets (primarily DICOM series) into a standardized, optimized format for efficient 3D volume rendering in Augmented Reality (AR) applications, specifically the 'Medical Imaging XR' (MIXR) app. It solves the problem of large file sizes, inconsistent intensity ranges, and non-isotropic voxel dimensions in raw medical data, which cause slow upload/download times and poor visual quality in mobile AR environments. Unlike simple resolution reduction, VR-prep maintains high diagnostic quality by enforcing isotropic resolution and correcting intensity inversions, setting it apart from siblings like [Byte/Short Conversion](11742-byte-short-conversion.md) by integrating spatial resampling and orientation standardization into a single pipeline.

### Sampling-Invariant Content Transformation
#### definition
- [S1] A transformation applied to 3D point features to prepare them for stylization, conditioned solely on content information to ensure sampling invariance.
#### step
- [S1] Extract features $F_i$ for a batch of sampled points along a ray $r$ from the feature grid.
- [S1] Transform each feature $F_i$ independently to $\bar{F}_i$ via SICT, regardless of the holistic statistics of the point batch.
- [S1] Introduce volume-adaptive normalization that learns the mean and variance of the whole volume instead of computing them from a sampled batch.
- [S1] Apply channel-wise self-attention to transform each 3D point independently, making it conditioned on the feature of that point regardless of the holistic statistics of the sampled batch.
- [S1] To fix vanilla IN inconsistency, use Volume-Adaptive IN: during training, keep running estimates of computed mean and standard deviation; during evaluation, use these learned estimates instead of computing from the sampled point batch.
#### parameter
- [S1] $C'$: Reduced channel number after 1x1 convolution for computational efficiency. Original channel number is $C$.
#### pitfall
- [S1] Vanilla IN calculates per-dimension mean and standard deviation of the sampled point batch, which varies across different sampled points and causes multi-view inconsistency.

### TetWeave initialization and adaptive resampling
#### step
- [S2] Normalize dataset shapes so their bounding boxes fit within the cube $[-0.9, 0.9]^3$.

## Background
Data preprocessing and normalization are fundamental steps in volume rendering pipelines, particularly for medical imaging and scientific visualization [G]. The need for standardization arises from the heterogeneity of raw data formats (e.g., DICOM, NIfTI, Analyze) and the varying physical units (e.g., Hounsfield Units for CT, arbitrary intensity for MRI) [G]. Early systems required manual intervention to convert data into renderable formats, leading to the development of automated pipelines like the Preprocessing Pipeline [G]. The integration of normalization into compression pipelines, such as TetSplat's bit-packing, demonstrates the role of preprocessing in enabling efficient storage and transmission [G]. More recently, with the rise of neural rendering and AR applications, preprocessing has expanded to include geometric normalization for viewport fitting [G] and intensity correction for diagnostic quality in mobile AR [G]. The StyleRF framework introduces sampling-invariant content transformation to handle multi-view consistency by learning volume-wide statistics instead of relying on sampled batches [S1]. TetWeave initializes reconstruction by normalizing dataset shapes so their bounding boxes fit within the cube $[-0.9, 0.9]^3$ [S2].

## Sources
[S1] StyleRF: Zero-Shot 3D Style Transfer of Neural Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00806, fetched 2026-10-26
[S2] TetWeave: Isosurface Extraction using On-The-Fly Delaunay Tetrahedral Grids for Gradient-Based Mesh Optimization, https://arxiv.org/abs/2505.04590v2, fetched 2026-10-26
