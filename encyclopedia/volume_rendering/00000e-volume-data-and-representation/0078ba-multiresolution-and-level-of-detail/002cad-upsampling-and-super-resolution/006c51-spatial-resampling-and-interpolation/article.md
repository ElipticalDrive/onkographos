# Spatial Resampling and Interpolation


## Overview
Spatial Resampling and Interpolation generates a higher-resolution volumetric representation from a lower-resolution source by estimating values at new grid points [G]. It solves the problem of insufficient spatial detail or misaligned coordinate systems in volume data [G]. The family encompasses methods that compute interpolated values at arbitrary coordinates, apply strict integer replication, or perform specific geometric alignments [G].

## Shared principles
The core mechanism of this family involves generating a higher-resolution representation from a lower-resolution source [G]. Common mathematical and structural operations include:

1.  **Scale Factors:** Defining a scaling ratio $s$ (or $s_x, s_y$) such that the new resolution relates to the previous resolution [G].
2.  **Interpolation:** Estimating values at new grid points using weighted averages of neighbors, such as bilinear or tri-linear interpolation [G].
3.  **Edge Awareness:** Using intensity gradients or similarity maps to guide upsampling, preserving sharp boundaries that simple interpolation might blur [G].
4.  **Preprocessing:** Standardizing input dimensions (cropping, padding) and normalizing intensity ranges to ensure consistent behavior during resizing or neural network inference [G].

## Subtopics

### [Cubic Upsampling via Tiling](2342-cubic-upsampling-via-tiling.md)
Cubic Upsampling via Tiling increases the resolution of a volumetric or scalar field by replicating input values into a higher-dimensional grid structure. It solves the problem of generating a finer-grained representation from a coarse source without computing weighted averages of neighbors [G]. Unlike [General Grid Resample](22209-general-grid-resample.md) which computes interpolated values at arbitrary coordinates, this method produces a strictly regular, integer-scaled grid by tiling the source data.

### [3D Image Resize and Crop](2703-3d-image-resize-and-crop.md)
3D Image Resize and Crop is a preprocessing pipeline that standardizes volumetric data dimensions and resolution to prepare inputs for super-resolution or reconstruction algorithms. It solves the problem of inconsistent input shapes and scales by cropping the depth axis to a central region, padding the spatial axes to a square, and resizing to a target resolution. Unlike [Cubic Upsampling via Tiling](2342-cubic-upsampling-via-tiling.md), which focuses on high-fidelity reconstruction of missing high-frequency details, this method provides a deterministic, geometry-aware normalization step that ensures consistent spatial alignment and intensity scaling. It differs from [General Grid Resample](22209-general-grid-resample.md) by applying explicit geometric transformations (crop, pad, resize) rather than arbitrary coordinate mappings.

### [General Grid Resample](22209-general-grid-resample.md)
General Grid Resample is a method for transforming a source volume grid to match the spatial transform (origin, orientation, and scale) of a reference grid. It solves the problem of aligning non-level-set grids or grids where level-set reconstruction has failed by resampling data onto a common coordinate system. It is distinguished from sibling methods like [Cubic Upsampling via Tiling](2342-cubic-upsampling-via-tiling.md) by its explicit focus on transform matching rather than pure resolution enhancement, and from [3D Image Resize and Crop](2703-3d-image-resize-and-crop.md) by its handling of arbitrary affine transforms rather than axis-aligned scaling.

### [2D Resampling Filter (Complex)](22653-2d-resampling-filter-complex.md)
A GPU kernel performing 2D convolution of a complex-valued image with a real-valued filter kernel. It serves as a specific implementation of spatial resampling for complex data, distinct from general grid resampling by explicitly handling real and imaginary components separately through identical weighting.

### Pre-processing for Double Resolution
**Definition**
- A method to increase resolution by mapping full-resolution voxels to a double-resolution volume and filling gaps to provide more details and accurate voxel positions [S1].
- Double resolution allows existing voxels to be located at the middle point between two voxels of the full-resolution volume, correcting for discrete domain positioning errors where non-corresponding pixels might map to the same voxel [S1].

**Steps**
- Map the voxel at location $(i, j, k)$ of the full-resolution volume to location $(2i-1, 2j-1, 2k-1)$ of the double-resolution volume [S1].
- Inspect other voxels to determine if they are part of the volume or transparent by registering depth maps of references into the double-resolution volume [S1].
- Iteratively refine the constructed volume utilizing brightness information of the reference views [S1].
- Properly select the colour of each voxel to render a smooth and realistic image [S1].

### Level Set Resample Rebuild
**Definition**
- Resamples a level set grid to match a reference grid's transform while rebuilding the narrow band [S2, unofficial].

**Steps**
- Calculate halfWidth based on the reference grid's background and voxel size if ref is level set, otherwise based on source background [S2, unofficial].
- Call `openvdb::tools::doLevelSetRebuild(src, iso=ZERO, exWidth=halfWidth, inWidth=halfWidth, &refXform, &interrupt)` [S2, unofficial].

**Pitfalls**
- If halfWidth is not finite, throw `std::invalid_argument` with a message including the grid name and background value [S2, unofficial].
- If `openvdb::TypeError` is caught, add a warning and set dest to null [S2, unofficial].

## Background
The concept of spatial resampling is fundamental to volume rendering, particularly when dealing with multi-view synthesis and compression [G]. The "Pre-processing for Double Resolution" technique was introduced in the context of colour volumetric compression for realistic view synthesis applications [S1]. This method addresses the loss of detail when using low-pass signals of transformed volumes, which can lead to poor perceptual quality at low bitrates [S1]. By mapping voxels to a double-resolution grid, the method corrects for discrete domain positioning errors where non-corresponding pixels from different reference views might map to the same voxel, leading to incorrect brightness and colour values [S1].

General grid resampling and level set reconstruction are closely associated with the OpenVDB library ecosystem, widely used in visual effects and scientific visualization [G]. The `doLevelSetRebuild` function is documented in the OpenVDB repository with a signature that accepts source and reference grid transforms, along with error handling for invalid arguments and type mismatches [S2, unofficial].

## Sources
[S1] Colour volumetric compression for realistic view synthesis applications, https://doi.org/10.1007/s11042-010-0484-4, fetched 2026-10-26
[S2] NVIDIA-Omniverse/ext-openvdb, https://github.com/NVIDIA-Omniverse/ext-openvdb, fetched 2026-10-27 (unofficial)
