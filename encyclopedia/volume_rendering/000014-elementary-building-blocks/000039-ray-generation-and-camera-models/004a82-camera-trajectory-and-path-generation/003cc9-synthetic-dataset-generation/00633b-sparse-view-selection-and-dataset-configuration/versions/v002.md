# Sparse View Selection and Dataset Configuration

Also called: Dataset Configuration, Sparse View Selection

## Overview
Sparse View Selection and Dataset Configuration selects a minimal subset of input images and prepares corresponding ground truth geometry for training and evaluating novel view synthesis and geometric reconstruction models [S1]. It addresses the challenge of training neural representations when full multi-view coverage is computationally prohibitive or unavailable [G]. It is distinguished from sibling methods like [Novel View Synthesis Rendering](6402-novel-view-synthesis-rendering.md) by its focus on input data curation rather than rendering, and from [Data Augmentation](20546-data-augmentation.md) by its deterministic or specific stochastic selection of source views rather than transformation of existing ones [G].

## How it works
**Inputs:**
- A set of source images with known camera poses [G].
- Ground truth 3D geometry (point clouds or meshes) if available [S1].
- Dataset-specific configuration parameters (number of training/test views, visibility thresholds) [S1].

**Outputs:**
- A training dataset consisting of $N_{train}$ selected views [S1].
- A testing dataset consisting of $N_{test}$ selected views [S1].
- A filtered ground truth geometry mask [S1].

**Data Structures:**
- `ViewSet`: A list of objects, each containing image data, camera intrinsic parameters, and extrinsic pose matrices [G].
- `GeometryMask`: A boolean mask or point cloud subset indicating valid 3D points [G].

**Steps:**
1. **Dataset Selection**: Choose the target dataset (e.g., DTU, Tanks & Temples, Mip-NeRF 360, GigaNVS) based on the evaluation goal (geometric reconstruction vs. novel view synthesis) [S1].
2. **View Sampling**:
   - For DTU: Select exactly 4 views for both training and testing [S1].
   - For Tanks & Temples and Mip-NeRF 360: Select 6 views for training and 6 neighboring views for testing [S1].
   - For GigaNVS: Utilize 6 images per scene [S1].
3. **Geometry Filtering**:
   - Sample the ground truth 3D geometry [S1].
   - Calculate visibility for each 3D point from all available source views [G].
   - Preserve only points visible from at least 2 views [S1].
4. **Noise/Background Removal**:
   - For Tanks & Temples testing, explicitly exclude irrelevant point clouds such as sky regions and background vegetation to improve result quality [S1].
5. **Evaluation Preparation**:
   - Pair the selected views with the filtered geometry for metric calculation (PSNR, SSIM, LPIPS for images) [S1]. Surface quality metrics are mentioned but details are not given in the sources.

**Parameters:**
- $N_{train}$: Number of training views. Typical values: 4 (DTU), 6 (Tanks & Temples, Mip-NeRF 360, GigaNVS) [S1].
- $N_{test}$: Number of testing views. Typical values: 4 (DTU), 6 (Tanks & Temples, Mip-NeRF 360) [S1].
- $V_{min}$: Minimum visibility count for geometry retention. Value: 2 [S1].

**Edge Cases:**
- Sparse view configurations (e.g., 4 views for DTU) present a significant challenge for reconstruction [S1].
- Irrelevant point clouds (sky regions, background vegetation) must be excluded for Tanks & Temples testing to improve result quality [S1].

## Subtopics

### [Light Cone Construction](19580-light-cone-construction.md)
Light Cone Construction is a method for generating synthetic astronomical observations (imaging or spectroscopy) from cosmological simulation data by stacking discrete redshift slices into a continuous line-of-sight volume. It solves the problem of creating realistic light cones from periodic simulation boxes that do not natively span the required redshift range, while minimizing redundant sampling of the same physical structures. It is distinguished from standard volume rendering by its specific handling of cosmological distance metrics, periodic domain wrapping, and the statistical generation of unique, non-overlapping sightlines.

### [Random Multi-view Sampling for Training](19415-random-multi-view-sampling-for-training.md)
Random multi-view sampling for training constructs minibatches by sampling rays from random views and selecting a random subset of views at each epoch. It addresses the problem of efficiently training neural representations when available training views are limited or computationally expensive to process [G]. Unlike deterministic selection methods, this approach relies on stochastic diversity rather than geometric constraints on view adjacency, distinguishing it from [Light Cone Construction](19580-light-cone-construction.md) [G].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Strengths and Limitations:**
Not given in the sources.

**When to Use:**
Use when evaluating geometric reconstruction performance or novel view synthesis capabilities [S1].

**When Not to Use:**
Not given in the sources.

## Background
This configuration is primarily used to evaluate geometric reconstruction performance and novel view synthesis capabilities in inverse rendering and neural rendering research [S1]. The specific configurations for DTU (4 views) and Tanks & Temples/Mip-NeRF 360 (6 views) are employed to assess algorithm performance under sparse input conditions [S1].

## Sources
[S1] GBR: Generative Bundle Refinement for High-Fidelity Gaussian Splatting With Enhanced Mesh Reconstruction, https://doi.org/10.1109/tcsvt.2025.3596613, fetched 2026-10-29
