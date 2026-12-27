# KITTI Dataset Preprocessing


## Overview
Prepares the KITTI dataset for training by parsing camera extrinsics and intrinsics, downsampling point clouds, adding a background shell, and splitting data into train/validation sets [S1, unofficial].

## How it works
**Inputs:** KITTI raw data including PLY point clouds and XML calibration files [S1, unofficial].
**Outputs:** Parquet files containing downsampled point clouds and metadata, along with JSON metadata files [S1, unofficial].

**Data Structures:**
1. **Camera Intrinsics ($K$):** A $3 \times 3$ matrix computed as $K = \begin{bmatrix} f & 0 & w/2 \\ 0 & f & h/2 \\ 0 & 0 & 1 \end{bmatrix}$, where $f$ is the focal length, and $w$ and $h$ are the image dimensions [S1, unofficial].
2. **Camera Extrinsics ($T_{\text{pointcloud\_camera}}$):** A $4 \times 4$ transformation matrix parsed from XML calibration files [S1, unofficial].
3. **Point Cloud:** Coordinates loaded from PLY files [S1, unofficial].
4. **Background Shell:** 1000 random points generated around the scene center/radius [S1, unofficial].

**Steps:**
1. Parse camera extrinsics from XML to extract $T_{\text{pointcloud\_camera}}$, label, sensor_id, and path [S1, unofficial].
2. Parse camera intrinsics from XML to compute $K$, width, and height [S1, unofficial].
3. Load the point cloud from the PLY file [S1, unofficial].
4. Downsample the point cloud by 99% using a fraction of 0.01 [S1, unofficial].
5. Add 1000 random shell points around the scene center/radius [S1, unofficial].
6. Save the processed point cloud to Parquet format [S1, unofficial].
7. Split the frames every 3 frames into training and validation sets [S1, unofficial].
8. Save the split metadata to a JSON file [S1, unofficial].

**Parameters:**
* `frac=0.01`: Downsampling fraction for the point cloud [S1, unofficial].
* `num_shell_points=1000`: Number of background points added around the scene center [S1, unofficial].
* `train every 3 frames`: Ratio used to split data into training and validation sets [S1, unofficial].

**Edge Cases:**
Not given in the sources.

## Subtopics

### Head Alignment and Pose Estimation
Estimates camera parameters and aligns heads to a predefined canonical pose during data preprocessing [S2]. For studio settings, cameras are calibrated and 3D keypoints are estimated by triangulating detected 2D keypoints [S2]. For in-the-wild captures, Mediapipe is used to estimate camera positions and 3D keypoints [S2]. A similarity transform aligns five 3D keypoints (outer eye corners, nose, mouth centre, and chin) to a canonical pose defined as the median location of these keypoints across the first 260 identities of the training set [S2].

## Operating characteristics
Not given in the sources.

## Background
Originated from the KITTI dataset preprocessing pipeline for 3D Gaussian Splatting [S1, unofficial].

## Sources
[S1] wanmeihuali/taichi_3d_gaussian_splatting, https://github.com/wanmeihuali/taichi_3d_gaussian_splatting, fetched 2026-10-27 (unofficial)
[S2] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
