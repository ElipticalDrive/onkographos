# Voxel Grid Data Generation Pipeline

Also called: Labeled Point Cloud Voxelization with Occlusion Handling, Voxel Grid Generation from Scans

## Overview
This method generates labeled 3D occupancy grids from sequential LiDAR scans to serve as input for volume rendering or reconstruction, specifically handling occlusion and temporal consistency between "prior" and "past" data states [S1, unofficial]. It solves the problem of creating valid, non-empty volumetric representations from sparse point clouds by filtering out scans with insufficient labeled points and explicitly marking invalid voxels based on pose transformations [S1, unofficial]. Unlike static voxelization, it manages a pipeline that iterates through scan indices with adaptive stride logic to balance computational load and spatial coverage [S1, unofficial].

## How it works
**Inputs:**
- A sequence of poses (camera/LiDAR transforms) and corresponding point clouds [S1, unofficial].
- Configuration parameters: `stride_num` (maximum scans to skip), `stride_distance` (maximum distance threshold for skipping), and voxel grid resolution/bounding box [S1, unofficial].
- Labeled point data: `priorPoints`, `priorLabels`, `pastPoints`, `pastLabels` [S1, unofficial].

**Outputs:**
- Two voxel grids: `priorGrid` (input state) and `pastGrid` (target state), saved to disk [S1, unofficial].

**Data Structures:**
- **Voxel Grid**: A 3D array representing the spatial domain [G]. Fields include occupancy status and label information [G]. The grid supports methods `updateOcclusions()` and `updateInvalid()` [S1, unofficial].
- **Pose**: A 4x4 transformation matrix representing the sensor position and orientation [G].
- **Point**: A 3D coordinate vector [G].

**Steps:**
1. **Initialize Scan Index**: Start at the first scan index `current = 0` [S1, unofficial].
2. **Iterate Through Scans**: For each scan index `current`:
    a. **Retrieve Data**: Get `priorPoints`, `priorLabels`, `pastPoints`, `pastLabels` for the current index [S1, unofficial].
    b. **Check Label Density**: Count labeled points in `pastLabels` where `label > 0` to get `labelCount` [S1, unofficial]. Calculate total points `pointCount`. Calculate `percentageLabeled = 100.0f * labelCount / pointCount` [S1, unofficial].
    c. **Skip Empty Scans**: If `percentageLabeled <= 0.0f`, skip grid generation for this scan to avoid empty or invalid data [S1, unofficial].
    d. **Update Occlusions**: Call `priorGrid.updateOcclusions()` and `pastGrid.updateOcclusions()` to handle visibility within the current frame [S1, unofficial].
    e. **Mark Invalid Voxels**: Iterate through each point `pastPoints[i]` [S1, unofficial]. Compute the endpoint in the local coordinate system: `endpoint = (anchor_pose.inverse() * pastPoints[i]->pose).col(3).head(3)` [S1, unofficial]. Call `pastGrid.updateInvalid(endpoint)` to mark voxels along the ray or at the endpoint as invalid if they are occluded or outside the valid sensing range [S1, unofficial].
    f. **Save Grids**: Save `priorGrid` and `pastGrid` to the output directory using `saveVoxelGrid()`, with filenames derived from the current index and labels "input" and "target" respectively [S1, unofficial].
3. **Advance Scan Index**: Use stride logic to determine the next scan index:
    a. Initialize `count = 0`, `distance = 0` [S1, unofficial].
    b. While `(count < config.stride_num or distance < config.stride_distance or count == 0)` AND `current + 1 < poses.size()`:
        i. Calculate `distance += poseDistance(poses[current], poses[current + 1])` [S1, unofficial].
        ii. Increment `count += 1` [S1, unofficial].
        iii. Increment `current += 1` [S1, unofficial].
    c. Break if no further scan is possible or conditions are met [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_voxel_grids(poses, point_clouds, labels, config, anchor_pose):
    current = 0
    while current < len(poses):
        prior_points = point_clouds[current]
        prior_labels = labels[current]
        past_points = point_clouds[current]
        past_labels = labels[current]

        label_count = sum(1 for l in past_labels if l > 0)
        point_count = len(past_points)
        percentage_labeled = (100.0 * label_count / point_count) if point_count > 0 else 0.0

        if percentage_labeled <= 0.0:
            current = advance_index(current, poses, config)
            continue

        prior_grid = VoxelGrid()
        past_grid = VoxelGrid()

        prior_grid.update_occlusions()
        past_grid.update_occlusions()

        for i in range(len(past_points)):
            # past_points[i].pose follows source notation; maps to Eigen .col(3).head(3)
            endpoint = (anchor_pose.inverse() @ past_points[i].pose)[:3, 3]
            past_grid.update_invalid(endpoint)

        save_voxel_grid(prior_grid, config.output_dir, current, "input")
        save_voxel_grid(past_grid, config.output_dir, current, "target")

        current = advance_index(current, poses, config)

def advance_index(current, poses, config):
    count = 0
    distance = 0.0
    while (count < config.stride_num or distance < config.stride_distance or count == 0) and current + 1 < len(poses):
        distance += pose_distance(poses[current], poses[current + 1])
        count += 1
        current += 1
    return current

def pose_distance(pose1, pose2):
    t1 = pose1.translation()
    t2 = pose2.translation()
    return ((t1[0] - t2[0])**2 + (t1[1] - t2[1])**2 + (t1[2] - t2[2])**2)**0.5

class VoxelGrid:
    def __init__(self):
        self.data = {}
    def update_occlusions(self):
        # Source does not provide implementation details for occlusion update logic.
        pass
    def update_invalid(self, endpoint):
        # Source does not provide implementation details for invalid voxel marking logic.
        pass

def save_voxel_grid(grid, output_dir, index, label):
    # Source does not provide implementation details for grid serialization logic.
    pass
```

**Parameters:**
- `stride_num`: Maximum number of scans to skip. Typical value: Not given in the sources. [S1, unofficial]
- `stride_distance`: Maximum distance threshold for skipping. Typical value: Not given in the sources. [S1, unofficial]
- `anchor_pose`: The reference pose for coordinate transformation. [S1, unofficial]

**Edge Cases and Pitfalls:**
- **Empty Scans**: If `percentageLabeled <= 0.0f`, the grid generation is skipped to avoid invalid data [S1, unofficial].
- **Precision and Boundaries**: Floating-point arithmetic for distance and transformation calculations requires standard guard clauses for grid bounds and numerical stability [G].

## Subtopics

### [Voxel Grid Generation & Expansion](2979-voxel-grid-generation-expansion.md)
Generates a 3D occupancy grid representing a volumetric smoke cloud by expanding a spherical radius from a central origin point over time. It solves the problem of creating simple, analytically defined volumetric smoke without relying on particle systems or billboard geometry, instead driving a two-stage GPU ray march with an occupancy buffer. Choose it for simple volumetric smoke generation without particle systems.

### [Scene Data Loading & Resizing](3420-scene-data-loading-resizing.md)
Loads camera poses, intrinsics, and 3D point clouds from Structure-from-Motion (SfM) outputs (COLMAP, OpenSfM) or pre-computed trajectory files (`.npy`, `.json`), normalizes them to a canonical coordinate system, and resizes source images to a target resolution. It solves the problem of heterogeneous input formats and coordinate system mismatches between SfM outputs and rendering pipelines. It provides the foundational data ingestion and normalization layer for downstream volume rendering pipelines. Choose it when integrating heterogeneous SfM data into a rendering pipeline.

### [KITTI Dataset Preprocessing](3469-kitti-dataset-preprocessing.md)
Prepares the KITTI dataset for training by parsing camera extrinsics and intrinsics, downsampling point clouds, adding a background shell, and splitting data into train/validation sets. Choose it for standardizing KITTI data for training pipelines.

### [DCX Pipeline](3770-dcx-pipeline.md)
Converts point clouds or volumetric inputs into explicit surface meshes by learning a discrete topology class and continuous vertex offsets for each voxel grid cell, then extracting the mesh via a C++/CUDA extension. It differs from its siblings by explicitly predicting topology classes per voxel to control mesh connectivity, rather than relying solely on implicit field isosurfaces or standard marching cubes lookup tables. Choose it when explicit mesh extraction with controlled topology is required.

### [Synthetic CT Data Generation](8251-synthetic-ct-data-generation.md)
Creates idealized 3D volume data, specifically consisting of ellipses, to serve as ground truth for testing and validating CT reconstruction algorithms. It generates input-target pairs by computing sinograms from random elliptical phantoms, adding Poisson-like noise, and reconstructing via Filtered Back Projection (FBP). Choose it for generating synthetic ground truth for CT reconstruction validation.

### Direct Geometry Scan-Conversion
Scan-converts the geometry directly into the sampled array and renders the ensemble [S2, unofficial]. Choose it when true 3-D merge of sampled and geometric data is required for visibility [S2, unofficial].

### Midpoint Grid Arrangement
A preprocessing step to convert irregular volumetric data from an endoscope scanning system into a regular 3-D grid suitable for Marching Cubes [S3, unofficial]. It solves the problem of non-regular data structures typical of endoscope/MR data by assigning points to grid cells based on projection distances [S3, unofficial]. Choose it when preparing irregular endoscope data for surface extraction [S3, unofficial].
- **Steps**: For each point, calculate three projections along the i, j, and k directions [S3, unofficial]. If the projection distance on an axis is less than the midpoint, assign the point to the current coordinate index [S3, unofficial]. Otherwise, assign to the next index [S3, unofficial]. Loop over the dataset to generate the regular grid [S3, unofficial].
- **Parameter**: `Ic` (cube interval) determines the size of the logical cubes [S3, unofficial].

### Ground Truth Voxel Upsampling
Prepares ground truth 3D occupancy data for mIoU evaluation by upsampling low-resolution voxel grids to match the model's output resolution [S4]. Choose it when aligning ground truth resolution with model output for evaluation [S4].
- **Steps**: Load ground truth voxelized volumes from ShapeNet [S4]. Upsample the 32^3 voxel grid to 64^3 using nearest-neighbor interpolation [S4].
- **Parameter**: Input resolution: 32^3 voxels; Output resolution: 64^3 voxels [S4].

## Operating characteristics
- **Time Complexity**: Not given in the sources. [G]
- **Memory Complexity**: Not given in the sources. [G]
- **Measured Performance**: Not given in the sources. [G]
- **Scaling**: Scales linearly with voxel grid resolution and active scan count. Stride logic mitigates computational load for long sequences [G].
- **Strengths**: Explicit occlusion handling, temporal consistency management, and empty-scan filtering [S1, unofficial].
- **Limitations**: Dependent on input point cloud quality and pose accuracy. Stride parameters require tuning to avoid skipping critical data [G].
- **When to Use**: Dynamic scene reconstruction and volume rendering from sequential LiDAR data [S1, unofficial].
- **When Not to Use**: Static scenes or applications requiring high-frequency detail without sufficient point density [G].

## Background
The pipeline processes sequential LiDAR scans and poses to generate labeled occupancy grids, commonly applied in robotics and autonomous driving for 3D scene understanding [S1, unofficial]. It addresses real-world LiDAR challenges such as noise, occlusion, and varying point densities through iterative grid updates and adaptive stride selection [S1, unofficial].

## Sources
[S1] jbehley/voxelizer, https://github.com/jbehley/voxelizer, fetched 2026-10-27 (unofficial)
[S2] DTIC ADA193649: Rendering of Surfaces from Volume Data,, https://archive.org/details/DTIC_ADA193649, fetched 2026-10-26 (unofficial)
[S3] A Marching Cubes Algorithm: Application for Three-dimensional Surface Reconstruction Based on Endoscope and Optical Fiber, https://inria.hal.science/hal-01205823v1, fetched 2026-10-26 (unofficial)
[S4] Fast and Explicit Neural View Synthesis, https://doi.org/10.1109/wacv51458.2022.00009, fetched 2026-10-30
