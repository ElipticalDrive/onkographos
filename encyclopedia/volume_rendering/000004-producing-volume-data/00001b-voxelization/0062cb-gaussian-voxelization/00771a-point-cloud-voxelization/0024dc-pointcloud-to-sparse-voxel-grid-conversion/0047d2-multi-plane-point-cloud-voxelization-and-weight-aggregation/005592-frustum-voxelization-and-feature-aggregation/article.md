# Frustum Voxelization and Feature Aggregation

Also called: Frustum Voxelization

## Overview
Frustum Voxelization and Feature Aggregation maps a 3D point cloud into a structured 3D volume aligned with the camera frustum, aggregating point features into voxels based on spatial proximity [S1]. It builds on [Multi-Plane Point Cloud Voxelization and Weight Aggregation](12101-multi-plane-point-cloud-voxelization-and-weight-aggregation.md) by organizing sparse point cloud data for multi-plane projection rendering [S1]. Unlike sibling methods that project directly to 2D image planes, this approach maintains 3D spatial context within the camera's field of view, allowing the network to learn visibility and handle geometry errors effectively [S1, S2].

## How it works
**Inputs:**
1. A 3D point cloud $P$, where each point $i$ has 3D coordinates $(x_i, y_i, z_i)$ and a feature vector $f_i$ (e.g., RGB, position, viewpoint direction) [S1].
2. Camera parameters defining the frustum: minimum depth $z_{min}$, maximum depth $z_{max}$, and image dimensions $H \times W$ [S1].
3. Number of depth planes $P$ [S1].

**Outputs:**
A 3D frustum volume $V$ of dimensions $P \times H \times W$, where each voxel $(p, h, w)$ contains an aggregated feature vector derived from points falling within that voxel [S1].

**Data Structures:**
The output volume layout has dimensions $(P, H, W)$, where $P$ is the number of depth planes, and $H$ and $W$ are the height and width of the image resolution [S1]. The feature dimension $D$ is 11 in the source implementation, initialized as 0.5 (5 dimensions) + RGB (3 dimensions) + viewpoint direction (3 dimensions), with only the first 8 dimensions updated [S1].

**Steps:**
1. **Frustum Definition:** Define the camera frustum region bounded by the minimum depth plane $z_{min}$ and maximum depth plane $z_{max}$ of the projected point cloud [S1].
2. **Voxelization:** Divide the frustum uniformly along the z-axis into $P$ planes to form $P \times H \times W$ frustum voxels [S1].
3. **Point Assignment:** For each point $i$ in the point cloud, project it onto the image plane to find the corresponding 2D pixel coordinates $(h_i, w_i)$ and determine its depth plane index $p_i$ based on $z_{min}$ and $z_{max}$ [S1].
4. **Distance Calculation:** For each point $i$ assigned to voxel $(p, h, w)$, calculate two distances [S1]:
   * $D1(p,h,w)_i$: The distance between the point's projection on the image plane and the center of the pixel $(h, w)$ in the parallel direction, where $D1 \in (0, 1/\sqrt{2})$ [S1].
   * $D2(p,h,w)_i$: The depth difference between the point and the minimum depth point in the voxel, where $D2 \in (0, l)$ and $l$ is the length of the frustum [S1].
5. **Weight Calculation:** Compute the aggregation weight $w(p,h,w)_i$ for point $i$ in voxel $(p, h, w)$ using the formula [S1]:
   $$ w(p,h,w)_i = (1 - D1(p,h,w)_i)^a \times \left(\frac{1}{1 + D2(p,h,w)_i}\right)^b $$
   The motivation is to assign larger weights to points closer to the camera or pixel center [S1]. Where $a$ and $b$ are hyperparameters controlling the blending weights for the parallel and vertical (depth) directions, respectively [S1].
6. **Feature Aggregation:** Aggregate the features of all points $i$ assigned to voxel $(p, h, w)$ using the computed weights [S1]. If no points are assigned to a voxel, the feature is initialized to zero [G].

**Parameters:**
* $P$: Number of depth planes. Typical values: 32 [S1].
* $H, W$: Image height and width. Typical values: $480 \times 640$ (ScanNet), $512 \times 640$ (Matterport 3D) [S1].
* $a$: Parallel direction weight exponent. Typical value: 1 [S1].
* $b$: Vertical (depth) direction weight exponent. Typical value: 1 [S1].

**Edge Cases and Pitfalls:**
* If $b \to \infty$, the method degenerates to selecting only the closest point via a z-buffer mechanism, which is not robust against geometry errors and causes temporal jitters [S1].
* Points outside the frustum bounds ($z < z_{min}$ or $z > z_{max}$) are discarded [S1].

## Subtopics

### [Multi-plane Neural Rendering](15529-multi-plane-neural-rendering.md)
Multi-plane Neural Rendering (MPP) is a deep learning pipeline that renders images from raw 3D point clouds by projecting features into a layered 3D volume (camera frustum) instead of directly onto a 2D image plane, using a 3D CNN to produce multi-plane images blended by learned weights. It solves the problem of ghosting artifacts and temporal jittering caused by false visibility checks and noise interference when projecting directly to a 2D image plane, as seen in methods like Neural Point Graphics (NPG). Unlike NPG, which ignores visibility and suffers from noise, MPP maintains all features from points in the field-of-view within a 3D volume, allowing the network to learn visibility and handle occlusions appropriately. It builds on Frustum Voxelization and Feature Aggregation by defining the specific aggregation rules and the subsequent 3D CNN architecture used to decode the volume into images.

### Frustum Voxel Filtering
Frustum Voxel Filtering is a module deployed to comprehensively exploit geometrical information in the fused 3D data volume $U_{t0}$ for coarse disparity estimation [S2]. It takes the fused 3D data volume $U_{t0}$ as input and outputs a coarse disparity estimation $D_{t0} \in \mathbb{R}^{H_0 \times W_0}$ [S2].

## Operating characteristics
Not given in the sources.

## Background
The method was introduced in "Neural Point Cloud Rendering via Multi-Plane Projection" [S1]. It is commonly used in neural rendering pipelines for 3D point clouds, particularly in datasets like ScanNet and Matterport 3D [S1].

## Sources
[S1] Neural Point Cloud Rendering via Multi-Plane Projection, https://doi.org/10.1109/cvpr42600.2020.00785, fetched 2026-10-30
[S2] Scale-Consistent Fusion: From Heterogeneous Local Sampling to Global Immersive Rendering, https://doi.org/10.1109/tip.2022.3205745, fetched 2026-10-26
