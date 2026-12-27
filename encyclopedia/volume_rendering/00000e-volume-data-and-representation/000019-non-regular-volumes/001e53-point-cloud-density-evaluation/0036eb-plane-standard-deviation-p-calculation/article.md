# Plane Standard Deviation (Pσ) Calculation

Also called: Normal-aligned point spread, Pσ metric

## Overview
The Plane Standard Deviation (Pσ) metric evaluates the geometric accuracy of reconstructed planar surfaces by measuring the perpendicular spread of NeRF-generated points relative to ground-truth LiDAR data [S1]. It isolates planar structures using semantic grouping and computes the standard deviation of point projections along the estimated surface normal [S1]. Unlike global distance metrics, Pσ focuses on local planar fidelity and explicitly accounts for surface orientation [S1].

## How it works
**Inputs:**
1. A filtered LiDAR point cloud serving as ground truth [S1].
2. A NeRF-derived point cloud representing the reconstruction [S1].
3. A semantic group representing a single plane [S1].

**Outputs:**
* A scalar Pσ value representing the standard deviation of NeRF points along the normal direction for a given plane patch [S1].

**Data Structures:**
* Point clouds are stored as lists of 3D coordinates $(x, y, z)$ [G].
* Patches are spatial subsets of these lists, defined by a bounding box of $3 \times 3$ square meters [S1].

**Steps:**
1. Extract the filtered LiDAR point cloud and the corresponding NeRF point cloud for a given semantic group representing a single plane [S1].
2. Split both point clouds into patches of size $3 \times 3$ square meters [S1].
3. For each pair of LiDAR and NeRF patches, apply the RANSAC algorithm to the LiDAR patch to estimate its surface normal [S1].
4. Calculate the standard deviation of the NeRF patch points along the estimated normal direction [S1].

**Formula:**
Let $\mathbf{n}$ be the unit normal vector estimated from the LiDAR patch [S1]. Let $\mathbf{q}$ be a reference point on the LiDAR plane, typically the centroid of the LiDAR patch points [G]. For each point $\mathbf{p}_i$ in the corresponding NeRF patch, the perpendicular distance to the plane is $d_i = |(\mathbf{p}_i - \mathbf{q}) \cdot \mathbf{n}|$ [G]. The Plane Standard Deviation $\sigma$ is the sample standard deviation of these distances:
$$ \sigma = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N} (d_i - \bar{d})^2} $$
where $N$ is the number of points in the NeRF patch and $\bar{d} = \frac{1}{N} \sum_{i=1}^{N} d_i$ [G].

**Parameters:**
* Patch size: $3 \times 3$ square meters [S1].
* Normal estimation method: RANSAC [S1].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [Least Squares Plane Fitting for Point Cloud Normals](12472-least-squares-plane-fitting-for-point-cloud-normals.md)
This method estimates surface normal vectors for point clouds lacking assigned normals by fitting a plane to local neighborhoods in the least-squares sense. It enables geometry alignment for downstream tasks such as splatting, quality assessment of voxelized point clouds, and projection-based novel view re-rendering. It is chosen when explicit normal assignment is unavailable and local surface orientation must be derived mathematically.

## Operating characteristics
* **Performance:** Demonstrates superior geometry accuracy on the KITTI-360 benchmark compared to competing methods, with minimal degradation in rendering quality [S1].
* **Strengths:** Provides a localized, orientation-aware measure of planar reconstruction error [S1].
* **Complexity:** Not given in the sources.
* **Limitations:** Not given in the sources.

## Background
The Pσ metric is used in PlaNeRF for unsupervised 3D plane regularization in NeRF applied to large-scale urban scene reconstruction [S1]. It leverages LiDAR data as ground truth to validate NeRF reconstructions [S1]. The method is applied to the KITTI-360 benchmark [S1].

## Sources
[S1] PlaNeRF: SVD Unsupervised 3D Plane Regularization for NeRF Large-Scale Urban Scene Reconstruction, https://doi.org/10.1109/3dv62453.2024.00114, fetched 2026-11-04
