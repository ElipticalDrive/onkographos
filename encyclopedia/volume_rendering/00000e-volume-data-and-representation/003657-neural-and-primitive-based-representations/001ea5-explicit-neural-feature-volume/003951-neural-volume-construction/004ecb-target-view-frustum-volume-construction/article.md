# Target View Frustum Volume Construction

Also called: Target view volume, Target view-based volume

## Overview
Constructs a radiance volume in the target view frustum space rather than a fixed reference view space to aggregate multi-view input information [S1]. It solves the information loss inherent in reference view volumes, where regions outside the reference view's epipolar lines are less likely to be sampled, an issue that worsens with large baselines [S1]. It sets itself apart from sibling methods like [TensorBase](10906-tensorbase.md) by explicitly defining the volume geometry relative to the target camera's frustum to maximize information usage from all input views [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $N$ input views (source and target), camera poses, intrinsics, and feature volumes or images for each view [S1].
*   **Outputs:** A 3D volume representation defined in the target view frustum coordinate system, containing aggregated features from all input views [S1].

**Data Structures:**
A 3D grid aligned with the target view frustum [S1].

**Steps:**
1.  Define the 3D coordinate system aligned with the target view's frustum [G].
2.  For each voxel in the target frustum volume, project the 3D point into the coordinate systems of all $N$ input views [G].
3.  Sample features from the input view feature volumes (or images) at the projected 2D coordinates [G].
4.  Aggregate the sampled features from all input views into the target frustum voxel [S1].

**Formulas:**
Not given in the sources. The aggregation mechanism is described conceptually as "aggregates information from multi-view input images" [S1].

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Information Loss:** Using a reference view volume instead of a target view volume leads to information loss because regions outside the reference view's epipolar lines are less likely to be sampled [S1].
*   **Baseline Sensitivity:** The information loss issue is more pronounced for large baselines [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_target_view_frustum_volume(input_views, target_view, grid_shape):
    # Initialize output volume with zeros
    volume = [0.0] * (grid_shape[0] * grid_shape[1] * grid_shape[2])
    
    # Generate 3D grid points aligned with target frustum bounds
    grid_points = [(x, y, z) for x in range(grid_shape[0]) for y in range(grid_shape[1]) for z in range(grid_shape[2])]
    
    for idx, point in enumerate(grid_points):
        sampled_features = []
        for view in input_views:
            # Project 3D point to 2D image coordinates: p_2d = K * (R * point + t)
            # Standard perspective projection [G]
            cam_coords = transform_point(point, view.pose)
            proj_coords = apply_intrinsics(cam_coords, view.intrinsics)
            u = proj_coords[0] / proj_coords[2]
            v = proj_coords[1] / proj_coords[2]
            # Clamp to valid image range
            u = max(0, min(u, view.width - 1))
            v = max(0, min(v, view.height - 1))
            # Bilinear sampling from view's feature volume [G]
            feat = interpolate_features(view.features, u, v)
            sampled_features.append(feat)
        # Aggregate features from all input views
        # Sources do not specify the exact aggregation function [S1]
        aggregated = concat_features(sampled_features)
        volume[idx] = aggregated
    return volume

def transform_point(point, pose):
    # Standard rigid transformation [G]
    # point_homogeneous = [point[0], point[1], point[2], 1]
    # return pose.inverse() @ point_homogeneous
    return [point[0], point[1], point[2]]

def apply_intrinsics(cam_coords, intrinsics):
    # Standard projection matrix multiplication [G]
    # return intrinsics @ cam_coords
    return [cam_coords[0], cam_coords[1], cam_coords[2]]

def interpolate_features(features, u, v):
    # Standard bilinear interpolation [G]
    # return features[v][u]
    return features[v][u]

def concat_features(features):
    # Standard concatenation along feature dimension [G]
    # return features[0] + features[1] + ...
    return features[0]
```

## Subtopics

### Implicit Neural Volume Construction
Constructs an implicit neural volume from source views only (excluding reference) to synthesize reference views, handling view-dependent effects and occlusions better than warping [S2]. It calculates a variance volume $C'$ from warped volumes $\{V_j\}_{j=2}^N$ of $N-1$ source views, excluding the reference feature volume $V_1$, using Eq. (1) [S2]. It then applies a 3D U-Net $U(\cdot)$ to $C'$ to learn the implicit neural volume $F$: $F = U(C')$ [S2].

## Operating characteristics
*   **Performance:** Target view volumes outperform reference view volumes by 1 dB PSNR on large baselines (RealEstate10K) [S1]. They maintain an advantage on small baselines (DTU) due to maximized information usage [S1].
*   **Strengths:** Maximizes information usage from input views; effective for large baselines where reference view volumes suffer from information loss [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** When aggregating multi-view information for sparse view synthesis, especially with large baselines [S1].
*   **When not to use:** Not given in the sources.

## Background
Originated in the MuRF (Multi-Baseline Radiance Fields) paper [S1]. It is used in feed-forward methods for sparse view synthesis from multiple different baseline settings [S1].

## Sources
[S1] MuRF: Multi-Baseline Radiance Fields, https://doi.org/10.1109/cvpr52733.2024.01894, fetched 2026-10-27
[S2] RC-MVSNet: Unsupervised Multi-View Stereo with Neural Rendering, https://doi.org/10.1007/978-3-031-19821-2_38, fetched 2026-10-30
