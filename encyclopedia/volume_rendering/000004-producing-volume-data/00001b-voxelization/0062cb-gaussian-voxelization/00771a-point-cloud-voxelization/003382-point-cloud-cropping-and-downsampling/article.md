# Point Cloud Cropping and Downsampling

Also called: Crop and Downsample Point Cloud, Voxel Grid Filtering, VoxelGrid Filter

## Overview
This method reduces point cloud density by first restricting points to a specified spatial volume and then applying a downsampling algorithm, either voxel-based or uniform [S1, unofficial]. It sets itself apart from sibling methods by providing a direct choice between spatial binning with centroid averaging (voxel) and random cardinality reduction (uniform), contrasting with distance-maximization approaches like [Farthest Point Sampling](7182-farthest-point-sampling-fps.md) [S2, unofficial].

## How it works
**Inputs:**
- `point_cloud`: Array of 3D coordinates $(x, y, z)$ [G].
- `crop_volume`: Bounding box or region defining the spatial extent to retain [S1, unofficial].
- `down_sample_method`: String, either `'voxel'` or `'uniform'`. Default: `'voxel'` [S1, unofficial].
- `leaf_size`: Voxel dimensions in meters. Default: $(0.025, 0.025, 0.025)$ [S2, unofficial].
- `voxel_size`: Alternative parameter name for voxel dimensions. Default: $0.01$ [S1, unofficial].
- `max_point_number`: Maximum number of points before uniform downsampling is triggered. Value not specified in the sources [S1, unofficial].

**Outputs:**
- `filtered_cloud`: The resulting point cloud after cropping and downsampling [G].

**Data Structures:**
- Points are stored as 3D coordinate tuples or vectors [G].
- A hash map or dictionary is used to group points by voxel index during voxel downsampling [G].
- NaN values are filtered out prior to processing [S2, unofficial].

**Steps:**
1. **Preprocessing:** Remove any points containing NaN coordinates from the input cloud [S2, unofficial].
2. **Cropping:** Filter the point cloud to retain only points within the `crop_volume` [S1, unofficial].
3. **Downsampling:**
   - If `down_sample_method` is `'voxel'`: Instantiate a `VoxelGrid` filter, set the filtered cloud as input, configure the `leaf_size`, and apply the filter to produce the output cloud [S2, unofficial]. The filter computes the centroid of all points falling into each voxel and replaces the points in that voxel with this single centroid point [G].
   - If `down_sample_method` is `'uniform'`: Check if the number of points exceeds `max_point_number`. If it does, randomly select a subset of points to reduce the count to `max_point_number`. If it does not, retain all points. The exact threshold value is not specified in the sources [S1, unofficial].
4. **Output:** Return the resulting point cloud [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def crop_and_downsample(points, crop_volume, method='voxel', leaf_size=0.025, max_point_number=None):
    """
    Crops a point cloud using a volume and downsamples it.
    Args:
        points: List of (x, y, z) tuples.
        crop_volume: Tuple (min_x, min_y, min_z, max_x, max_y, max_z).
        method: 'voxel' or 'uniform'.
        leaf_size: Size of voxel grid cells in meters.
        max_point_number: Maximum point count for uniform downsampling.
    Returns:
        filtered_cloud: List of (x, y, z) tuples.
    """
    # Step 1: Remove NaN values [S2, unofficial]
    valid_points = [p for p in points if all(isinstance(c, float) and not math.isnan(c) for c in p)]

    # Step 2: Crop to volume [S1, unofficial]
    min_x, min_y, min_z, max_x, max_y, max_z = crop_volume
    cropped_cloud = [p for p in valid_points if min_x <= p[0] <= max_x and
                                                 min_y <= p[1] <= max_y and
                                                 min_z <= p[2] <= max_z]

    # Step 3: Downsample
    if method == 'voxel':
        # Voxel Grid Filtering [S2, unofficial]
        voxel_map = {}
        for p in cropped_cloud:
            vx = int(math.floor(p[0] / leaf_size))
            vy = int(math.floor(p[1] / leaf_size))
            vz = int(math.floor(p[2] / leaf_size))
            key = (vx, vy, vz)
            if key not in voxel_map:
                voxel_map[key] = []
            voxel_map[key].append(p)

        # Compute centroids [G]
        filtered_cloud = []
        for key, pts in voxel_map.items():
            avg_x = sum(p[0] for p in pts) / len(pts)
            avg_y = sum(p[1] for p in pts) / len(pts)
            avg_z = sum(p[2] for p in pts) / len(pts)
            filtered_cloud.append((avg_x, avg_y, avg_z))

    elif method == 'uniform':
        # Uniform Downsampling [S1, unofficial]
        if max_point_number is not None and len(cropped_cloud) > max_point_number:
            filtered_cloud = random.sample(cropped_cloud, max_point_number)
        else:
            filtered_cloud = cropped_cloud
    else:
        filtered_cloud = cropped_cloud

    return filtered_cloud
```

**Parameters with Typical Values:**
- `leaf_size`: $0.025$ meters [S2, unofficial].
- `voxel_size`: $0.01$ meters [S1, unofficial].
- `max_point_number`: Not specified in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **NaN Values:** Points with NaN coordinates must be removed before processing to avoid errors in centroid calculation or volume checks [S2, unofficial].
- **Empty Voxels:** If a voxel contains no points, it is ignored during centroid computation [G].
- **Precision:** Floating-point precision in voxel index calculation can lead to boundary artifacts if not handled consistently [G].
- **Uniform Downsampling Limit:** If `max_point_number` is not provided, uniform downsampling may not trigger, leading to no reduction if the cloud is large [S1, unofficial].

## Subtopics

### [Farthest Point Sampling (FPS)](7182-farthest-point-sampling-fps.md)
Farthest Point Sampling (FPS) is a stochastic algorithm for selecting a subset of points from a point cloud such that the selected points are maximally spread out in Euclidean space, ensuring maximum spatial coverage. It solves the problem of uniform downsampling by iteratively picking the point furthest from the currently selected set. It sets itself apart from sibling methods by relying purely on geometric distance metrics rather than local feature complexity or texture density.

### [Voxel Downsampling Registration](7800-voxel-downsampling-registration.md)
Voxel Downsampling Registration aligns a source point cloud to a target point cloud by first reducing the density of both clouds via voxel grid sampling and then applying Iterative Closest Point (ICP). It differs from standard ICP by mitigating computational cost and sensitivity to noise through pre-registration downsampling. It builds on [Point Cloud Cropping and Downsampling](7057-point-cloud-cropping-and-downsampling.md) for the spatial reduction step.

### [Point Cloud Filtering and Noise Removal](8464-point-cloud-filtering-and-noise-removal.md)
Removes statistical outliers from a point cloud to clean noise and artifacts. It sets itself apart from sibling downsampling methods by focusing on geometric consistency and local density statistics rather than spatial coverage or surface complexity[Parent](7057-point-cloud-cropping-and-downsampling.md).

### [Adaptive Point Cloud Downsampling based on Geometry and Texture Complexity](10729-adaptive-point-cloud-downsampling-based-on-geometry-and-text.md)
This method reduces the density of a point cloud by selecting a subset of points based on local geometric curvature and color texture complexity, ensuring that visually or structurally significant regions are preserved during downsampling. It differs from uniform voxel downsampling by using probabilistic sampling weighted by complexity metrics rather than simple spatial binning, and from uniform random downsampling by biasing selection toward high-complexity areas. It builds on [Point Cloud Cropping and Downsampling](7057-point-cloud-cropping-and-downsampling.md).

### Uniform Registration
Performs ICP registration between source and ground truth target point clouds using uniform downsampling, with an initial transformation [S1, unofficial].
**Steps:**
1. If verbose: print threshold, set Open3D verbosity to Debug [S1, unofficial].
2. Downsample source: `crop_and_downsample(source, crop_volume, 'uniform', trans=init_trans)` [S1, unofficial].
3. Downsample target: `crop_and_downsample(gt_target, crop_volume, 'uniform')` [S1, unofficial].
4. Perform ICP: `registration_icp(s, t, threshold, np.identity(4), TransformationEstimationPointToPoint(True), ICPConvergenceCriteria(1e-6, max_itr))` [S1, unofficial].
5. Update transformation: `reg.transformation = matmul(reg.transformation, init_trans)` [S1, unofficial].
6. Return registration result [S1, unofficial].
**Parameters:**
- `max_size`: Maximum point cloud size. Default: `4 * MAX_POINT_NUMBER`. Not used in current implementation [S1, unofficial].
- ICP convergence: tolerance $1e-6$, max iterations `max_itr` [S1, unofficial].

### Gaussian Pruning by Bounds
Prunes points exceeding specified spatial bounds to maintain valid Gaussian representations [S3, unofficial].
**Steps:**
1. Define maximum bounds `(maxx, maxy, maxz)` and minimum bounds `(minx, miny, minz)` [S3, unofficial].
2. Create boolean masks for points exceeding maximum bounds (`xyz[:,d] > maxd`) and points below minimum bounds (`xyz[:,d] < mind`) for each dimension $d \in \{0, 1, 2\}$ [S3, unofficial].
3. Combine all six masks using logical OR [S3, unofficial].
4. Prune points matching the combined mask using `gaussians.prune_points(mask)` and clear CUDA cache [S3, unofficial].
**Parameters:**
- `maxbounds`: Tuple of three floats representing the maximum x, y, z coordinates for valid Gaussians [S3, unofficial].
- `minbounds`: Tuple of three floats representing the minimum x, y, z coordinates for valid Gaussians [S3, unofficial].

### Point Cloud Simplification
Applies a menu path in processing software to reduce point cloud density [S4].
**Steps:**
1. Apply the menu path: Filters > Sampling > Point Cloud Simplification [S4].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Voxel downsampling scales linearly with the number of points as each point is assigned to a voxel and centroids are computed in a single pass [G]. Uniform downsampling scales linearly for filtering and sampling [G].
- **Strengths:** Simple to implement, reduces data size significantly, voxel method preserves local geometry via centroids [G].
- **Limitations:** Voxel method may lose fine details if leaf size is too large. Uniform method may create clusters or gaps [G].
- **When to use:** Use voxel downsampling when preserving local geometric structure is important [G]. Use uniform downsampling when only cardinality reduction is needed [G].
- **When not to use:** Do not use if fine geometric details are critical and cannot be approximated by centroids [G].

## Background
Not given in the sources.

## Sources
[S1] hbb1/2d-gaussian-splatting, https://github.com/hbb1/2d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S2] zAle711/Point-Cloud-Voxelization-Node, https://github.com/zAle711/Point-Cloud-Voxelization-Node, fetched 2026-10-27 (unofficial)
[S3] oppo-us-research/SpacetimeGaussians, https://github.com/oppo-us-research/SpacetimeGaussians, fetched 2026-10-27 (unofficial)
[S4] Assessment of 3D Model for Photogrammetric Purposes Using AI Tools Based on NeRF Algorithm, https://doi.org/10.3390/heritage6080301, fetched 2026-10-28
