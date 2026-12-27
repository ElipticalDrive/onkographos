# Virtual Scanning Evaluation


## Overview
Virtual Scanning Evaluation is an evaluation protocol for surface reconstruction that simulates the original data acquisition process to account for incomplete meshes and acquisition bias, complementing Uniform Sampling Evaluation [S1]. It addresses the limitation where Uniform Sampling alone fails to account for incomplete meshes that mimic ground truth (GT) bias, revealing true reconstruction quality by simulating acquisition bias [S1].

## How it works
**Inputs:**
1. A reconstructed mesh $M$ [S1].
2. The original input camera poses (intrinsics and extrinsics) used during the capture of the GT data [S1].
3. The GT crop volume (bounding box defining the region of interest) [S1].

**Outputs:**
1. A set of 3D points $\mathcal{P}_{pred}$ derived from the reconstructed mesh, projected into the GT coordinate frame [S1].
2. Geometric metrics (e.g., Chamfer Distance, F1 Score) computed by comparing these points against the GT scan [S1].

**Data Structures:**
*   **Camera Pose:** A $4 \times 4$ transformation matrix mapping world coordinates to camera coordinates, or equivalently, a projection matrix $K$ combined with extrinsics [G].
*   **GT Point Cloud:** A set of points $\mathcal{P}_{GT}$ within the GT crop volume [G].
*   **Rendered Depth Map:** A 2D array $D$ where each pixel $(u, v)$ stores the distance from the camera center to the nearest surface intersection along the viewing ray [G].

**Steps:**
1. **Render Depth Maps:** For each original input camera pose, render a depth map of the reconstructed mesh $M$ [S1]. This involves ray-tracing or rasterization to determine the depth $d_{uv}$ for each pixel $(u, v)$ in the image plane [G].
2. **Back-project Points:** For each pixel $(u, v)$ in the rendered depth map with valid depth $d_{uv}$, back-project the 2D pixel coordinate into 3D world space and constrain it to the GT crop volume [S1].
    *   Convert pixel $(u, v)$ to a normalized device coordinate or ray direction $\mathbf{r}_{uv}$ using the camera intrinsics [G].
    *   Compute the 3D point $\mathbf{X}_{uv} = \mathbf{C} + d_{uv} \cdot \mathbf{R} \mathbf{r}_{uv}$, where $\mathbf{C}$ is the camera center and $\mathbf{R}$ is the rotation component of the camera pose [G].
    *   Collect all such points into a set $\mathcal{P}_{pred}$ [G].
3. **Compute Metrics:** Compare the back-projected point set $\mathcal{P}_{pred}$ with the GT point cloud $\mathcal{P}_{GT}$ using standard geometric metrics (e.g., Chamfer Distance or F1 Score based on nearest-neighbor distances) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def virtual_scanning_evaluation(mesh, camera_poses, gt_crop_volume, gt_point_cloud):
    pred_points = []
    for pose in camera_poses:
        # 1. Render depth maps of the reconstructed mesh from the original input camera poses [S1]
        H, W = pose.intrinsics.shape[0] - 1, pose.intrinsics.shape[1] - 1
        depth_map = zeros((H, W))
        for u in range(H):
            for v in range(W):
                ray_dir_cam = unproject_pixel_to_ray(u, v, pose.intrinsics)
                ray_dir_world = pose.rotation @ ray_dir_cam
                ray_origin = pose.camera_center
                t = ray_surface_intersection(mesh, ray_origin, ray_dir_world)
                if t > 0:
                    depth_map[u, v] = t
        # 2. Back-project the rendered depth values into the GT crop volume [S1]
        for u in range(H):
            for v in range(W):
                d = depth_map[u, v]
                if d > 0:
                    ray_dir_cam = unproject_pixel_to_ray(u, v, pose.intrinsics)
                    point = pose.camera_center + d * (pose.rotation @ ray_dir_cam)
                    # 3. Compare the back-projected points with the GT scan to compute metrics [S1]
                    if is_inside_gt_crop(point, gt_crop_volume):
                        pred_points.append(point)
    # Compute geometric metrics (e.g., Chamfer Distance, F1 Score) [S1]
    metrics = compute_geometric_metrics(pred_points, gt_point_cloud)
    return metrics

def unproject_pixel_to_ray(u, v, intrinsics):
    # Standard pinhole camera back-projection [G]
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    return normalize(array([u - cx, v - cy, fy]))

def is_inside_gt_crop(point, gt_crop_volume):
    # Axis-aligned bounding box containment check [G]
    min_pt, max_pt = gt_crop_volume
    return all(min_pt[i] <= point[i] <= max_pt[i] for i in range(3))

def compute_geometric_metrics(pred_points, gt_point_cloud):
    # Standard nearest-neighbor distance calculation (e.g., Chamfer Distance, F1 Score) [G]
    # Computes pairwise distances and aggregates them into the final metric
    return chamfer_distance(pred_points, gt_point_cloud)

def ray_surface_intersection(mesh, origin, direction):
    # Standard ray-surface intersection routine to find minimum positive t [G]
    # Iterates over mesh primitives to find the closest valid intersection
    return min_t
```

**Pitfalls:**
*   **Tessellation Density Sensitivity:** Legacy vertex-based metrics are highly sensitive to tessellation density; for example, extracting meshes with 9 pivots instead of 2 artificially inflates scores without improving actual geometry [S1]. Virtual Scanning mitigates this by relying on depth rendering rather than vertex counts [S1].
*   **Incomplete Meshes:** The protocol accounts for incomplete meshes by simulating the original acquisition process, ensuring that missing geometry is evaluated as it would appear to the original sensors rather than being artificially penalized or rewarded by uniform sampling [S1].

## Subtopics

### Terrestrial Laser Scanning (TLS) for Reference
Terrestrial Laser Scanning (TLS) is a method using laser scanning systems to generate millions of 3D points for high-resolution comparison, capturing the depth of complex scenes [S2]. It serves as a high-accuracy reference for evaluating reconstruction quality [S2].
*   **Process:** 1. Record multiple scans from different positions and heights to achieve full coverage [S2]. 2. Align all scans to complete the whole object [S2]. 3. Remove noise and outliers caused by spatial sensor noise [S2]. 4. Generate final point cloud [S2].
*   **Outlier Removal:** Compute the mean distance to neighbors for each point [S2]. Remove points whose mean distances are outside an interval defined by the mean and standard deviation [S2].
*   **Hardware:** Leica HDS6000, scan rate up to 500,000 points/sec, 0.7mm RMS accuracy [S2].
*   **Pitfalls:** TLS point clouds contain noise on shoulders and top of head, and gaps below knees due to occlusion and sensor noise [S2]. Details of facial features (nose and mouth) are not reliably represented, and the neck may fail to be reconstructed [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Accounts for acquisition bias and incomplete meshes, providing a fairer evaluation than vertex-based metrics or uniform sampling alone [S1]. It simulates the actual data acquisition process [S1].
*   **Limitations:** Computationally more expensive than simple vertex-based metrics. Requires access to original camera poses and intrinsics [S1].
*   **Usage:** Used alongside Uniform Sampling for robust evaluation on Tanks & Temples (T&T) and Mip-NeRF 360 datasets to validate state-of-the-art performance [S1].

## Background
Virtual Scanning Evaluation was proposed to address the flaws of legacy vertex-based metrics and the limitations of Uniform Sampling Evaluation in the context of high-fidelity surface reconstruction [S1]. It is particularly relevant for datasets like Tanks & Temples (T&T) and DTU, where ground truth is often acquired via structured light or laser scanning [S1, S2]. The method complements uniform sampling by ensuring that evaluations reflect the completeness and accuracy of the reconstructed surface as it would be observed by the original sensors [S1].

## Sources
[S1] From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians, https://doi.org/10.1007/978-3-032-37095-2_4, fetched 2026-10-29
[S2] GEOMETRIC ACCURACY ANALYSIS BETWEEN NEURAL RADIANCE FIELDS (NERFS) AND TERRESTRIAL LASER SCANNING (TLS), https://doi.org/10.5194/isprs-archives-xlviii-1-w3-2023-153-2023, fetched 2026-10-29
