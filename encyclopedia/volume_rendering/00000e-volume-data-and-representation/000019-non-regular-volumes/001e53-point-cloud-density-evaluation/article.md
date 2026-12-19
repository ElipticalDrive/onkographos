# Point Cloud Density Evaluation
## Overview
Point Cloud Density Evaluation updates the intensity values of a set of 3D points by sampling them from a volumetric representation [S1, unofficial]. It transfers scalar field information from a structured volume grid to an unstructured point cloud, serving as a supervision or density estimation step in non-regular volume rendering [S1, unofficial]. It sets itself apart from sibling methods like [MFA-DVR](1091-mfa-dvr.md) and [Particle-based Volume Rendering (PBVR)](4247-particle-based-volume-rendering-pbvr.md) by explicitly supporting footprint pooling (spatial aggregation) and direct normalization, rather than relying solely on ray-casting or basis function interpolation for final image synthesis [G].

## How it works
**Inputs:**
- `points`: Point coordinates in normalized $[0,1]$ space, shape $[N, 3]$ [S1, unofficial].
- `volume`: 3D tensor representing the scalar field, shape $[D, H, W]$ [S1, unofficial].
- `scale`: Optional scale parameters for each point, shape $[N, 3]$ or $[N]$ [S1, unofficial].
- `normalize`: Whether to normalize intensities to $[0,1]$ range (default `False`) [S1, unofficial].
- `min_val`, `max_val`: Optional bounds for normalization [S1, unofficial].

**Outputs:**
- `intensities`: Tensor of updated intensity values for each point, shape $[N]$ [S1, unofficial].
- `volume_min`, `volume_max`: The bounds used for normalization [S1, unofficial].

**Data Structures:**
- The volume is treated as a regular grid [S1, unofficial]. Coordinates are mapped to voxel indices [S1, unofficial].
- `work_dtype`: The floating-point precision used for computation, typically `torch.float32` [S1, unofficial].

**Steps:**
1. **Empty Check:** If `points.numel() == 0`, return an empty tensor for intensities, and `volume.min()`, `volume.max()` [S1, unofficial].
2. **Type Conversion:** Convert `volume` and `points` to `work_dtype` [S1, unofficial].
3. **Determine Bounds:** If `min_val` and `max_val` are provided, use them; otherwise, compute `volume_min = volume.min()` and `volume_max = volume.max()` [S1, unofficial].
4. **Base Sampling:** Call `sample_intensities_from_volume` with `enable_footprint_pooling=False` to obtain `base_samples` (raw interpolated values at point locations) [S1, unofficial]. This typically uses trilinear interpolation [G].
5. **Footprint Pooling (Optional):** If `enable_footprint_pooling` is `True` and `scale` is valid: compute voxel coordinates for each point; compute voxel extent `extent_xyz = scale_cov / voxel_size_xyz`, then reorder to `extent_zyx`; determine bounding box indices in voxel space using `min_idx = floor(voxel_coords - extent / 2)` and `max_idx = ceil(voxel_coords + extent / 2)`, clamped to volume dimensions; for each point, extract the voxel region `[z0:z1+1, y0:y1+1, x0:x1+1]`, compute the mean of the volume values in this region, and update the sample value [S1, unofficial].
6. **Normalization (Optional):** If `normalize` is `True`: compute `denominator = max(volume_max - volume_min, 1e-8)`; compute `intensities = (intensities - volume_min) / denominator`; clamp `intensities` to $[0, 1]$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def point_cloud_density_evaluation(points, volume, scale=None, normalize=False, min_val=None, max_val=None):
    """
    Updates intensity values for points based on their current positions, 
    disabling footprint pooling by default unless specified.
    """
    # Step 1: Handle empty points
    if not points:
        return [], min(volume) if volume else 0.0, max(volume) if volume else 0.0

    # Step 2: Convert to work_dtype (float32)
    points_f = [[float(p) for p in pt] for pt in points]
    volume_f = [[[float(v) for v in voxel] for voxel in slice] for slice in volume]

    # Step 3: Determine volume min/max
    if min_val is not None and max_val is not None:
        volume_min, volume_max = float(min_val), float(max_val)
    else:
        volume_min = min(min(min(row) for row in slice) for slice in volume_f)
        volume_max = max(max(max(row) for row in slice) for slice in volume_f)

    # Step 4: Base sampling (footprint pooling disabled)
    # Standard trilinear interpolation from [0,1] coordinates to volume grid [G]
    intensities = [trilinear_sample(pt, volume_f) for pt in points_f]

    # Step 5: Footprint pooling (if enabled)
    # Note: The brief references enable_footprint_pooling as a flag passed to the sampler.
    # if enable_footprint_pooling and scale is valid:
    #     voxel_coords = [[p[0] * W, p[1] * H, p[2] * D] for p in points_f]
    #     scale_cov = scale if len(scale) == 3 else [scale[0]] * 3
    #     voxel_size = [1.0 / W, 1.0 / H, 1.0 / D]
    #     extent_xyz = [s / v for s, v in zip(scale_cov, voxel_size)]
    #     extent_zyx = [extent_xyz[2], extent_xyz[1], extent_xyz[0]]
    #     min_idx = [[max(0, int(math.floor(c - e / 2))) for c, e in zip(vc, extent_zyx)] for vc in voxel_coords]
    #     max_idx = [[min(D-1, int(math.ceil(c + e / 2))), min(H-1, int(math.ceil(c + e / 2))), min(W-1, int(math.ceil(c + e / 2)))] for vc in voxel_coords] # Simplified clamping
    #     for i in range(len(points_f)):
    #         region = volume_f[min_idx[i][0]:max_idx[i][0]+1, min_idx[i][1]:max_idx[i][1]+1, min_idx[i][2]:max_idx[i][2]+1]
    #         intensities[i] = sum(sum(sum(v for v in row) for row in region) for _ in region) / (len(region) * len(region[0]) * len(region[0][0]))

    # Step 6: Normalize if requested
    if normalize:
        denominator = max(volume_max - volume_min, 1e-8)
        intensities = [(x - volume_min) / denominator for x in intensities]
        intensities = [max(0.0, min(1.0, x)) for x in intensities]

    return intensities, volume_min, volume_max

def trilinear_sample(point, volume):
    """Samples volume values at given point coordinates using standard trilinear interpolation [G]."""
    D, H, W = len(volume), len(volume[0]), len(volume[0][0])
    x, y, z = point
    vx = x * (W - 1)
    vy = y * (H - 1)
    vz = z * (D - 1)

    x0, y0, z0 = int(math.floor(vx)), int(math.floor(vy)), int(math.floor(vz))
    x1, y1, z1 = min(x0 + 1, W - 1), min(y0 + 1, H - 1), min(z0 + 1, D - 1)

    dx, dy, dz = vx - x0, vy - y0, vz - z0

    def lerp(a, b, t): return a + t * (b - a)
    c00 = lerp(volume[z0][y0][x0], volume[z0][y0][x1], dx)
    c01 = lerp(volume[z0][y1][x0], volume[z0][y1][x1], dx)
    c10 = lerp(volume[z1][y0][x0], volume[z1][y0][x1], dx)
    c11 = lerp(volume[z1][y1][x0], volume[z1][y1][x1], dx)
    c0 = lerp(c00, c01, dy)
    c1 = lerp(c10, c11, dy)
    return lerp(c0, c1, dz)
```

**Edge Cases and Pitfalls:**
- **Empty Points:** Must return empty tensors to avoid division by zero or invalid memory access [S1, unofficial].
- **Precision:** Use `work_dtype` (float32) to ensure stability during interpolation and normalization [S1, unofficial].
- **Normalization Bounds:** If `volume_max == volume_min`, the denominator becomes zero; the `1e-8` guard prevents NaNs [S1, unofficial].
- **Coordinate Systems:** Ensure points are correctly mapped to the volume's coordinate space (e.g., $[0,1]$ vs $[-1,1]$) before interpolation [G].

## Subtopics

### [Chamfer Distance](2446-chamfer-distance.md)
Chamfer Distance (CD) is a geometric evaluation metric that measures the average closest-point distance between two point clouds, typically a predicted surface and a ground-truth reference. It serves as a symmetric bidirectional error measure, ensuring that deviations in both the source and target sets contribute to the final score, thereby solving the asymmetry inherent in unidirectional nearest-neighbor distances [G]. Unlike [Neighbor Counting](2905-neighbor-counting.md) which relies on local density, or [BrickDensityRegion Point Splatting](3956-brickdensityregion-point-splatting.md) which uses spatial hashing for density estimation, CD directly quantifies geometric fidelity by aggregating nearest-neighbor distances in both directions.

### [Neighbor Counting](2905-neighbor-counting.md)
Neighbor Counting calculates the number of points within a specified radius for each point in a set.

### [BrickDensityRegion Point Splatting](3956-brickdensityregion-point-splatting.md)
BrickDensityRegion Point Splatting maps point cloud data with location and O2 concentration attributes to a 3D voxel grid using normalization, threshold-based splat radii, and a distance-weighted kernel. It differs from sibling methods like [Chamfer Distance](2446-chamfer-distance.md) or [Neighbor Counting](2905-neighbor-counting.md) by accumulating weighted density values into voxels rather than computing discrete metrics or occupancy counts.

### [Mesh/Point Cloud Evaluation Metrics](4797-mesh-point-cloud-evaluation-metrics.md)
Mesh/Point Cloud Evaluation Metrics quantify the geometric fidelity and normal consistency between a predicted surface (mesh or point cloud) and a ground-truth reference (mesh or point cloud). Unlike [Chamfer Distance](2446-chamfer-distance.md), which provides a single aggregate error value, this method computes a suite of bidirectional metrics including Accuracy, Completeness, Normal Correctness, and F-Score to provide a more comprehensive assessment of reconstruction quality. It differs from [Mesh Quality Evaluation](8534-mesh-quality-evaluation.md) by focusing on proximity to ground truth rather than internal geometric regularity, and from [Evaluation Pipeline](9358-evaluation-pipeline.md) by providing the specific mathematical definitions for these point-cloud-based distances rather than enforcing visibility culling protocols [G].

### [Probabilistic Occupancy Policy](5043-probabilistic-occupancy-policy.md)
The Probabilistic Occupancy Policy converts point cloud intensity values into discrete occupancy states (FREE, OCCUPIED, UNKNOWN) based on proximity to ideal binary values (0.0 and 1.0) within a defined tolerance range. It distinguishes itself from sibling methods like Signed Intensity Occupancy Policy by using a symmetric tolerance band around 0 and 1 rather than a sign-based threshold relative to zero.

### [Bhattacharyya Distance Coefficient](6998-bhattacharyya-distance-coefficient.md)
The Bhattacharyya Distance Coefficient measures the overlap between two discrete probability distributions, specifically the histograms of voxel values inside and outside a target object. It serves as a density evaluation metric to quantify distribution overlap in volume data. Unlike sibling methods that measure geometric proximity, this method evaluates statistical distribution similarity [G].

### [Plane Standard Deviation (Pσ) Calculation](7880-plane-standard-deviation-p-calculation.md)
The Plane Standard Deviation (Pσ) metric evaluates the geometric accuracy of reconstructed planar surfaces in point clouds, specifically assessing how well a NeRF-generated point cloud aligns with ground-truth LiDAR data. It isolates planar structures by semantic grouping and measures the perpendicular spread of NeRF points relative to the estimated surface normal of the corresponding LiDAR plane. Unlike global metrics, Pσ focuses on local planar fidelity, making it distinct from general Chamfer Distance or neighbor-counting methods by explicitly accounting for surface orientation.

### [Regularized Dipole Sum](23361-regularized-dipole-sum.md)
The Regularized Dipole Sum is a scalar field representation for geometry and radiance defined as a weighted sum of regularized Poisson kernels centered at oriented point cloud locations. It solves the problem of robust geometry representation in inverse rendering by allowing learnable per-point attributes to model noise and outliers, unlike the standard winding number which uses fixed unit weights. It sets itself apart from its siblings by explicitly decoupling geometry modification from point location updates, enabling the suppression of outliers without moving the underlying points.

#### Poisson Distribution Lookup for Feature Points
Given a uniformly distributed random number, returns the number of feature points in a given cube based on Poisson distribution thresholds [S2, unofficial].
- If value < 0.0915781944272058, return 1 [S2, unofficial].
- If value < 0.238103305510735, return 2 [S2, unofficial].
- If value < 0.433470120288774, return 3 [S2, unofficial].
- If value < 0.628836935299644, return 4 [S2, unofficial].
- If value < 0.785130387122075, return 5 [S2, unofficial].
- If value < 0.889326021747972, return 6 [S2, unofficial].
- If value < 0.948866384324819, return 7 [S2, unofficial].
- If value < 0.978636565613243, return 8 [S2, unofficial].

#### Point Cloud Size Ablation
An evaluation of the trade-off between point cloud density and performance metrics (training time, rendering speed, model size, and PSNR) [S3].
- **Parameter:** 45k points is the chosen number for experiments, balancing quality and performance [S3].
- **Metrics:**
  - 15k points: Train time 16 min, Render 35 fps, Model size 37 MB, PSNR 32.2 dB [S3].
  - 30k points: Train time 20 min, Render 32 fps, Model size 73 MB, PSNR 33.6 dB [S3].
  - 45k points: Train time 30 min, Render 25 fps, Model size 110 MB, PSNR 34.6 dB [S3].
  - 60k points: Train time 41 min, Render 16 fps, Model size 146 MB, PSNR 34.8 dB [S3].
  - 100k points: Train time 76 min, Render 10 fps, Model size 244 MB, PSNR 34.2 dB [S3].

#### Stretched Uniform Distributions
A technique to generate weighted point densities in 2D by generating a uniform point density and pulling points radially into the center based on a reconstruction function [S4, unofficial].
- **Formula:** Let $h(r)$ be the point density. The expected number of points in an infinitesimal ring at radius $r$ with width $dr$ is $h(r) 2\pi r dr$ [S4, unofficial]. For a uniform distribution with density $k$ in 'flat land' with radius $p$, the expected number is $k 2\pi p dp$ [S4, unofficial]. Equating densities: $k 2\pi p dp = h(r) 2\pi r dr$ [S4, unofficial].

#### Instance Segmentation from Dynamic Density
Derives 3D instance count, centroids, and predictions from the dynamic density field without requiring labeled data, using geometric clustering [S5].
- **Steps:**
  1. Sample dynamic density values $\sigma_d$ from the scene representation [S5].
  2. Project density values that exceed a given threshold onto a discretized ground plane [S5].
  3. Apply connected component labeling to the projected points to identify distinct instances [S5].
  4. Apply k-means clustering to the labeled points to obtain 3D centroids for each instance [S5].
  5. Volume render the instance predictions using the computed centroids and assignments [S5].

## Operating characteristics
**Time and Memory Complexity:**
- Sampling is $O(N)$ for $N$ points, assuming constant-time interpolation [S1, unofficial].
- Footprint pooling adds complexity proportional to the volume of the footprint region, which depends on `scale` [S1, unofficial].
- Memory usage is dominated by the volume grid and the point cloud storage [S1, unofficial].

**Measured Performance:**
- Based on [Point Cloud Size Ablation](23361-regularized-dipole-sum.md#point-cloud-size-ablation) [S3], increasing point cloud density improves PSNR but increases training time and model size while decreasing rendering FPS.
- 45k points offers a balance: 30 min training, 25 fps rendering, 110 MB model size, 34.6 dB PSNR [S3].

**Strengths and Limitations:**
- **Strengths:** Directly updates point intensities, supports normalization, and can incorporate spatial pooling for robustness [S1, unofficial].
- **Limitations:** Relies on the underlying volume representation's quality; interpolation artifacts may occur if the volume is coarse [G].

**When to Use:**
- When supervising point-based radiance fields or Gaussian splatting with volume data [S1, unofficial].
- When density estimation or intensity transfer from volume to points is required [S1, unofficial].

**When Not to Use:**
- When high-fidelity surface reconstruction is needed without volume intermediates [G].
- When real-time performance is critical and point counts are very high (consider downsampling or lower-resolution volumes) [G].

## Background
Originating from the 3D Gaussian Splatting ecosystem and related differentiable rendering frameworks, this method is used to supervise or refine point-based representations using volumetric data. It builds on the principles of unstructured topology and adaptive resolution shared by [Non-regular volumes](9-non-regular-volumes.md). The implementation details are derived from the `vgs` repository [S1, unofficial], which is based on the original 3D Gaussian Splatting work by Kerbl et al. [S1, unofficial].

## Sources
[S1] ValentinKraft/vgs, https://github.com/ValentinKraft/vgs, fetched 2026-10-27 (unofficial)
[S2] Scrawk/Marching-Cubes, https://github.com/Scrawk/Marching-Cubes, fetched 2026-10-26 (unofficial)
[S3] Differentiable Point-Based Radiance Fields for Efficient View Synthesis, https://doi.org/10.1145/3550469.3555413, fetched 2026-10-26
[S4] Multivariate volume rendering, https://www.osti.gov/biblio/495676, fetched 2026-10-26 (unofficial)
[S5] SUDS: Scalable Urban Dynamic Scenes, https://doi.org/10.1109/cvpr52729.2023.01191, fetched 2026-10-26
