# Density Threshold Filtering

Also called: Global density thresholding, NeRF density filtering, Volume Density Thresholding for Point Cloud Extraction

## Overview
Density Threshold Filtering is a post-processing technique used to extract geometrically accurate 3D point clouds from Neural Radiance Field (NeRF) representations, such as Mega-NeRF, Block-NeRF, and DVGO [S1, S2]. It solves the problem of noise and outliers inherent in volumetric sampling by selecting points along camera rays based on a pre-defined global density threshold [S1]. Unlike its sibling [NeRF Accumulation Map Thresholding](18589-nerf-accumulation-map-thresholding.md), which operates on accumulated transmittance, Density Threshold Filtering operates directly on the raw volume density field [S1, S2].

## How it works
**Inputs:**
- A trained NeRF model (e.g., Mega-NeRF, Block-NeRF, DVGO) that evaluates volume density $\sigma$ at any 3D coordinate [S1, S2].
- A set of camera poses (viewpoints) from which rays are generated [S1, S2].
- A global density threshold scalar $\delta_t$ [S2].

**Outputs:**
- A 3D point cloud $P$ consisting of coordinates $(x, y, z)$ where the density exceeds $\delta_t$ [S1, S2].

**Data Structures:**
- The NeRF model is treated as a black-box function $\sigma(\mathbf{x})$ returning a scalar density value for input position $\mathbf{x} \in \mathbb{R}^3$ [S2].
- The output point cloud is a list of 3D coordinates [S1].

**Steps:**
1. **Ray Generation:** Generate a set of random rays originating from the camera viewpoints [S1].
2. **Sampling:** Sample points $\mathbf{x}_i$ along these rays [S1, S2].
3. **Density Evaluation:** Evaluate the volume density $\sigma(\mathbf{x}_i)$ at each sampled point $\mathbf{x}_i$ using the trained NeRF model [S1, S2].
4. **Thresholding:** Compare the evaluated density $\sigma(\mathbf{x}_i)$ against the global threshold $\delta_t$ [S2].
5. **Selection:** Include the point $\mathbf{x}_i$ in the output point cloud if $\sigma(\mathbf{x}_i) > \delta_t$ [S1, S2].

**Formula:**
The condition for point inclusion is:
$$ \sigma(\mathbf{x}) > \delta_t $$
Where:
- $\sigma(\mathbf{x})$ is the volume density at position $\mathbf{x}$ [S2].
- $\delta_t$ is the global density threshold [S2].

**Parameters:**
- $\delta_t$ (density threshold): A scalar value. Tested values in studies include 30, 150, and 300 [S2], with additional exploration in the range 0 to 200 [S1].

**Pitfalls and Edge Cases:**
- **Completeness vs. Accuracy Trade-off:** Increasing $\delta_t$ removes noise but also removes valid object points, leading to incomplete reconstruction (gaps) [S1, S2]. Low thresholds retain noise [S2].
- **Internal Points:** NeRF reconstructions contain points inside the object and under surfaces (e.g., under a plate) because points are sampled along camera rays to render the volume density field, unlike TLS/SLI which only capture the surface [S2]. These internal points have the biggest error values and negatively impact geometric accuracy metrics [S2].
- **Color Artifacts:** Low thresholds (e.g., $\delta_t=30$) may result in brighter object appearances due to noise points, which can indicate rays do not terminate within the object [S2]. However, these color differences do not affect the geometric reconstruction [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def density_threshold_filtering(nerf_model, camera_poses, delta_t, num_rays_per_camera=1000, num_samples_per_ray=128):
    """
    Extracts a point cloud from a NeRF by filtering density values.
    
    Args:
        nerf_model: A callable function sigma(x) that returns density at x.
        camera_poses: List of camera pose objects with a .position attribute.
        delta_t: Global density threshold scalar.
        num_rays_per_camera: Number of random rays to generate per camera.
        num_samples_per_ray: Number of points to sample along each ray.
        
    Returns:
        points: List of 3D coordinates (x, y, z) where density > delta_t.
    """
    points = []
    
    for pose in camera_poses:
        for _ in range(num_rays_per_camera):
            # Generate a random ray from the camera viewpoint
            origin = pose.position
            direction = random_unit_vector()
            
            for i in range(num_samples_per_ray):
                # Sample points along the ray
                t = i / (num_samples_per_ray - 1)
                sample_point = origin + t * direction
                
                # Evaluate density at the sample point
                density = nerf_model(sample_point)
                
                # Apply threshold
                if density > delta_t:
                    points.append(sample_point)
                    
    return points

def random_unit_vector():
    # Standard uniform sampling on a unit sphere [G]
    theta = random.uniform(0, 2 * math.pi)
    phi = math.acos(2 * random.uniform(-1, 1) - 1)
    return (math.sin(phi) * math.cos(theta), math.sin(phi) * math.sin(theta), math.cos(phi))
```

## Subtopics

### [NeRF Accumulation Map Thresholding](18589-nerf-accumulation-map-thresholding.md)
A post-processing method that extracts volumetric structures from NeRF rendering by thresholding the accumulated transmittance map. It differs from Density Threshold Filtering by operating on accumulated ray values rather than the raw density field.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Higher thresholds ($\delta_t$) improve accuracy by removing noise but decrease completeness, particularly in thin structures like canals and roads [S1]. For example, increasing the threshold from 0 to 200 causes a clear decrease in completeness [S1].
- **Strengths:** Simple to implement; effective at removing outliers and noise from NeRF point clouds [S1, S2].
- **Limitations:** Cannot distinguish between surface points and internal volume points; internal points remain in the cloud and degrade accuracy metrics [S2]. The choice of $\delta_t$ is critical and requires tuning [S2].
- **When to use:** When extracting a point cloud from a NeRF for geometric evaluation or comparison with surface-based methods (e.g., TLS, COLMAP) [S1, S2].
- **When not to use:** Not given in the sources.

## Background
Density Threshold Filtering was introduced as a post-processing step for extracting point clouds from NeRF-based volume rendering methods, specifically Mega-NeRF, Block-NeRF, and DVGO [S1]. It addresses the challenge of obtaining geometrically accurate surface points from the continuous volumetric representation provided by NeRFs [S2]. The method is analogous to filtering techniques in classical Multi-View Stereo (MVS) approaches, where accuracy increases by removing incorrect points, but completeness decreases as accurate points are also removed [S1]. Unlike TLS and SLI, which capture only the outer surface, NeRFs infer a continuous volumetric representation, resulting in internal points that negatively impact geometric accuracy [S2].

## Sources
[S1] Leveraging Neural Radiance Fields for Large-Scale 3D Reconstruction from Aerial Imagery, https://doi.org/10.3390/rs16244655, fetched 2026-10-26
[S2] GEOMETRIC ACCURACY ANALYSIS BETWEEN NEURAL RADIANCE FIELDS (NERFS) AND TERRESTRIAL LASER SCANNING (TLS), https://doi.org/10.5194/isprs-archives-xlviii-1-w3-2023-153-2023, fetched 2026-10-29
