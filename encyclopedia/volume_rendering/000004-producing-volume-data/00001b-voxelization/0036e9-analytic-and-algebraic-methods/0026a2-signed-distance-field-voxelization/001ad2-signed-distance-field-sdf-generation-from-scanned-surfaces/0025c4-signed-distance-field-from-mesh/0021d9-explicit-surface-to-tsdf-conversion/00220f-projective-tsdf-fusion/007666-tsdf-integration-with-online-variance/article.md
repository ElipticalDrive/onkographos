# TSDF Integration with Online Variance

Also called: Running Average TSDF, Volumetric Fusion

## Overview
This method integrates depth observations into a Truncated Signed Distance Field (TSDF) grid while maintaining a running mean distance and sample variance per voxel to guide adaptive resolution [S1]. It differs from standard TSDF fusion by explicitly tracking the variance of signed distance observations to identify geometric complexity, allowing for memory-efficient voxel merging in smooth regions and higher resolution near boundaries [S1]. It builds on [Projective TSDF Fusion](2658-projective-tsdf-fusion.md) by adding statistical tracking to the integration process [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A sequence of calibrated depth images, a TSDF grid, and a truncation threshold $\tau$ [S1].
- **Output:** An updated TSDF grid where each active voxel stores a mean distance $D_i$, a weight $W_i$, and an accumulated sum of squared deviations $S_{2,i}$ [S1].

**Data Structures:**
Each voxel $i$ in the grid maintains the following fields:
- $D_i$: Current running mean signed distance [S1].
- $W_i$: Current accumulated weight (count of observations) [S1].
- $S_{2,i}$: Accumulated sum of squared deviations for variance calculation [S1].
- $k_i$: Number of observations, which equals $W_i$ when $w_k=1$ [S1].

**Parameters:**
- $\tau$: Truncation threshold. Not given in the sources.
- $w_k$: Confidence weight. Fixed to $1$ to simplify the computation of voxel-wise variance [S1].

**Steps:**
1. **Projection:** For each voxel center $\mathbf{x}$ in the active region, project it into the camera frame of the current depth image to obtain pixel coordinates $(u, v)$ [S1].
2. **Depth Retrieval:** Retrieve the measured depth $d$ at $(u, v)$ [S1]. If the pixel is invalid or occluded, skip the voxel [G].
3. **Signed Distance Calculation:** Compute the signed distance $d_k(\mathbf{x})$ for the current observation $k$:
   $$d_k(\mathbf{x}) = \text{clip}(d - \|\mathbf{x}\|, -\tau, \tau)$$
   where $\|\mathbf{x}\|$ is the distance from the camera origin to the voxel center along the viewing ray [S1].
4. **Mean and Weight Update:** Update the voxel's mean distance $D_i$ and weight $W_i$ using the confidence weight $w_k = 1$:
   $$D_i \leftarrow \frac{W_i D_i + w_k d_k(\mathbf{x})}{W_i + w_k}$$
   $$W_i \leftarrow W_i + w_k$$
   [S1].
5. **Variance Update:** Update the accumulated sum of squared deviations $S_{2,i}$ using Welford's online algorithm to ensure numerical stability and avoid storing full history [S1]:
   $$S_{2,i} \leftarrow S_{2,i} + (d_k(\mathbf{x}) - D_{i, \text{old}})(d_k(\mathbf{x}) - D_{i, \text{new}})$$
   where $D_{i, \text{old}}$ is the mean before the update and $D_{i, \text{new}}$ is the mean after the update [S1].
6. **Variance Computation:** The sample variance $\sigma_i^2$ is computed as:
   $$\sigma_i^2 = \frac{S_{2,i}}{k_i}$$
   where $k_i$ is the number of observations (equal to $W_i$ when $w_k=1$) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def update_voxel(mean_dist, weight, sum_sq_devs, voxel_center, camera_origin, depth_value, truncation_threshold):
    # 1. Compute distance from camera origin to voxel center along viewing ray
    ray_distance = math.sqrt(sum((c - o)**2 for c, o in zip(voxel_center, camera_origin)))
    
    # 2. Clip signed distance to truncation threshold
    signed_dist = max(-truncation_threshold, min(truncation_threshold, depth_value - ray_distance))
    
    # 3. Store old mean for Welford's update
    old_mean = mean_dist
    old_weight = weight
    confidence_weight = 1.0
    
    # 4. Update weight and mean
    new_weight = old_weight + confidence_weight
    new_mean = (old_weight * old_mean + confidence_weight * signed_dist) / new_weight
    
    # 5. Update accumulated sum of squared deviations (Welford's online algorithm)
    delta_old = signed_dist - old_mean
    delta_new = signed_dist - new_mean
    new_sum_sq_devs = sum_sq_devs + delta_old * delta_new
    
    return new_mean, new_weight, new_sum_sq_devs
```

**Edge Cases and Pitfalls:**
- **Numerical Stability:** Using Welford's algorithm is critical to avoid catastrophic cancellation when computing variance, especially with large numbers of observations [S1].
- **Invalid Depth:** Voxels corresponding to invalid depth pixels must be skipped to prevent corruption of the TSDF [G].
- **Initialization:** $D_i$ should be initialized to $0$ or a neutral value, and $S_{2,i}$ to $0$ for new voxels [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** The approach is sensor-agnostic, requiring no sensor-specific assumptions or noise parameters [S1]. It enables adaptive resolution by identifying high-variance regions (boundaries, noise) and low-variance regions (flat surfaces) [S1].
- **Limitations:** Requires storing additional state ($S_{2,i}$) per voxel [S1]. Adaptive resolution logic (merging/splitting) is not part of the integration step itself but relies on the computed variance [S1].

## Background
This method extends standard volumetric fusion techniques [Curless and Levoy 1996; Nießner et al. 2013] by incorporating online variance estimation [S1]. It was introduced in [S1] to enable adaptive resolution in 3D reconstruction, allowing for memory efficiency by merging voxels in smooth areas while preserving detail in complex regions. The variance computation uses Welford's algorithm [Welford 1962] for numerical stability [S1].

## Sources
[S1] Resolution Where It Counts: Hash-based GPU-Accelerated 3D ..., https://arxiv.org/abs/2511.21459, fetched 2026-10-29
