# Voxel Aggregation Methods
## Overview
Voxel aggregation methods determine the final pixel color and properties by combining voxel values along a ray cast from the camera [S1, unofficial]. They solve the problem of mapping 3D volumetric data to a 2D image while maintaining differentiability with respect to the voxel inputs, enabling gradient-based optimization in differentiable rendering pipelines [S1, unofficial]. Unlike sibling methods such as [Pixel Intensity Evaluation with Scene Aggregates](10890-pixel-intensity-evaluation-with-scene-aggregates.md) or [X-Ray Volume Rendering](11336-x-ray-volume-rendering.md), these methods explicitly traverse the voxel grid along viewing rays to accumulate or select values [S1, unofficial].

## How it works
**Inputs:** Voxel grid storing per-voxel attributes (occupancy probability, SDF, color, opacity) and camera parameters (origin, direction) [G].
**Outputs:** Pixel color, opacity, depth, and optionally normals [G].
**Data structures:** 3D array for voxel grid; ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].

The general process involves casting a ray from each pixel through the voxel grid and applying a specific aggregation function to the sampled voxels [G].

### 1. Occupancy Probability (Max)
Yan et al. [7] associate an occupancy probability with each pixel [S1, unofficial].
1. Cast a ray from the pixel.
2. Sample all voxels intersected by the ray [S1, unofficial].
3. Compute the pixel value as the maximum occupancy probability among the sampled voxels [S1, unofficial].
$$ C_{\text{pixel}} = \max_{v \in \text{ray}} P_{\text{occ}}(v) $$
Where $P_{\text{occ}}(v)$ is the occupancy probability of voxel $v$ [S1, unofficial].

### 2. Depth and Color Probability (Tulsiani et al.)
Tulsiani et al. [29] compute the probability that a ray stops at a certain distance, allowing rendering of depth maps, color images, and foreground masks [S1, unofficial].
1. Cast a ray.
2. For each voxel $v$ at distance $d_v$ with opacity $\alpha_v$, compute the probability that the ray terminates at $v$ [S1, unofficial].
3. Aggregate color and depth weighted by these termination probabilities [S1, unofficial].
This method extends simple max-aggregation by modeling the ray as a probabilistic event stopping at a specific depth [S1, unofficial].

### 3. Emission-Absorption Models (Henzler et al.)
Henzler et al. [30] introduce bidirectional emission-absorption (EA) light radiation models, in addition to visual hull (VH) and absorption-only (AO) models similar to Tulsiani et al. [S1, unofficial].
- **AO:** Standard volume rendering where light is absorbed.
- **EA:** Voxels can emit light, requiring integration of emission and absorption along the ray.
The EA model accounts for light emitted by materials alongside absorption, extending the AO and VH formulations [S1, unofficial].

### 4. Differentiable Ray Marching (Lombardi et al.)
Lombardi et al. [31] iteratively accumulate color and opacity probabilities along the ray [S1, unofficial].
1. Cast a ray.
2. Iterate through voxels $v_i$ along the ray [S1, unofficial].
3. Accumulate color $C$ and opacity $\alpha$:
   $$ C_{\text{accum}} = \sum_{i} c_i \alpha_i \prod_{j < i} (1 - \alpha_j) $$
   $$ \alpha_{\text{accum}} = \sum_{i} \alpha_i \prod_{j < i} (1 - \alpha_j) $$
4. **Pitfall/Guard:** Discard remaining voxels when cumulative opacity $\alpha_{\text{accum}}$ reaches a maximum threshold (e.g., 1.0) to prevent further impact on color and save computation [S1, unofficial].

### 5. SDF Surface Extraction (Jiang et al.)
Jiang et al. [32] handle voxels representing Signed Distance Functions (SDF) [S1, unofficial].
1. Cast a ray.
2. Locate the surface voxel $v_s$ closest to the camera (where SDF value is near zero) [S1, unofficial].
   - *Note:* Locating the surface point is not a differentiable operation [S1, unofficial].
3. Compute final pixel color as a weighted sum of the surface voxel and its neighboring voxels [S1, unofficial].
4. Compute normal vector $\mathbf{n}$ at the surface point based on voxel values around the surface point for shading [S1, unofficial].
   - *Note:* Although surface location is non-differentiable, the pixel color is differentiable with respect to the voxels around the surface point [S1, unofficial].

### Pseudocode: Differentiable Ray Marching (Lombardi et al.)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def aggregate_ray_march(voxel_grid, ray_origin, ray_direction, t_step, max_dist=100.0, alpha_threshold=0.99):
    """
    Aggregates voxel values along a ray using iterative accumulation.
    voxel_grid: 3D array of (color, opacity) tuples.
    ray_origin: (x, y, z)
    ray_direction: (dx, dy, dz) normalized.
    t_step: float, distance between consecutive samples.
    max_dist: float, maximum ray length to traverse.
    """
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    transmittance = 1.0
    t = 0.0

    while t < max_dist:
        # Compute world position
        pos = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
        # Sample voxel at pos, return (0,0) if out of bounds [G]
        color, opacity = sample_voxel(voxel_grid, pos)

        # Contribution of this voxel
        contribution = [c * opacity * transmittance for c in color]
        accumulated_color = [a + c for a, c in zip(accumulated_color, contribution)]
        accumulated_opacity += opacity * transmittance

        # Update transmittance
        transmittance *= (1.0 - opacity)

        # Early termination if cumulative opacity reaches threshold
        if accumulated_opacity >= alpha_threshold:
            break

        t += t_step

    return accumulated_color, accumulated_opacity

def sample_voxel(grid, pos):
    # Bounds check and nearest-neighbor lookup [G]
    if not (0 <= pos[0] < grid.shape[0] and 0 <= pos[1] < grid.shape[1] and 0 <= pos[2] < grid.shape[2]):
        return (0.0, 0.0)
    ix, iy, iz = int(pos[0]), int(pos[1]), int(pos[2])
    return grid[ix][iy][iz]
```

## Subtopics

### [StreamAgg](19823-streamagg.md)
A streaming dense voxel aggregation module that performs temporal warping of cached voxel features and aggregates them with current frame features to predict 3D occupancy. It aligns past voxel features to the current ego frame using motion-aware warping and rectifies interpolation artifacts introduced during warping or aggregation using adaptive residual refinement. It sets itself apart from sibling methods by propagating dense voxel features through a recurrent streaming buffer rather than relying solely on static spatial aggregation or query-based instance propagation.

### K-D Voxel Integration
A rendering integration technique using a K-D tree structure to aggregate point features, normals, and IST (Intensity/Signal Transmission) along ray segments for color modeling [S2]. For rendering integration, uniformly select $s$ points on the ray intersect interval (including endpoints) [S2]. Apply spline integration using the features of the selected points [S2]. For each selected point, use its K nearest neighbors (KNN) to interpolate features, normals, and IST [S2]. Calculate average point feature, average normal vector, and average IST for each segment [S2]. Use the average point feature, average normal vector, and average IST in the color modeling of the representative point [S2]. Parameters: K-D tree depth is 21 layers, containing up to $2^{21}$ (~2 million) points [S2]. Voxel layers for rendering use the bottom 4 non-leaf layers, and the 5th layer from the bottom is used only for point cloud growing [S2]. Integration sample counts $s$ are 8, 11, 16, 22, 22 for the 5 used layers from the bottom [S2]. KNN size for interpolation is $K=32$ [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Strengths:** Differentiable with respect to voxel inputs, enabling gradient-based optimization. Flexible support for various output types (depth, color, masks) [S1, unofficial].
- **Limitations:** Locating surface points (SDF methods) is non-differentiable, though gradients can be approximated via neighboring voxels [S1, unofficial].
- **When to use:** Differentiable rendering pipelines, neural rendering, and optimization tasks where gradients through the volume are required [S1, unofficial].

## Background
Originating from differentiable rendering research, these methods were developed to enable gradient-based optimization of 3D representations [S1, unofficial]. Key contributions include Yan et al. [7] for occupancy probability, Tulsiani et al. [29] for depth/color probability, Henzler et al. [30] for emission-absorption models, Lombardi et al. [31] for differentiable ray marching, and Jiang et al. [32] for SDF-based surface extraction [S1, unofficial].

## Sources
[S1] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
[S2] NeuralEditor: Editing Neural Radiance Fields via Manipulating Point Clouds, https://doi.org/10.1109/cvpr52729.2023.01197, fetched 2026-10-26
