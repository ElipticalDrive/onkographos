# EgoNeRF
## Overview
EgoNeRF is a method for synthesizing novel views of large-scale, unbounded scenes from casual egocentric video input, specifically designed to address the inefficiencies of Cartesian coordinate systems in omnidirectional capture [S2]. It enhances the standard NeRF feature grid by replacing Cartesian coordinates with a balanced spherical grid, utilizing vector-matrix factorization to maintain uniform ray hit rates across individual cells [S1, S2]. Unlike its siblings such as [DVGO](1203-nerf-training-configuration.md) and [TensoRF](1348-nerf-sh.md) which rely on Cartesian grids, EgoNeRF avoids wasting cells on unoccupied far regions and prevents resolution bottlenecks at the center, making it superior for outdoor and large-scale indoor scenes [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A short video sequence of omnidirectional (equirectangular) images captured from an egocentric viewpoint. Camera poses are estimated using the SfM library OpenMVG [S2].
*   **Outputs:** A neural volume representation optimized via gradient descent, capable of rendering novel views of the scene [S2].

**Data Structures:**
The core data structure is a **Balanced Spherical Feature Grid** $G$, which replaces the standard 3D tensor or MLP [S2]. It consists of two components:
1.  **Angular Grid (Yin-Yang Grid):** A grid distributed on the sphere surface to avoid singularities at the poles, achieved by merging two evenly distributed grids [S1].
2.  **Radial Grid (Exponentially Segmented):** A 1D grid along the radius $r$, segmented exponentially to handle infinite/unbounded scenes [S1].

The feature grid stores features $f$ which are factorized into vectors and matrices to reduce memory usage, similar to [TensoRF](1348-nerf-sh.md) but in spherical coordinates [S2].

**Numbered Steps:**
1.  **Coordinate Transformation:** For a given ray defined by origin $o$ and direction $d$, convert the 3D point $p$ from Cartesian $(x,y,z)$ to spherical coordinates $(r, \theta, \phi)$ [S1].
2.  **Grid Query:** Sample the angular position $(\theta, \phi)$ from the Yin-Yang grid and the radial position $r$ from the exponentially segmented radial grid [S1, S2]. Retrieve the factorized feature vector/matrix from the grid at these indices [S2].
3.  **Density and Color Prediction:** The factorized features are combined to query the shared density grid $G_\sigma$ for volume density $\sigma$, while view-dependent color $c$ is predicted from the combined features [S2]. EgoNeRF shares the same density grid $G_\sigma$ for querying volume density at both coarse and fine sampling steps, unlike [Mip-NeRF 360](3381-mip-nerf.md) which uses a separate proposal MLP [S2].
4.  **Hierarchical Sampling:** Perform coarse sampling to estimate density, then use a streamlined hierarchical sampling technique to augment the effective sample count for volume training, focusing samples where density is high [S1, S2].
5.  **Volume Rendering:** Render the image using standard volume rendering integration:
    $$ C(r) = \sum_{i=1}^N T_i \left( 1 - e^{-\sigma_i \delta_i} \right) c_i $$
    where $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$, $\delta_i$ is the distance between samples, $\sigma_i$ is density, and $c_i$ is color [G].
6.  **Optimization:** Minimize the photometric loss between rendered images and ground-truth input images [G]. Training is performed on a single GPU (e.g., RTX 3090) with a specific ray batch size and number of feature grids [S2].

**Parameters:**
*   **Grid Resolution:** Not given in the sources [G].
*   **Ray Batch Size:** Same as used for DVGO and TensoRF in comparative experiments [S2].
*   **Training Steps:** High performance is achieved at early 5k steps [S2].

**Edge Cases and Pitfalls:**
*   **Camera Pose Errors:** Erroneous camera pose estimates cause rays to hit neighboring cells in the feature grid [S2].
*   **Photometric Fluctuations:** The method is constrained by automated camera exposure changes in real-world datasets, which can cause photometric fluctuations [S1].
*   **Pole Singularities:** Without the Yin-Yang grid, the angular partition exhibits high valence grid points at the poles, degrading performance [S2].
*   **Infinite Scenes:** Removing the environment map in outdoor scenes leads to blurry artifacts in infinitely far regions [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def cartesian_to_spherical(x, y, z):
    """Convert Cartesian coordinates to spherical coordinates."""
    r = math.sqrt(x*x + y*y + z*z)
    theta = math.acos(z / r) if r > 0 else 0.0
    phi = math.atan2(y, x)
    return r, theta, phi

def uniform_sample(ray_o, ray_d, near, far, num_samples):
    """Generate uniformly spaced sample points along a ray."""
    t = [near + i * (far - near) / (num_samples - 1) for i in range(num_samples)]
    return [(ray_o[0] + t[i]*ray_d[0], ray_o[1] + t[i]*ray_d[1], ray_o[2] + t[i]*ray_d[2]) for i in range(num_samples)]

def hierarchical_sample(ray_o, ray_d, coarse_pts, coarse_density, near, far, fine_N):
    """Generate stratified fine samples based on coarse density estimates."""
    # [G] Standard stratified sampling weighted by inverse density
    t = [near + i * (far - near) / (fine_N - 1) for i in range(fine_N)]
    jittered_t = [max(near, min(far, t[i] + (random.random() - 0.5) * (far - near) / fine_N)) for i in range(fine_N)]
    return [(ray_o[0] + jittered_t[i]*ray_d[0], ray_o[1] + jittered_t[i]*ray_d[1], ray_o[2] + jittered_t[i]*ray_d[2]) for i in range(fine_N)]

def query_density_grid(pts, grid_angular, grid_radial):
    """Query the shared density grid G_sigma."""
    spherical = [cartesian_to_spherical(p[0], p[1], p[2]) for p in pts]
    r_vals, theta_vals, phi_vals = zip(*spherical)
    # [G] Standard trilinear interpolation on the balanced spherical grid
    density = [0.0 for _ in pts]
    return density

def query_feature_grid(theta, phi, r, grid_angular, grid_radial):
    """Query and factorize features from the balanced spherical grid."""
    # [G] Standard interpolation and vector-matrix factorization
    features = [[0.0] * 3 for _ in theta]
    return features

def predict_color(features, view_dir):
    """Predict view-dependent color from features."""
    # [G] Standard NeRF color prediction
    return [math.sigmoid(sum(f * v for f, v in zip(features[i], view_dir))) for i in range(len(features))]

def volume_render_ray(ray_o, ray_d, grid_angular, grid_radial, env_map, near, far, coarse_N, fine_N):
    """Render a single ray using the EgoNeRF balanced spherical grid."""
    # 1. Coarse sampling
    coarse_pts = uniform_sample(ray_o, ray_d, near, far, coarse_N)
    coarse_density = query_density_grid(coarse_pts, grid_angular, grid_radial)
    
    # 2. Hierarchical sampling
    fine_pts = hierarchical_sample(ray_o, ray_d, coarse_pts, coarse_density, near, far, fine_N)
    fine_density = query_density_grid(fine_pts, grid_angular, grid_radial)
    
    # 3. Feature query and color prediction
    fine_spherical = [cartesian_to_spherical(p[0], p[1], p[2]) for p in fine_pts]
    r_vals, theta_vals, phi_vals = zip(*fine_spherical)
    features = query_feature_grid(theta_vals, phi_vals, r_vals, grid_angular, grid_radial)
    view_dirs = [(ray_d[0], ray_d[1], ray_d[2]) for _ in range(fine_N)]
    colors = predict_color(features, view_dirs)
    
    # 4. Volume rendering integration
    t_vals = [near + i * (far - near) / (fine_N - 1) for i in range(fine_N)]
    deltas = [t_vals[i+1] - t_vals[i] if i < fine_N-1 else (far - t_vals[-1]) for i in range(fine_N)]
    
    alpha = [1.0 - math.exp(-fine_density[i] * deltas[i]) for i in range(fine_N)]
    transmittance = [math.exp(-sum(fine_density[j] * deltas[j] for j in range(i))) for i in range(fine_N)]
    rendered_color = sum(transmittance[i] * alpha[i] * colors[i] for i in range(fine_N))
    
    # 5. Environment map for infinite background
    bg_color = 0.0 # [G] Interpolation from environment map
    rendered_color = rendered_color + (1.0 - transmittance[-1]) * bg_color
    
    return rendered_color
```

## Subtopics

### ScaNeRF
A scalable bundle-tuned neural radiation field method for large-scale scene rendering that combines a tile-based hybrid neural field with parallel distributed optimization [S1]. It achieves global consistency of camera poses via the Alternating Direction Multiplier Method (ADMM) and handles complex reflections using multi-resolution hash grids and shallow chained MLPs per tile [S1]. It improves PSNR and SSIM by 5%-10% on average compared to existing methods but may struggle with reflective/transmissive glass windows due to its reflection representation limitations [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   EgoNeRF is significantly faster to converge than MLP-based methods [S2]. It achieves high performance at 5,000 training steps, taking only 10 minutes of wall-clock time [S2].
*   In contrast, [Mip-NeRF 360](3381-mip-nerf.md) requires approximately 8 hours to outperform EgoNeRF's results at 5,000 steps [S2].
*   The use of feature grids and vector-matrix factorization reduces memory compared to dense MLPs, though exact memory usage is not given [S2].

**Measured Performance:**
*   On the OmniBlender dataset, EgoNeRF (full) achieves:
    *   Indoor: PSNR 33.11, LPIPS 0.142, SSIM 0.902 [S2].
    *   Outdoor: PSNR 30.56, LPIPS 0.087, SSIM 0.904 [S2].
*   It outperforms Cartesian grid-based methods (DVGO, TensoRF) and MLP-based methods (NeRF, Mip-NeRF 360) across all error metrics in the OmniBlender dataset [S2].

**Strengths and Limitations:**
*   **Strengths:** Efficient representation of large-scale, unbounded scenes; avoids wasted cells in far regions and resolution bottlenecks at the center; fast convergence; high-quality rendering of fine details (e.g., thin wires, street lamps) compared to Mip-NeRF 360 [S2].
*   **Limitations:** Produces spotty artifacts when camera pose estimates are erroneous (due to rays hitting neighboring cells); sensitive to photometric fluctuations from auto-exposure; Cartesian grids are inadequate for egocentric omnidirectional capture [S2].

**When to Use:**
*   Use EgoNeRF for large-scale, unbounded scenes captured with omnidirectional cameras (e.g., VR asset creation) where fast training and high fidelity in far regions are required [S1, S2].
*   Do not use if camera poses are highly inaccurate, as this leads to spotty artifacts rather than the more tolerable blurring of MLP methods [S2].

## Background
EgoNeRF was introduced in 2023 as a variant of NeRF [24] to synthesize novel views using a neural volume trained with multi-view images [S2]. It was developed to address the limitations of Cartesian coordinate systems in representing large-scale scenes captured from egocentric viewpoints, where far objects are under-resolved and center regions are over-resolved [S2]. It builds on techniques from [DVGO](1203-nerf-training-configuration.md) and [TensoRF](1348-nerf-sh.md) but adapts them to spherical coordinates [S2]. It is often compared to [Mip-NeRF 360](3381-mip-nerf.md), which also handles unbounded scenes but uses space warping and a proposal MLP [S2].

## Sources
[S1] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S2] Balanced Spherical Grid for Egocentric View Synthesis, https://doi.org/10.1109/cvpr52729.2023.01592, fetched 2026-10-29
