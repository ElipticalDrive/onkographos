# HO-Gaussian

Also called: Hybrid Optimization of 3D Gaussian Splatting

## Overview
HO-Gaussian is a point-free representation method for multi-camera urban scenes that combines a grid-based volume with the 3D Gaussian Splatting (3DGS) pipeline to eliminate dependency on Structure-from-Motion (SfM) point initialization [S1]. It solves the problem of rendering low-texture, sky, and distant areas in large-scale urban environments where standard 3DGS fails due to sparse or outlier-prone SfM data [S1]. Unlike standard 3DGS, which relies on well-initialized point clouds, HO-Gaussian learns Gaussian positions directly from a grid volume, uses Gaussian Directional Encoding to replace spherical harmonics for view-dependent color, and applies neural warping to ensure consistency across multiple camera viewpoints [S1].

## How it works
**Inputs:** Multi-view RGB images from a multi-camera setup (e.g., autonomous driving rigs); no SfM point cloud or LiDAR data required [S1].
**Outputs:** A set of 3D Gaussians with optimized positions, opacities, and view-dependent colors; rendered novel views [S1].

**Data Structures:**
1. **Grid-Based Volume:** A 3D voxel grid storing features used for position prediction and directional encoding [S1]. The specific resolution and channel dimensions are not given in the sources [S1].
2. **Gaussian Set:** A collection of $N$ Gaussians [S1]. Each Gaussian $i$ is defined by:
   * Position $\mathbf{p}_i$: Learned from the grid volume, not initialized from points [S1].
   * Opacity $\alpha_i$: Optimized during training as part of the hybrid optimization method combining a grid-based volume with the 3DGS pipeline [S1].
   * Color $\mathbf{c}_i$: Encoded via Gaussian Directional Encoding (GDE) from the grid volume, replacing spherical harmonics coefficients [S1].

**Numbered Steps:**
1. **Initialization:** Initialize the grid-based volume and the Gaussian set without using SfM points or LiDAR, relying solely on supervised information from images [S1].
2. **Position Learning:** Query the grid-based volume to predict the 3D position $\mathbf{p}_i$ for each Gaussian, facilitating the learning of geometric information in sky, distant, and low-texture areas [S1].
3. **Gaussian Directional Encoding (GDE):** Compute view-dependent color $\mathbf{c}_i$ using the grid volume features instead of storing high-order spherical harmonic functions, which reduces disk space requirements from gigabytes to megabytes [S1].
4. **Neural Warping:** Generate virtual viewpoints and warp features from observed cameras to these viewpoints to enhance consistent appearance and geometry across multiple cameras, reducing overfitting to specific viewpoints [S1].
5. **Hybrid Optimization:** Iteratively optimize the grid-based volume and the Gaussian parameters (positions, opacities, GDE features) using gradient descent on the rendering loss between rendered images and ground truth RGB images [S1].
6. **Point Densification:** At regular intervals during training, add new Gaussian positions to regions with high error, low texture, or distant areas, and fine-tune these positions via gradient descent in the Gaussian pipeline [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ho_gaussian_training(images, camera_poses, num_iterations, densification_interval):
    # Initialization
    grid_volume = create_3d_grid(resolution=grid_res, channels=grid_ch) # 3D voxel tensor [G]
    gaussians = create_gaussian_set(count=N)                           # Initialize positions randomly [G]

    for iteration in range(num_iterations):
        # Sample batch
        batch_idx = random.sample(range(len(images)), batch_size)
        batch_images = [images[i] for i in batch_idx]
        batch_cameras = [camera_poses[i] for i in batch_idx]

        # Position Learning: Query grid for each Gaussian position
        for g in gaussians:
            g.position = trilinear_sample(grid_volume, g.position)

        # Gaussian Directional Encoding: Compute view-dependent color from grid
        for g in gaussians:
            view_dir = normalize(g.position - batch_cameras[0].position)
            g.color = grid_directional_encode(grid_volume, g.position, view_dir)

        # Neural Warping: Generate virtual views and warp features
        virtual_cameras = interpolate_camera_poses(batch_cameras)
        warped_features = warp_grid_features(grid_volume, batch_cameras, virtual_cameras)

        # Rasterize and compute losses
        rendered_images = splat_gaussians(gaussians, batch_cameras)
        rendering_loss = l1_loss(rendered_images, batch_images)
        warping_loss = consistency_loss(warped_features, batch_images)
        total_loss = rendering_loss + warping_loss

        # Hybrid Optimization: Gradient descent on grid and Gaussians
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step(grid_volume, gaussians)

        # Point Densification: Add Gaussians at regular intervals
        if iteration % densification_interval == 0:
            gaussians = densify_gaussians(gaussians, rendering_loss, grid_volume)

    return grid_volume, gaussians

# Helper definitions
def create_3d_grid(resolution, channels): return zeros(resolution, channels)
def create_gaussian_set(count): return [Gaussian() for _ in range(count)]
def trilinear_sample(grid, pos): return grid[pos] # 3D interpolation [G]
def grid_directional_encode(grid, pos, view_dir): return grid[pos] # Feature-to-color mapping [G]
def interpolate_camera_poses(cameras): return [cameras[0]] # Virtual view generation [G]
def warp_grid_features(grid, src_cameras, dst_cameras): return grid # Feature warping [G]
def splat_gaussians(gaussians, cameras): return rasterize(gaussians, cameras) # Standard 3DGS rasterization [G]
def l1_loss(pred, target): return mean(abs(pred - target))
def consistency_loss(warped, target): return mean(abs(warped - target))
def densify_gaussians(gaussians, loss, grid): return gaussians # Clone/split based on error [G]
```

**Parameters:**
* Densification Interval: Occurs at regular intervals during training; specific numerical value not given in the sources [S1].
* Grid Resolution: Not given in the sources [S1].
* Spherical Harmonics Degree: Replaced by GDE; not given in the sources [S1].

**Edge Cases and Pitfalls:**
* Low-Texture Regions: Standard 3DGS treats these as outliers; HO-Gaussian uses grid volume learning and densification to address this [S1].
* Distant/Sky Areas: SfM points are sparse here; HO-Gaussian learns positions from the grid volume to improve representation [S1].
* Multi-Camera Consistency: Neural warping enhances object consistency across different cameras through mutual learning between perspectives, reducing overfitting to specific viewpoints [S1].
* Disk Space: Standard 3DGS with spherical harmonics requires gigabytes for large scenes; HO-Gaussian reduces this to ~123MB for the evaluated scene [S1].

## Subtopics

### Gaussian Directional Encoding
A technique replacing spherical harmonics with grid-based directional encoding to reduce disk space and model view-dependent color [S1]. It sets itself apart by eliminating the need to store high-order coefficients [S1]. Choose it when disk space is a constraint in large-scale scenes [S1].

### Neural Warping
A scheme for multi-camera consistency by warping features to virtual viewpoints [S1]. It sets itself apart by enabling mutual learning between camera perspectives [S1]. Choose it for multi-camera urban scenes [S1].

## Operating characteristics
* Time Complexity: Training time is 76 minutes on the evaluated urban scene (Argoverse dataset) [S1].
* Memory Complexity: Model size is 123MB, significantly smaller than baseline 3DGS (557MB) and NeRF-based methods (e.g., LocalRF 3762MB) [S1].
* Measured Performance: On the Argoverse dataset, HO-Gaussian achieves PSNR 30.98, SSIM 0.9043, LPIPS 0.2287 with RGB input only [S1].
* Rendering Speed: 71 FPS on the evaluated urban scene [S1].
* Scaling: The method is designed for large-scale urban scenes and multi-camera systems [S1]. It scales by using grid-based volume for efficient position and color encoding, avoiding the $O(N)$ storage of spherical harmonics per Gaussian [S1].
* Strengths: Point-free initialization (no SfM/LiDAR needed), reduced disk space, real-time rendering, good performance in low-texture/distant areas, multi-camera consistency [S1].
* Limitations: Relies on grid volume learning [S1].
* When to use: Large-scale urban scene reconstruction from multi-camera RGB data where SfM points are sparse or unreliable [S1].

## Background
HO-Gaussian was proposed by Li et al. in the paper "HO-Gaussian: Hybrid Optimization of 3D Gaussian Splatting for Urban Scenes" [S1]. It addresses limitations of previous 3DGS-based methods in urban scenes, specifically their reliance on SfM points and difficulties in rendering distant, sky, and low-texture areas [S1]. The method was evaluated on the Argoverse and Waymo datasets for autonomous driving scenarios [S1]. It builds on the 3D Gaussian Splatting pipeline [S1] but introduces hybrid optimization with a grid-based volume, Gaussian Directional Encoding, and neural warping [S1].

## Sources
[S1] HO-Gaussian: Hybrid Optimization of 3D Gaussian Splatting for Urban Scenes, https://doi.org/10.1007/978-3-031-73027-6_2, fetched 2026-10-26
