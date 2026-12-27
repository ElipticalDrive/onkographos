# Depth to 3D Points Conversion

Also called: 3D Point Cloud Generation from Depth

## Overview
This method converts a 2D depth map and associated pseudo-focal lengths into a 3D point cloud in absolute coordinates by back-projecting each pixel into 3D space [S1, unofficial]. It solves the problem of generating a 3D point cloud from depth images available in a training set to estimate scene geometry [S2]. Unlike sibling methods that rely on explicit mesh extraction or virtual laser scans, this approach directly unprojects per-pixel depth into 3D space, preserving geometry alongside appearance [S1, 16278-virtual-laser-scan-for-point-cloud-generation.md, unofficial].

## How it works
**Inputs:**
- `depth`: Depth map tensor of shape $(B, H, W)$ or $(B, H, W, n)$, where $B$ is batch size, $H$ is height, and $W$ is width [S1, unofficial].
- `pseudo_focal`: Pseudo-focal lengths tensor of shape $[B, H, W]$, $[B, 2, H, W]$, or $[B, 1, H, W]$ [S1, unofficial].
- `pp` (optional): Principal point coordinates $(c_x, c_y)$. If `None`, the image center is assumed [S1, unofficial].

**Outputs:**
- `points`: A 3D point cloud tensor of shape $(B, H, W, 3)$, where the last dimension contains $(x, y, z)$ coordinates [S1, unofficial].

**Data Structures:**
- Grid coordinates `grid_x`, `grid_y`: 2D tensors of shape $(H, W)$ representing pixel column and row indices, respectively [S1, unofficial].

**Steps:**
1. **Generate Grid Coordinates:** Create 2D grids `grid_x` and `grid_y` of shape $(H, W)$ where `grid_x[i, j] = j` and `grid_y[i, j] = i` for $i \in [0, H-1], j \in [0, W-1]$ [S1, unofficial].
2. **Adjust for Principal Point:** Subtract the principal point from the grid coordinates [S1, unofficial]. If `pp` is provided, subtract `pp[0]` from `grid_x` and `pp[1]` from `grid_y` [S1, unofficial]. If `pp` is `None`, subtract $(W-1)/2$ from `grid_x` and $(H-1)/2$ from `grid_y` [S1, unofficial]. Let the adjusted coordinates be $u$ and $v$ [S1, unofficial].
3. **Extract Focal Lengths:** Extract pseudo-focal lengths $f_x$ and $f_y$ from `pseudo_focal` [S1, unofficial]. If `pseudo_focal` has shape $[B, 1, H, W]$, $f_x = f_y = \text{pseudo\_focal}$ [S1, unofficial]. If it has shape $[B, 2, H, W]$, $f_x = \text{pseudo\_focal}[:, 0, :, :]$ and $f_y = \text{pseudo\_focal}[:, 1, :, :]$ [S1, unofficial]. If it has shape $[B, H, W]$, $f_x = f_y = \text{pseudo\_focal}$ [S1, unofficial].
4. **Compute 3D Coordinates:** For each pixel, compute the 3D coordinates $(x, y, z)$ using the depth value $d$ and adjusted coordinates $u, v$:
   $$x = d \cdot \frac{u}{f_x}$$
   $$y = d \cdot \frac{v}{f_y}$$
   $$z = d$$
   [S1, unofficial].
5. **Aggregate:** Stack the computed $(x, y, z)$ values to form the output point cloud tensor [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def depth_to_3d_points(depth: torch.Tensor, pseudo_focal: torch.Tensor, pp: tuple = None) -> torch.Tensor:
    """
    Converts a depth map to a 3D point cloud.
    
    Args:
        depth: Tensor of shape (B, H, W) or (B, H, W, n).
        pseudo_focal: Tensor of shape [B, H, W], [B, 2, H, W], or [B, 1, H, W].
        pp: Optional tuple (cx, cy) for principal point. If None, image center is used.
        
    Returns:
        points: Tensor of shape (B, H, W, 3).
    """
    B, H, W = depth.shape[:3]
    
    # Step 1: Generate grid coordinates
    j_indices = torch.arange(W, device=depth.device).float()
    i_indices = torch.arange(H, device=depth.device).float()
    grid_x, grid_y = torch.meshgrid(j_indices, i_indices, indexing='ij')
    
    # Step 2: Adjust for principal point
    if pp is None:
        cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    else:
        cx, cy = pp
    u = grid_x - cx
    v = grid_y - cy
    
    # Step 3: Extract focal lengths
    if pseudo_focal.dim() == 4:
        if pseudo_focal.shape[1] == 2:
            fx = pseudo_focal[:, 0, :, :]
            fy = pseudo_focal[:, 1, :, :]
        else:
            # Shape [B, 1, H, W]
            fx = pseudo_focal.squeeze(1)
            fy = fx
    else:
        # Shape [B, H, W]
        fx = pseudo_focal
        fy = fx
        
    # Step 4: Compute 3D coordinates
    # depth shape: (B, H, W) or (B, H, W, n) -> use first channel if n > 1
    d = depth[..., 0] if depth.dim() == 4 else depth
    x = d * (u / fx)
    y = d * (v / fy)
    z = d
    
    # Step 5: Stack into (B, H, W, 3)
    points = torch.stack([x, y, z], dim=-1)
    
    return points
```

**Parameters:**
- `depth`: Depth map values. Typical values depend on the scene scale [G].
- `pseudo_focal`: Pseudo-focal lengths [S1, unofficial].
- `pp`: Principal point. Default is image center [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Focal Length:** Division by zero if `pseudo_focal` is zero. Guard against this [G].
- **Invalid Depth:** Depth values of zero or negative infinity should be handled, typically by masking out invalid points [G].
- **Coordinate System:** The resulting coordinates are in the camera coordinate system (Z forward, X right, Y down or up depending on convention) [G]. The formula assumes a standard pinhole camera model where $z$ is the depth along the optical axis [S1, unofficial].

## Subtopics

### [Depth Map to Absolute Camera Coordinates](7984-depth-map-to-absolute-camera-coordinates.md)
This method converts a 2D depth map and associated camera parameters into a 3D point cloud in absolute world coordinates by back-projecting each pixel into 3D space. It solves the problem of converting 2D rasterized depth and color images into a 3D point cloud using camera intrinsics and extrinsics. Unlike sibling methods that rely on explicit mesh extraction or virtual laser scans, this approach directly unprojects per-pixel depth and RGB color into 3D space, preserving geometry alongside appearance.

### [Point Cloud Generation and Refinement](8042-point-cloud-generation-and-refinement.md)
An offline process that generates and refines a 3D point cloud from a subset of training images to improve depth estimation accuracy for novel views in neural rendering. It differs from standard Multi-View Stereo (MVS) by iteratively validating points against ground-truth depth from adjacent views, allowing it to generate a denser, more accurate point cloud for similar computational time, which leads to higher rendering quality (PSNR).

### [Global Scene Point Cloud Construction](8454-global-scene-point-cloud-construction.md)
Global Scene Point Cloud Construction aggregates metric depth maps from multiple calibrated views into a unified 3D point cloud in world coordinates. It solves the redundancy and inconsistency of primitives that arise when unprojecting overlapping depth maps independently. It differs from [Depth to 3D Points Conversion](7929-depth-to-3d-points-conversion.md) by handling multi-view accumulation and cleaning, and from [Point Cloud Generation and Refinement](8042-point-cloud-generation-and-refinement.md) by focusing on the initial assembly and noise removal.

### [Fixed-size initialization from RGB-D backprojection](10155-fixed-size-initialization-from-rgb-d-backprojection.md)
This method converts rendered canonical radiance fields (color and depth maps) into 3D point clouds for explicit geometry extraction. It serves as a bridge between implicit neural representations and explicit mesh-based simulation inputs.

### [Voxel Initialization via PI3](19123-voxel-initialization-via-pi3.md)
Voxel Initialization via PI3 establishes a geometrically accurate Signed Distance Field (SDF) prior for volume rendering or reconstruction tasks using unposed images. It initializes sparse voxel grids by leveraging the PI3 visual geometry model to estimate 3D points in world coordinates, transforming these points to ground truth camera poses via Umeyama’s method, and allocating voxels with SDF values computed from the minimum distance to the transformed points. It differs from sibling methods like [Depth Map to Absolute Camera Coordinates](7984-depth-map-to-absolute-camera-coordinates.md) by explicitly handling camera pose misalignment through Umeyama’s alignment and relying on PI3’s world-coordinate estimates rather than direct backprojection from known poses.

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N = B \times H \times W$, as each pixel is processed independently [G].
- **Memory Complexity:** $O(N)$ to store the input depth map and output point cloud [G].
- **Strengths:** Simple, fast, and preserves per-pixel color information if combined with RGB images. Suitable for generating initial point clouds for neural rendering or 3D reconstruction [G].
- **Limitations:** Produces noisy points in textureless or occluded regions. Does not handle multi-view consistency or noise filtering inherently [G]. Requires accurate depth and camera parameters [G].
- **When to Use:** When a quick 3D point cloud from a single depth map is needed, or as an initialization step for more complex algorithms [G].
- **When Not to Use:** When high-quality, clean, and consistent 3D geometry is required without further processing, or when camera parameters are unknown or inaccurate [G].

## Background
The method is used in neural radiance field (NeRF) training pipelines to generate point clouds from training set depth images for surface-based sampling [S2]. It is referenced in literature on improving NeRFs using near-surface sampling, where point clouds generated from training set depth images are used to guide sampling strategies [S2].

## Sources
[S1] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S2] Improving Neural Radiance Fields Using Near-Surface Sampling with Point Cloud Generation, https://link.springer.com/article/10.1007/s11063-024-11654-5, fetched 2026-10-30
