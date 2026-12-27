# Coarse Rasterization

Also called: RasterizeCoarse

## Overview
Coarse Rasterization is a pre-filtering stage that projects 3D Gaussian ellipsoids to 2D bounding boxes in Normalized Device Coordinates (NDC) space and rasterizes them into bins to identify which points are visible to which pixels [S1, unofficial]. This reduces the number of points processed in the fine ray tracing stage [S1, unofficial].

## How it works
The method takes 3D Gaussian parameters and camera matrices as input, and outputs a mapping from image bins to the indices of Gaussians that overlap with those bins [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `points`: 3D centers of Gaussians, shape $(N, 3)$ in world space [S1, unofficial].
- `isigmas`: Inverse covariance matrices, shape $(N, 3, 3)$ [S1, unofficial].
- `R`: World-to-view rotation matrix, shape $(3, 3)$ [S1, unofficial].
- `T`: World-to-view translation vector, shape $(3,)$ [S1, unofficial].
- `K`: Camera intrinsic matrix, shape $(3, 3)$ [G].
- `image_size`: Output image dimensions $(H, W)$ [S1, unofficial].
- `thr`: Threshold parameter for bounding box calculation [S1, unofficial].
- `max_points_per_bin`: Integer limit on points per bin [S1, unofficial].
- `bin_size`: Grid cell size in pixels [G].

**Outputs:**
- `pixels_to_points_idx`: Tensor of shape $(B, BH, BW, M)$, where $B$ is batch size, $BH, BW$ are bin dimensions, and $M$ is `max_points_per_bin`. Type: `torch.int32` [S1, unofficial]. Stores indices of Gaussians assigned to each bin [S1, unofficial].

### Data Structures
- **Bins**: The image plane is divided into a grid of bins. The bin dimensions $(BH, BW)$ are derived from the image size and `bin_size` [G].
- **Bounding Boxes**: For each Gaussian, a 2D axis-aligned bounding box (AABB) is computed in NDC space [S1, unofficial].

### Steps
1. Compute camera center `C` in world space: `C = -inv(R^T) @ T` [S1, unofficial].
2. Translate points to camera space: `points = points + C` [S1, unofficial].
3. Transform points to NDC space using full projection and NDC transform [S1, unofficial].
4. Transform inverse covariance `isigmas` to camera space by rotating with the world-to-view rotation matrix [S1, unofficial].
5. Compute 2D bounding boxes for each Gaussian in the image plane based on the threshold `thr` and depth `z` [S1, unofficial].
6. Assign each Gaussian to overlapping bins and populate the output index tensor [S1, unofficial].

### Formulas
- Camera center: $C = -R^T T$ [S1, unofficial].
- Bounding box extent matrix: $\text{get} = -\ln(\text{thr}) \cdot M \cdot \Sigma_{2D}^{-1} \cdot M^T$ [S1, unofficial].
- Bounding box size: $\text{boxes} = \sqrt{\mathbf{1} \cdot \text{get}} \cdot z$ [S1, unofficial].
Where:
- $M$ is the $2 \times 2$ projection Jacobian scaling matrix containing focal lengths divided by depth [G].
- $\Sigma_{2D}^{-1}$ is the upper-left $2 \times 2$ block of the camera-space inverse covariance [S1, unofficial].
- $\mathbf{1}$ is a row vector of ones used to sum the diagonal extents [G].
- $z$ is the depth of the Gaussian in camera space [S1, unofficial].
- $\text{thr}$ is the coverage threshold [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def coarse_rasterization(points, isigmas, R, T, K, image_size, thr, max_points_per_bin, bin_size):
    """
    Coarse rasterization of 3D Gaussians.
    
    Args:
        points: (N, 3) World space centers.
        isigmas: (N, 3, 3) Inverse covariance matrices in world space.
        R: (3, 3) World-to-view rotation.
        T: (3,) World-to-view translation vector.
        K: (3, 3) Camera intrinsics.
        image_size: (H, W) Image dimensions.
        thr: Threshold for bounding box size.
        max_points_per_bin: Max points per bin.
        bin_size: Grid cell size in pixels.
        
    Returns:
        pixels_to_points_idx: (B, BH, BW, M) Tensor of point indices.
    """
    N = points.shape[0]
    H, W = image_size
    B = 1  # Batch size assumed 1 for this implementation
    
    # Handle pitfall: skip coarse stage if max_points_per_bin == -1
    if max_points_per_bin == -1:
        BH, BW = 1, 1
        M = N
        pixels_to_points_idx = torch.arange(N, dtype=torch.int32, device=points.device).unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(B, BH, BW, M)
        return pixels_to_points_idx

    # 1. Compute camera center C in world space
    C = -R.T @ T  # (3,)
    
    # 2. Translate points to camera space
    points_cam = points + C  # (N, 3)
    
    # 3. Transform points to NDC space
    # Standard view transform: P_view = R @ P_world + T
    # Since points_cam = points + C and C = -R^T T, R @ points_cam + T = R @ points
    points_view = R @ points.T + T.unsqueeze(1)  # (3, N)
    z = points_view[2, :]  # Depth (N,)
    
    # Perspective projection
    P_proj = K @ points_view  # (3, N)
    x_ndc = P_proj[0, :] / z  # (N,)
    y_ndc = P_proj[1, :] / z  # (N,)
    
    # 4. Transform inverse covariance to camera space
    isigmas_cam = R @ isigmas @ R.transpose(1, 2)  # (N, 3, 3)
    isigmas_2x2 = isigmas_cam[:, :2, :2]  # (N, 2, 2)
    
    # 5. Compute 2D bounding boxes
    # Extract covariance from inverse covariance
    cov_2x2 = torch.inverse(isigmas_2x2)  # (N, 2, 2)
    
    # Projection Jacobian M (diagonal scaling by focal length / depth)
    fx, fy = K[0, 0], K[1, 1]
    M_mat = torch.zeros(N, 2, 2, device=points.device)
    M_mat[:, 0, 0] = fx / z
    M_mat[:, 1, 1] = fy / z
    
    # get = -log(thr) * M @ inv(isigmas_2x2) @ M^T
    get = -torch.log(torch.tensor(thr, device=points.device)) * (M_mat @ cov_2x2 @ M_mat.transpose(1, 2))  # (N, 2, 2)
    
    # boxes = sqrt(ones @ get) * z
    ones_vec = torch.ones(1, 2, device=points.device)
    boxes = torch.sqrt(ones_vec @ get) * z.unsqueeze(1)  # (N, 2)
    
    # Convert NDC to pixel coordinates
    x_pix = (x_ndc + 1) * 0.5 * W  # (N,)
    y_pix = (y_ndc + 1) * 0.5 * H  # (N,)
    
    # Compute bounding box pixel extents
    x_min_pix = x_pix - boxes[:, 0]
    x_max_pix = x_pix + boxes[:, 0]
    y_min_pix = y_pix - boxes[:, 1]
    y_max_pix = y_pix + boxes[:, 1]
    
    # 6. Bin assignment
    BH = int(torch.ceil(torch.tensor(H / bin_size)))
    BW = int(torch.ceil(torch.tensor(W / bin_size)))
    M = max_points_per_bin
    
    pixels_to_points_idx = torch.full((B, BH, BW, M), -1, dtype=torch.int32, device=points.device)
    
    for i in range(N):
        if z[i] <= 0:
            continue
            
        # Determine bin range
        bx_min = max(0, int(x_min_pix[i] / bin_size))
        bx_max = min(BW - 1, int(x_max_pix[i] / bin_size))
        by_min = max(0, int(y_min_pix[i] / bin_size))
        by_max = min(BH - 1, int(y_max_pix[i] / bin_size))
        
        for by in range(by_min, by_max + 1):
            for bx in range(bx_min, bx_max + 1):
                for m in range(M):
                    if pixels_to_points_idx[0, by, bx, m] == -1:
                        pixels_to_points_idx[0, by, bx, m] = i
                        break
    
    return pixels_to_points_idx
```

### Parameters
- `max_points_per_bin`: Maximum number of points to store per bin. Default is `min(int(max(n_assign * 10, (points.shape[1]) / 10)), points.shape[1])` [S1, unofficial].
- `thr`: Threshold for bounding box calculation. Not given in the sources.
- `bin_size`: Grid cell size for binning. Not given in the sources.

### Edge Cases and Pitfalls
- If `max_points_per_bin == -1`, the coarse stage is skipped, and a dense index tensor is created mapping all points to all pixels, which is memory intensive [S1, unofficial].
- Degenerate Gaussians (behind the camera or with negative eigenvalues) must be filtered before this stage, as handled by the parent [2D Covariance Projection and Ellipse Axis Calculation](24804-2d-covariance-projection-and-ellipse-axis-calculation.md) [G].
- Precision loss may occur when computing `inv(isigmas_2x2)` for near-singular covariances; a small epsilon regularization should be applied [G].

## Operating characteristics
- **Time Complexity**: $O(N)$ for projection and bounding box calculation, plus $O(N \cdot K)$ for bin assignment where $K$ is the average number of overlapping bins per Gaussian [G].
- **Memory Complexity**: $O(BH \cdot BW \cdot M)$ for the output index tensor [G].
- **Strengths**: Significantly reduces the number of Gaussians processed in the fine stage by culling those that do not overlap with any pixel [S1, unofficial].
- **Limitations**: Memory intensive if `max_points_per_bin` is large or if the scene is dense [S1, unofficial].
- **When to use**: When rendering large scenes with many Gaussians to optimize the fine rasterization step [G].
- **When not to use**: When memory is constrained or the scene is very sparse [G].

## Background
Coarse Rasterization is part of the VoGE (Vectorized Object Gaussian Engine) library, an unofficial implementation of 3D Gaussian Splatting techniques [S1, unofficial]. It was developed to provide efficient rendering capabilities using PyTorch3D and CUDA extensions [S1, unofficial].

## Sources
[S1] Angtian/VoGE, https://github.com/Angtian/VoGE, fetched 2026-11-03 (unofficial)
