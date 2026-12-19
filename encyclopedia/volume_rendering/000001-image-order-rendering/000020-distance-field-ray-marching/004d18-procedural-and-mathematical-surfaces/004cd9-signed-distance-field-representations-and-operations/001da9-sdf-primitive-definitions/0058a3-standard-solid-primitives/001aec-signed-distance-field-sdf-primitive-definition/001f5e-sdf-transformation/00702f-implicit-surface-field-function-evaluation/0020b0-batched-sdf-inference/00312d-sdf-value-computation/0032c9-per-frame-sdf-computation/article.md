# Per-Frame SDF Computation


## Overview
Per-Frame SDF Computation calculates the signed distance function (SDF) and RGB color for a set of 3D points by projecting them into a single camera view and comparing their projected depth against a reference depth map [S1, unofficial].

## How it works
**Inputs:**
- `points`: A tensor of shape $(N, 3)$ containing 3D coordinates [S1, unofficial].
- `full_proj_transform`: A $4 \times 4$ matrix mapping world coordinates to clip space [S1, unofficial].
- `depth_map`: A 2D tensor of shape $(H, W)$ containing reference depth values [S1, unofficial].
- `rgb_map`: A 2D tensor of shape $(H, W, 3)$ containing reference RGB colors [S1, unofficial].
- `inv_contraction`: Optional flag or function indicating if the space is contracted, used in Unbounded TSDF Fusion [S1, unofficial].

**Outputs:**
- `sdf`: A tensor of shape $(N, 1)$ containing signed distance values [S1, unofficial].
- `rgb`: A tensor of shape $(N, 3)$ containing sampled RGB colors [S1, unofficial].
- `mask`: A boolean tensor of shape $(N, 1)$ indicating valid projections [S1, unofficial].

**Data Structures:**
- Points, depth, RGB, and masks are stored as floating-point or boolean tensors [G].

**Steps:**
1. Homogenize `points` by appending a column of ones to form homogeneous coordinates $(x, y, z, 1)$ [S1, unofficial].
2. Multiply homogeneous points by `full_proj_transform` to obtain clip space coordinates $(x_c, y_c, z_c, w_c)$ [S1, unofficial].
3. Extract $z_{proj} = z_c$ and compute pixel coordinates by dividing $x_c$ and $y_c$ by $z_{proj}$ [S1, unofficial].
4. Create a projection mask where $-1 \le u \le 1$, $-1 \le v \le 1$, and $z_{proj} > 0$ [S1, unofficial].
5. Sample `depth_map` at $(u, v)$ using bilinear interpolation with border padding, reshaping to $(N, 1)$ [S1, unofficial].
6. Sample `rgb_map` at $(u, v)$ using bilinear interpolation with border padding, reshaping to $(N, 3)$ [S1, unofficial].
7. Compute $\text{SDF} = d_{\text{sampled}} - z_{proj}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_sdf_perframe(points, full_proj_transform, depth_map, rgb_map):
    # points: (N, 3), full_proj_transform: (4, 4)
    # depth_map: (H, W), rgb_map: (H, W, 3)
    N = points.shape[0]
    
    # 1. Homogenize
    ones = np.ones((N, 1))
    points_homo = np.hstack([points, ones])  # (N, 4)
    
    # 2. Clip space projection
    clip_coords = points_homo @ full_proj_transform.T  # (N, 4)
    x_c, y_c, z_c, w_c = clip_coords[:, 0], clip_coords[:, 1], clip_coords[:, 2], clip_coords[:, 3]
    
    # 3. Perspective division & pixel coordinates
    z_proj = z_c
    u = x_c / z_proj
    v = y_c / z_proj
    
    # 4. Projection mask
    mask = (u >= -1.0) & (u <= 1.0) & (v >= -1.0) & (v <= 1.0) & (z_proj > 0.0)
    
    # 5 & 6. Bilinear sampling helper
    def bilinear_sample(image, u_norm, v_norm):
        # u_norm, v_norm in [-1, 1]
        h, w = image.shape[:2]
        px = (u_norm + 1.0) * 0.5 * (w - 1)
        py = (v_norm + 1.0) * 0.5 * (h - 1)
        px = np.clip(px, 0, w - 1)
        py = np.clip(py, 0, h - 1)
        x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
        x1, y1 = x0 + 1, y0 + 1
        dx, dy = px - x0, py - y0
        x1 = np.minimum(x1, w - 1)
        y1 = np.minimum(y1, h - 1)
        val = (1 - dx) * (1 - dy) * image[y0, x0] + \
              dx * (1 - dy) * image[y0, x1] + \
              (1 - dx) * dy * image[y1, x0] + \
              dx * dy * image[y1, x1]
        return val
    
    # Apply sampling only to valid points
    sampled_depth = np.zeros(N)
    sampled_rgb = np.zeros((N, 3))
    valid_indices = np.where(mask.flatten())[0]
    if len(valid_indices) > 0:
        sampled_depth[valid_indices] = bilinear_sample(depth_map, u[valid_indices], v[valid_indices])
        sampled_rgb[valid_indices] = bilinear_sample(rgb_map, u[valid_indices], v[valid_indices])
        
    # 7. SDF calculation
    sdf = sampled_depth - z_proj
    
    return sdf.reshape(-1, 1), sampled_rgb, mask.reshape(-1, 1)
```

## Subtopics

### Unbounded TSDF Fusion
Fuses SDF values from multiple frames in contracted space with adaptive truncation, then uncontracts the space [S1, unofficial]. It calls `compute_sdf_perframe` for each view in the `viewpoint_stack` [S1, unofficial]. The base truncation is set to $5 \times \text{voxel\_size}$ [S1, unofficial]. For points outside the unit sphere ($||x|| > 1$) when `inv_contraction` is provided, the truncation scales by $1/(2-||x||)$; otherwise it remains constant [S1, unofficial]. Fusion initializes TSDF to $-1$, RGB to $0$, and weights to $1$ [S1, unofficial]. It iterates through views, updates the mask to include points where $\text{SDF} > -\text{sdf\_trunc}$, normalizes SDF by $\text{sdf\_trunc}$, clamps to $[-1, 1]$, and applies the mask [S1, unofficial]. The TSDF and RGB are updated via weighted average: $v_{\text{new}} = (v_{\text{old}} \times w + \text{val}) / (w + 1)$, with weights incremented by $1$ per view [S1, unofficial]. If `inv_contraction` is provided, samples are uncontracted before returning [S1, unofficial].

### Signed Ray Distance Function (SRDF)
A volumetric shape representation where the signed distance of a 3D point $X$ is defined by the depth prediction of a specific camera $j$ along the viewing ray passing through $X$, rather than the shortest distance in any direction [S2]. Unlike standard SDF which uses the shortest distance along any direction, or SDDF which uses a fixed direction, SRDF uses the direction of the viewing ray from a specific camera [S2]. It is defined as $\text{SRDF}_j(X) = D_j(X) - Z_j(X)$, where $D_j(X)$ is the predicted depth and $Z_j(X)$ is the point's depth along the ray [S2]. It is differentiable at any point in the 3D observation volume [S2]. The method takes $N$ calibrated color images and associated initial depth maps as input [S2].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] hbb1/2d-gaussian-splatting, https://github.com/hbb1/2d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S2] Multi-View Reconstruction Using Signed Ray Distance Functions (SRDF), https://doi.org/10.1109/cvpr52729.2023.01602, fetched 2026-10-26
