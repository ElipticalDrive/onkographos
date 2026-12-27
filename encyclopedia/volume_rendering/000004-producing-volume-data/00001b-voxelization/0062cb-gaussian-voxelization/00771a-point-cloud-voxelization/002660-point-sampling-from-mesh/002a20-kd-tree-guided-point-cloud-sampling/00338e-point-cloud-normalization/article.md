# Point Cloud Normalization
## Overview
Point Cloud Normalization standardizes point cloud coordinates to a canonical scale and center to prepare them for downstream processing [S1, unofficial]. It supports multiple normalization strategies controlled by a single mode string [S1, unofficial].
## How it works
**Inputs:**
- `pts1`: Array of point coordinates.
- `pts2`: Optional array of point coordinates for joint normalization.
- `valid_mask`: Optional boolean array indicating valid points in `pts1`.
- `norm_mode`: String specifying the normalization strategy.
**Outputs:**
- Normalized `pts1` and `pts2` (if provided).
**Data Structures:**
- Points are stored as floating-point arrays [G].
**Steps:**
1. Parse `norm_mode` into `mode` and `dis_mode` [S1, unofficial].
2. If `mode` is `'avg'`, replace invalid points in `pts1` with zeros using `valid_mask` [S1, unofficial].
3. Center each point cloud by subtracting the mean of x, y, and z coordinates from each point [S2, unofficial].
4. Find the maximum absolute value across all normalized coordinates, then scale the coordinates by dividing by `max_value * 2` [S2, unofficial].
5. Translate the coordinates by adding 0.5 to center the object in the $[0.5, 1.5]$ range [S2, unofficial].
6. Concatenate `pts1` and `pts2` (if present) into `all_pts` and compute the Euclidean distance to the origin: $all\_dis = \|all\_pts\|$ [S1, unofficial].
7. Apply distance transformation based on `dis_mode`: if `'log1p'`, compute $all\_dis = \log(1 + all\_dis)$ [S1, unofficial]; if `'warp-log1p'`, compute $warp\_factor = \frac{\log(1 + all\_dis)}{\max(10^{-8}, all\_dis)}$ and apply it to `pts1` and `pts2` [S1, unofficial].
8. If `mode` is `'avg'`, compute the norm factor: $norm\_factor = \frac{\sum all\_dis}{nnz1 + nnz2 + 10^{-8}}$, where $nnz1$ and $nnz2$ are the counts of valid points in `pts1` and `pts2` respectively [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def normalize_pointcloud(pts1, pts2=None, valid_mask=None, norm_mode='avg'):
    # Split norm_mode into mode and dis_mode [S1, unofficial]
    parts = norm_mode.split('-')
    mode = parts[0]
    dis_mode = parts[1] if len(parts) > 1 else None

    # Guard against empty point clouds [G]
    if pts1.shape[0] == 0:
        return pts1, pts2, None

    # Step 2: Handle invalid points for 'avg' mode [S1, unofficial]
    pts1 = pts1.copy()
    if mode == 'avg' and valid_mask is not None:
        pts1[~valid_mask] = 0.0

    # Step 3: Centering [S2, unofficial]
    pts1_c = pts1 - np.mean(pts1, axis=0)
    pts2_c = pts2 - np.mean(pts2, axis=0) if pts2 is not None else None

    # Step 4: Scaling [S2, unofficial]
    max_val1 = np.max(np.abs(pts1_c))
    max_val2 = np.max(np.abs(pts2_c)) if pts2_c is not None else 0.0
    max_value = max(max_val1, max_val2)
    pts1_s = pts1_c / (max_value * 2.0)
    pts2_s = pts2_c / (max_value * 2.0) if pts2_c is not None else None

    # Step 5: Translation [S2, unofficial]
    pts1_t = pts1_s + 0.5
    pts2_t = pts2_s + 0.5 if pts2_s is not None else None

    # Step 6: Distance to origin [S1, unofficial]
    all_pts = np.concatenate([pts1_t, pts2_t], axis=0) if pts2_t is not None else pts1_t
    all_dis = np.linalg.norm(all_pts, axis=1)

    # Step 7: Distance transformation [S1, unofficial]
    if dis_mode == 'log1p':
        all_dis = np.log(1.0 + all_dis)
    elif dis_mode == 'warp-log1p':
        warp_factor = np.log(1.0 + all_dis) / np.maximum(1e-8, all_dis)
        n1 = pts1_t.shape[0]
        pts1_t = pts1_t * warp_factor[:n1, np.newaxis]
        if pts2_t is not None:
            n2 = pts2_t.shape[0]
            pts2_t = pts2_t * warp_factor[n1:n1+n2, np.newaxis]

    # Step 8: Norm factor for 'avg' mode [S1, unofficial]
    norm_factor = None
    if mode == 'avg':
        nnz1 = np.sum(valid_mask) if valid_mask is not None else pts1.shape[0]
        nnz2 = pts2.shape[0] if pts2 is not None else 0
        norm_factor = np.sum(all_dis) / (nnz1 + nnz2 + 1e-8)

    return pts1_t, pts2_t, norm_factor
```
**Parameters:**
- `norm_mode`: String split into `norm_mode` and `dis_mode`. Options for `dis_mode`: 'dis', 'log1p', 'warp-log1p' [S1, unofficial].
**Edge Cases:**
- Empty point clouds: Guard against $N=0$ to prevent division by zero in mean or scaling [G].
- Invalid points: Handled by `valid_mask` in `'avg'` mode [S1, unofficial].
- Zero distance: Warp factor calculation uses $\max(10^{-8}, all\_dis)$ to avoid division by zero [S1, unofficial].
## Subtopics

### [Principal Axes Alignment](11372-principal-axes-alignment.md)
Computes a $4 \times 4$ SE(3) transform that aligns a point cloud to its principal axes of covariance while centering it at the median. It differs from sibling normalization methods by explicitly using the median for centering rather than the mean.

### Mesh Extraction and Point Cloud Normalization
A post-processing pipeline that converts a 3D representation to a mesh and normalizes the resulting point cloud for geometric evaluation [S3]. It extracts meshes using the marching cubes algorithm, samples 2048 points uniformly on the mesh faces, centers the point cloud at the origin, and applies anisotropic scaling to bound the extent to $[-1, 1]$ [S3].

## Operating characteristics
Time, memory complexity, measured performance, strengths, limitations, and usage guidelines are not given in the sources. [G]
## Background
Origin and history are not given in the sources. [G] It is used to preprocess point clouds for downstream sampling pipelines [Parent](4715-kd-tree-guided-point-cloud-sampling.md).
## Sources
[S1] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S2] MasonAndrewHarrison/Point-Cloud-Voxelizer, https://github.com/MasonAndrewHarrison/Point-Cloud-Voxelizer, fetched 2026-10-27 (unofficial)
[S3] DiffRF: Rendering-Guided 3D Radiance Field Diffusion, https://doi.org/10.1109/cvpr52729.2023.00421, fetched 2026-10-26
