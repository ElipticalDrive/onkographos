# Voxel Downsampling Registration

Also called: ICP Registration with Voxel Downsampling, ICP with Voxel Downsampling

## Overview
Voxel Downsampling Registration aligns a source point cloud to a target point cloud by first reducing point density via voxel grid sampling and then applying Iterative Closest Point (ICP) [S1, S2, unofficial]. It differs from standard ICP by incorporating a voxel-based spatial reduction step before correspondence matching [S1, S2, unofficial]. It builds on [Point Cloud Cropping and Downsampling](7057-point-cloud-cropping-and-downsampling.md) for the spatial reduction step [G].

## How it works
**Inputs:**
- `source`: Source point cloud [S1, S2, unofficial].
- `gt_target`: Target (ground truth) point cloud [S1, S2, unofficial].
- `crop_volume`: Bounding box or region of interest for cropping [G].
- `voxel_size`: Voxel side length for downsampling. Required [S1, unofficial].
- `threshold`: ICP distance threshold for correspondence matching [S1, S2, unofficial].
- `init_trans`: Initial $4 \times 4$ transformation matrix, typically identity or a coarse estimate [S1, S2, unofficial].
- `max_itr`: Maximum number of ICP iterations [S1, unofficial].
- Convergence tolerance: Fixed at $10^{-6}$ [S1, S2, unofficial].

**Outputs:**
- Registration result object containing the final transformation matrix [S1, S2, unofficial].

**Data Structures:**
- Point cloud: Array of $N$ points with 3D coordinates $(x, y, z)$ [G].
- Voxel grid: Implicit mapping from voxel indices $(i, j, k)$ to a single representative point (centroid) [G].
- Transformation matrix: $4 \times 4$ homogeneous matrix [G].

**Steps:**
1. **Configuration:** If verbose mode is enabled, print `voxel_size` and `threshold`, and set library verbosity to Debug [S1, unofficial].
2. **Source Downsampling:** Apply voxel downsampling to `source` using `crop_volume` and `voxel_size`, applying `init_trans` during the operation if pre-alignment is required [S1, unofficial]. Store result as $P'_s$.
3. **Target Downsampling:** Apply voxel downsampling to `gt_target` using `crop_volume` and `voxel_size` without applying `init_trans` [S1, S2, unofficial]. Store result as $P'_t$.
4. **ICP Execution:** Run ICP between $P'_s$ and $P'_t$ using `threshold`, initial guess $I$ (identity matrix), point-to-point distance metric, convergence tolerance $10^{-6}$, and `max_itr` [S1, S2, unofficial]. Store resulting transformation as $T_{icp}$.
5. **Transformation Composition:** Combine the ICP result with the initial transformation: $T_{final} = T_{icp} \times T_{init}$ [S1, S2, unofficial].
6. **Return:** Return the registration result containing $T_{final}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def voxel_downsampling_registration(source, target, crop_volume, voxel_size, threshold, init_trans, max_itr):
    # Step 1: Configuration
    # if verbose: print(voxel_size, threshold); set_verbosity('Debug')

    # Step 2 & 3: Downsample source and target
    # Apply transformation to source if provided [G]
    if init_trans is not None:
        source_h = np.hstack([source, np.ones((len(source), 1))])
        source = (init_trans @ source_h.T).T[:, :3]
    # Filter by crop volume [G]
    min_pt, max_pt = crop_volume.min, crop_volume.max
    mask_s = np.all((source >= min_pt) & (source <= max_pt), axis=1)
    source = source[mask_s]
    mask_t = np.all((target >= min_pt) & (target <= max_pt), axis=1)
    target = target[mask_t]
    # Map to voxel grid and compute centroids [G]
    def get_centroids(pts):
        if len(pts) == 0: return pts
        indices = np.floor((pts - min_pt) / voxel_size).astype(int)
        uniq, inv = np.unique(indices, axis=0, return_inverse=True)
        return np.array([pts[inv == i].mean(axis=0) for i in range(len(uniq))])
    source_down = get_centroids(source)
    target_down = get_centroids(target)

    # Step 4: Perform ICP
    T = np.identity(4)
    src_transformed = source_down @ T[:3, :3].T + T[:3, 3]
    for _ in range(max_itr):
        dists = np.linalg.norm(src_transformed[:, None, :] - target_down[None, :, :], axis=2)
        min_dists = np.min(dists, axis=1)
        corr_indices = np.argmin(dists, axis=1)
        if np.all(min_dists > threshold):
            break
        A = src_transformed
        B = target_down[corr_indices]
        centroid_A = A.mean(axis=0)
        centroid_B = B.mean(axis=0)
        H = (A - centroid_A).T @ (B - centroid_B)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        t = centroid_B - R @ centroid_A
        T[:3, :3] = R
        T[:3, 3] = t
        src_transformed = source_down @ R.T + t
        if np.linalg.norm(t) < 1e-6:
            break

    # Step 5: Update transformation
    T = np.matmul(T, init_trans)

    # Step 6: Return
    class RegResult:
        def __init__(self, transformation):
            self.transformation = transformation
    return RegResult(T)
```

**Parameters:**
- `voxel_size`: The side length of the voxel grid. Required [S1, unofficial].
- `threshold`: The maximum distance for point correspondences in ICP [S1, S2, unofficial].
- `max_itr`: Maximum number of ICP iterations [S1, unofficial].
- `init_trans`: Initial $4 \times 4$ transformation matrix [S1, S2, unofficial].

**Edge Cases:**
- Empty point clouds after downsampling will cause ICP to fail [G].
- Large coordinate values may cause floating-point precision errors during voxel index calculation [G].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] hbb1/2d-gaussian-splatting, https://github.com/hbb1/2d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S2] zju3dv/PGSR, https://github.com/zju3dv/PGSR, fetched 2026-10-27 (unofficial)
