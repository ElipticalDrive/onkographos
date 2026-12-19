# KD-Tree Guided Point Cloud Sampling

Also called: sigma-based point cloud augmentation

## Overview
This method preprocesses ground truth point clouds by normalizing coordinates, estimating local surface density via KD-tree nearest neighbor distances, and generating augmented samples using noise scaled by the local density estimate [S1, unofficial].

## How it works
**Inputs:** Ground truth point cloud loaded from `.ply`, `.xyz`, or `.npy` files [S1, unofficial].
**Outputs:** Augmented point cloud data saved as a `.npz` file containing three arrays: `sample` (augmented points), `point` (ground truth points), and `sample_near` (nearest ground truth points for each sample) [S1, unofficial].
**Data Structures:** Point cloud stored as an array of shape $(N, 3)$ of float32 coordinates [S1, unofficial]. A KD-tree spatial index is built on the ground truth points for nearest neighbor queries [S1, unofficial]. The cloud is split into chunks of 60 points for processing [S1, unofficial].
**Parameters:** `QUERY_EACH` is the number of augmentation passes, calculated as `1000000 // POINT_NUM_GT` or `1` if `POINT_NUM_GT > 1000000` [S1, unofficial]. `n_neighbors` is set to 51 to compute the distance to the 50th neighbor [S1, unofficial].
**Steps:**
1. **Load and Normalize:** Load the point cloud from `.ply`, `.xyz`, or `.npy` files and normalize to a unit cube by subtracting the center and dividing by the maximum dimension [S1, unofficial].
2. **Initialize Storage:** Create arrays to store the final augmented samples and their nearest ground truth matches [S1, unofficial].
3. **Iterate Augmentation Passes:** Loop `QUERY_EACH` times [S1, unofficial].
4. **Chunk Processing:** Split the normalized ground truth points into chunks of size 60 [S1, unofficial].
5. **KD-Tree Query:** For each chunk, query the KD-tree for 51 nearest neighbors to compute local sigma (distance to the 50th neighbor) [S1, unofficial]. The query is split into 100 chunks to avoid memory overflow for large point clouds [S1, unofficial].
6. **Sample Generation:** Generate samples by adding noise scaled by sigma to original points:
   $$x_{\text{sample}} = x_{\text{point}} + \sigma \cdot \mathcal{N}(0, 1)$$
   where $\mathcal{N}(0, 1)$ is a standard normal distribution sample for each coordinate [S1, unofficial].
7. **Nearest Neighbor Matching:** Find the nearest ground truth points for each generated sample [S1, unofficial].
8. **Aggregate:** Append the generated samples and matches to the output arrays [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.spatial import KDTree

def kd_tree_guided_sampling(ground_truth_points, query_each=None):
    # 1. Normalize to unit cube
    center = np.mean(ground_truth_points, axis=0)
    points_norm = ground_truth_points - center
    max_dim = np.max(points_norm) - np.min(points_norm)
    points_norm = points_norm / max_dim

    N = points_norm.shape[0]
    # Calculate QUERY_EACH
    if query_each is None:
        query_each = 1 if N > 1000000 else 1000000 // N

    all_samples = []
    all_near = []

    # Build KD-tree on normalized points
    kdtree = KDTree(points_norm)

    # 2. Iterate augmentation passes
    for _ in range(query_each):
        # 3. Chunk processing: split into chunks of 60
        for i in range(0, N, 60):
            chunk = points_norm[i:i+60]
            # 4. KD-tree query: 51 nearest neighbors
            # Sources note splitting the query into 100 chunks to avoid memory overflow [S1, unofficial]
            distances, _ = kdtree.query(chunk, k=51)
            # sigma is distance to the 50th neighbor (index 49 in 0-indexed array)
            sigma = distances[:, 49]
            # 5. Sample generation: x_sample = x_point + sigma * N(0,1)
            noise = np.random.normal(0, 1, size=(len(chunk), 3))
            samples = chunk + sigma[:, np.newaxis] * noise
            # 6. Nearest neighbor matching
            _, near_indices = kdtree.query(samples, k=1)
            all_samples.append(samples)
            # Output requires nearest ground truth points, not indices
            all_near.append(points_norm[near_indices])

    sample = np.vstack(all_samples)
    point = points_norm
    sample_near = np.concatenate(all_near)
    return sample, point, sample_near
```

**Edge Cases and Pitfalls:**
- **Memory Overflow:** Large point clouds can cause memory issues during KD-tree construction or querying, so the source explicitly mentions splitting the KD-tree query into 100 chunks to avoid this [S1, unofficial].

## Subtopics

### [Point Cloud Normalization](7023-point-cloud-normalization.md)
Point Cloud Normalization standardizes point cloud coordinates to a canonical scale and center for downstream processing such as voxelization. It supports multiple normalization modes ('avg', 'dis', 'log1p', 'warp-log1p').

### Density-Based Point Upsampling
A variant that fits a NearestNeighbors model with `n_neighbors=2+iter_pass` using a ball tree algorithm on input points [S2, unofficial]. It identifies low-density points where the distance to the second nearest neighbor exceeds a `density_threshold` [S2, unofficial]. New points are generated by adding random displacements (scaled by `displacement_scale`) to these low-density points [S2, unofficial].

### Quantized Point Cloud Training Augmentation
A training procedure involving quantization of point coordinates and random downsampling to simulate compression artifacts and improve robustness [S3]. It normalizes vertices to a 2x2x2 bounding box, samples 800K points using Poisson Disk, and quantizes coordinates to 10-bit integers after scaling by 512 [S3]. Data augmentation includes random downsampling of quantized points ($\hat{x} = \lfloor \alpha x \rceil / \alpha, \alpha \in [0.25, 1]$) and non-quantized points ($\beta N$ points, $\beta \in [0.125, 1]$) [S3].

## Operating characteristics
Time and memory complexity: Not given in the sources [S1, unofficial].
Measured performance, scaling, strengths, limitations, and usage conditions: Not given in the sources [S1, unofficial].

## Background
Origin, history, development, and usage context: Not given in the sources [S1, unofficial].

## Sources
[S1] jjjkkyz/DCx, https://github.com/jjjkkyz/DCx, fetched 2026-10-26 (unofficial)
[S2] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S3] Low Latency Point Cloud Rendering with Learned Splatting, https://doi.org/10.1109/cvprw63382.2024.00584, fetched 2026-10-26
