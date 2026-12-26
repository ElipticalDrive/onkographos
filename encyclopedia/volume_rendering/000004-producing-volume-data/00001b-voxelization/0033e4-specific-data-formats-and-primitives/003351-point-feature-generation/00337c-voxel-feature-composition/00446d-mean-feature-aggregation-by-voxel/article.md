# Mean Feature Aggregation by Voxel
Also called: Lidar Feature Extraction, Mean Feature Aggregation, Voxel Feature Averaging

## Overview
Mean Feature Aggregation by Voxel computes mean features for each voxel by aggregating point features based on voxel indices, returning unique voxel features and their indices [S2, unofficial]. It solves the problem of sparse or noisy point cloud data by densifying the input through spatial averaging within a voxel grid, creating a structured representation suitable for subsequent neural encoding [S1]. Unlike its sibling [Voxel Feature Composition](7021-voxel-feature-composition.md), which samples points within Gaussian volumes and weights them by attenuation, this method discretizes points into a grid and averages their spatial positions to form a 3D feature, which is then processed by a 3D sparse UNet to produce neural volumetric features [S1].

## How it works
**Inputs:**
- A set of 3D points $P = \{p_i\}_{i=1}^N$ with associated features $F = \{f_i\}_{i=1}^N$, where $p_i \in \mathbb{R}^3$ and $f_i \in \mathbb{R}^d$ [S1].
- Voxel grid parameters: voxel size and bounding box defining the spatial extent [G].
- Batch identifiers for multi-frame or multi-sequence processing [S2, unofficial].

**Outputs:**
- A set of unique voxel indices $V_{idx}$ [S2, unofficial].
- A set of aggregated voxel features $F_{vox}$ corresponding to each unique index [S2, unofficial].
- In the context of LidaRF, the output is further processed by a 3D sparse UNet to produce neural volumetric features $f_i \in \mathbb{R}^n$ for each occupied voxel, resulting in Lidar embeddings $P = \{(p_i, f_i) | i = 1, ..., N\}$ [S1].

**Data Structures:**
- **Voxel Grid:** A hash map or dense array mapping 3D integer coordinates $(x, y, z)$ to aggregated data [G].
- **Accumulators:** Per-voxel storage for feature sums, position sums, and point counts to compute means [G].
- **Point Cloud:** List of tuples $(p_i, f_i)$ [S1].

**Steps:**
1. **Aggregation of Point Clouds:** Aggregate Lidar point clouds from all frames of the entire sequence to construct a denser set of point clouds [S1].
2. **Device Transfer:** Move all input tensors (points, features, batch IDs, bounding boxes, colors, depth confidence) to the target device [S2, unofficial].
3. **Voxel Index Computation:** Compute voxel indices using `get_vox_indices` with `shift=False` and `cat_batch_ids=True` to concatenate batch identifiers into the index calculation [S2, unofficial].
4. **Spatial Averaging:** Voxelize the point clouds into a voxel grid [S1]. For each voxel cell, average the spatial positions of points falling into that cell to yield a 3-dim feature for the cell [S1].
5. **Hashing & Uniqueness:** Compute voxel hashes using `self.hash_fn(voxel_indices)` [S2, unofficial]. Get unique hashes and inverse IDs using `torch.unique(voxel_hash, return_inverse=True)` to identify unique occupied voxels [S2, unofficial].
6. **Feature Aggregation:** For each voxel cell, compute the mean feature vector [S2, unofficial]. If $C_v$ is the set of points falling into voxel $v$, the aggregated feature $f_v$ is:
   $$ f_v = \frac{1}{|C_v|} \sum_{p_i \in C_v} f_i $$
   The spatial position $p_v$ is similarly averaged:
   $$ p_v = \frac{1}{|C_v|} \sum_{p_i \in C_v} p_i $$
   This yields a 3-dim feature for the cell representing the centroid [S1].
7. **Neural Encoding:** Encode the scene geometry feature using a 3D sparse UNet on the voxel grid [S1]. The input is the voxel grid along with its 3-dim features [S1]. The output is neural volumetric features consisting of an n-dim feature for each occupied voxel [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def mean_feature_aggregation_by_voxel(points, features, voxel_size, bounds, batch_ids=None):
    """
    Aggregates point features into a voxel grid by averaging.
    
    Args:
        points: Tensor of shape (N, 3), 3D coordinates of points.
        features: Tensor of shape (N, D), feature vectors for each point.
        voxel_size: Float, size of each voxel edge.
        bounds: Tuple (min_x, min_y, min_z, max_x, max_y, max_z), bounding box of the scene.
        batch_ids: Optional Tensor of shape (N,), batch identifiers for multi-sequence processing.
        
    Returns:
        unique_hashes: Tensor of shape (M,), unique voxel hashes.
        voxel_features: Tensor of shape (M, D), aggregated features for each voxel.
        voxel_centroids: Tensor of shape (M, 3), averaged spatial positions.
    """
    # 1. Normalize points to voxel grid coordinates
    min_coords = torch.tensor([bounds[0], bounds[1], bounds[2]], device=points.device)
    shifted_points = points - min_coords
    voxel_indices_float = shifted_points / voxel_size
    voxel_indices = torch.floor(voxel_indices_float).long()

    # 2. Handle batch IDs (cat_batch_ids=True logic) [S2, unofficial]
    if batch_ids is not None:
        batch_indices = batch_ids.long().unsqueeze(1)
        voxel_indices = torch.cat([batch_indices, voxel_indices], dim=1)

    # 3. Compute voxel hashes (standard coordinate hashing) [G]
    # Maps multi-dimensional indices to unique integers
    voxel_hash = voxel_indices[:, 0] * 1000000 + voxel_indices[:, 1] * 1000 + voxel_indices[:, 2]

    # 4. Get unique hashes and inverse mapping
    unique_hashes, inverse_indices = torch.unique(voxel_hash, return_inverse=True)

    # 5. Initialize accumulators
    M = unique_hashes.shape[0]
    feature_dim = features.shape[1]
    voxel_feature_sums = torch.zeros(M, feature_dim, device=points.device)
    voxel_pos_sums = torch.zeros(M, 3, device=points.device)
    voxel_counts = torch.zeros(M, device=points.device)

    # 6. Scatter add operations
    voxel_feature_sums.scatter_add_(0, inverse_indices.unsqueeze(1).expand(-1, feature_dim), features)
    voxel_pos_sums.scatter_add_(0, inverse_indices.unsqueeze(1).expand(-1, 3), points)
    voxel_counts.scatter_add_(0, inverse_indices, torch.ones_like(inverse_indices, dtype=features.dtype))

    # 7. Compute means
    voxel_counts = torch.clamp(voxel_counts, min=1)
    voxel_features = voxel_feature_sums / voxel_counts.unsqueeze(1)
    voxel_centroids = voxel_pos_sums / voxel_counts.unsqueeze(1)

    return unique_hashes, voxel_features, voxel_centroids
```

**Parameters:**
- `voxel_size`: Determines the resolution of the grid. Smaller sizes yield higher resolution but more voxels [G]. Not given in the sources.
- `bounds`: Defines the spatial extent of the voxel grid. Not given in the sources [G].

**Edge Cases and Pitfalls:**
- **Empty Voxels:** Voxels with no points should be excluded from the output. The `torch.unique` and scatter operations naturally handle this by only creating entries for occupied voxels [G].
- **Precision:** Floating-point precision in coordinate transformation can lead to points being assigned to incorrect voxels. Use consistent rounding/flooring strategies [G].
- **Batching:** If processing multiple frames or sequences, batch IDs must be concatenated into the voxel index calculation to avoid mixing points from different contexts into the same voxel [S2, unofficial].

## Subtopics

### [Double Backward Voxel Grid Feature](15967-double-backward-voxel-grid-feature.md)
The Double Backward Voxel Grid Feature is a custom CUDA implementation that computes second-order gradients (gradients of gradients) for voxel grid features, specifically to support Eikonal regularization in neural rendering pipelines. It solves the problem of excessive memory overhead and computational slowness associated with naive automatic differentiation frameworks, which construct long and complex computation graphs that cannot be optimized automatically. Unlike its sibling [Mean Feature Aggregation by Voxel](11242-mean-feature-aggregation-by-voxel.md), which handles first-order mean aggregation, this method explicitly derives and implements the backward pass for the gradient of the voxel feature lookup, enabling efficient second-order optimization without storing intermediate gradients for the entire graph.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of points $N$ for the aggregation step, assuming efficient hash map or scatter operations [G].
- **Memory Complexity:** Proportional to the number of unique occupied voxels $M$ and the feature dimension $D$ [G].
- **Measured Performance:** Not given in the sources [G].
- **Strengths:** Simple to implement; effectively densifies sparse point clouds; compatible with standard 3D deep learning architectures like sparse UNets [S1].
- **Limitations:** Loses fine-grained detail within a voxel; sensitive to voxel size selection; does not account for point density variations within a voxel (unlike Gaussian-weighted methods) [G].
- **When to use:** Used when densifying sparse Lidar sequences for neural encoding in 3D perception frameworks [S1].

## Background
The method originates from the LidaRF paper, which delves into the use of Lidar for Neural Radiance Fields on street scenes [S1]. It leverages the success of 3D perception frameworks that use voxel grids for scene representation [S1]. The approach aggregates Lidar point clouds from all frames to create a denser point cloud, then voxelize and average features to encode scene geometry using a 3D sparse UNet [S1].

## Sources
[S1] LidaRF: Delving into Lidar for Neural Radiance Field on Street Scenes, https://doi.org/10.1109/cvpr52733.2024.01850, fetched 2026-10-26
[S2] Zhaoyibinn/VGVGGT, https://github.com/Zhaoyibinn/VGVGGT, fetched 2026-10-27 (unofficial)
