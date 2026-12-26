# Point-to-Point Distance with Normals
## Overview
Computes the minimum distances from a set of source points to a set of target points, optionally incorporating normal alignment via dot products [S1, unofficial]. It extends standard nearest-neighbor distance queries from [K-Nearest Neighbors Query](13918-k-nearest-neighbors-query.md) by returning both distances and a normal alignment metric [S1, unofficial].
## How it works
**Inputs:**
- `points_src`: Array of shape $(N, 3)$ containing source point coordinates [S1, unofficial].
- `points_tgt`: Array of shape $(M, 3)$ containing target point coordinates [S1, unofficial].
- `normals_src` (optional): Array of shape $(N, 3)$ containing source point normals [S1, unofficial].
- `normals_tgt` (optional): Array of shape $(M, 3)$ containing target point normals [S1, unofficial].

**Outputs:**
- `dist`: Array of shape $(N,)$ containing minimum distances to the nearest neighbor in `points_tgt` [S1, unofficial].
- `idx`: Array of shape $(N,)$ containing indices of the nearest neighbors in `points_tgt` [S1, unofficial].
- `normals_dot_product` (optional): Array of shape $(N,)$ containing the absolute dot product between source normals and the corresponding target normals [S1, unofficial].

**Data Structures:**
- KDTree built from `points_tgt` [S1, unofficial].

**Steps:**
1. Build a KDTree from `points_tgt` [S1, unofficial].
2. Query nearest neighbors for `points_src` to get distances and indices [S1, unofficial].
3. If normals are provided, normalize both sets [S1, unofficial].
4. Compute the dot product between target normals at the nearest indices and source normals [S1, unofficial].
5. Take the absolute value of the dot product to handle flipped normals [S1, unofficial].
6. Return distances and absolute dot products [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.spatial import KDTree

def point_to_point_distance_with_normals(points_src, points_tgt, normals_src=None, normals_tgt=None):
    # Step 1: Build KDTree from points_tgt
    kdtree = KDTree(points_tgt)
    
    # Step 2: Query nearest neighbors for points_src to get distances and indices
    dist, idx = kdtree.query(points_src)
    
    if normals_src is not None and normals_tgt is not None:
        # Step 3: If normals provided, normalize both sets
        normals_src = normals_src / np.linalg.norm(normals_src, axis=-1, keepdims=True)
        normals_tgt = normals_tgt / np.linalg.norm(normals_tgt, axis=-1, keepdims=True)
        
        # Step 4: Compute dot product between target normals at nearest indices and source normals
        normals_dot_product = (normals_tgt[idx] * normals_src).sum(axis=-1)
        
        # Step 5: Take absolute value of dot product to handle flipped normals
        normals_dot_product = np.abs(normals_dot_product)
        
        return dist, idx, normals_dot_product
    else:
        return dist, idx
```

**Parameters:**
- Basic method: Not given in the sources.
- Variant "Point Cloud Hint Iso-surface Extraction": `maxDist=0.3`, `kNearest=30`, `maxDepth=9`, `subdivisionThreshold=50` [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Flipped Normals:** Normals pointing in the wrong direction are handled gracefully by taking the absolute value of the dot product [S1, unofficial].
## Subtopics

### Point Cloud Hint Iso-surface Extraction
A technique that evaluates an implicit scalar field at query points using a sparse point cloud with normals as hints, enabling adaptive meshing without a dense voxel grid [S2, unofficial]. It builds a KDTree from the input point cloud positions [S2, unofficial]. For a query point $p_0$, it queries $k$ nearest neighbors within a `distance_upper_bound` of `maxDist` [S2, unofficial]. It filters out invalid indices ($i \ge \text{len(points)}$) [S2, unofficial]. If no valid neighbors are found, it returns an iso-value of 1.0 [S2, unofficial]. It computes squared distances $d_i^2$ from $p_0$ to each neighbor point [S2, unofficial]. Weights are computed as $w_i = 1.0 - \min(d_i^2, m^2) / m^2$, where $m^2 = \text{maxDist}^2$, clamped to $[0, 1]$ [S2, unofficial]. The result is the weighted sum of dot products between neighbor normals and the vector from the neighbor to $p_0$: $\sum w_i \cdot \text{dot}(\mathbf{n}_i, p_0 - \mathbf{p}_i)$ [S2, unofficial]. Typical parameters are `maxDist=0.3`, `kNearest=30`, `maxDepth=9`, `subdivisionThreshold=50` [S2, unofficial].

## Operating characteristics
- **Strengths:** Handles normal orientation ambiguity via absolute dot product [S1, unofficial].
## Background
Originated in the context of neural rendering and point cloud processing, specifically within the DN-Splatter framework [S1, unofficial]. The variant "Point Cloud Hint Iso-surface Extraction" is part of the IsoOctree library, used for adaptive meshing from sparse point clouds [S2, unofficial].
## Sources
[S1] maturk/dn-splatter, https://github.com/maturk/dn-splatter, fetched 2026-10-27 (unofficial)
[S2] IsoOctree, https://github.com/SpectacularAI/IsoOctree, fetched 2026-11-06 (unofficial)
