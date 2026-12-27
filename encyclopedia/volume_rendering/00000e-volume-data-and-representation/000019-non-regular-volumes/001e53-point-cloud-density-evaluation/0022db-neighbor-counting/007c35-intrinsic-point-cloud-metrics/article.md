# Intrinsic Point Cloud Metrics

Also called: Point Compactness & Connectivity Metrics

## Overview
Intrinsic Point Cloud Metrics evaluates the compactness and connectivity of a point cloud without asserting ground-truth geometric accuracy [S1, unofficial]. It flags locally isolated points via a k-Nearest Neighbor (kNN) outlier ratio and constructs a connectivity graph from a capped kNN set to avoid unbounded edges in dense regions [S1, unofficial].

## How it works
**Inputs:**
- `points`: Array of shape $(N, D)$ containing point coordinates.
- `support`: Optional array of scalar support values for each point.
- `graph_neighbors` (int): Number of nearest neighbors to query for graph construction. Default: 8 [S1, unofficial].
- `connectivity_radius` (float): Maximum distance for edge creation. Default: 0.0 (auto-calculated) [S1, unofficial].
- `outlier_multiplier` (float): Multiplier applied to median k-th distance for isolation cutoff. Default: 3.0 [S1, unofficial].

**Outputs:**
A dictionary containing:
- `point_count` (int): Number of points $N$.
- `support_mean` (float | None): Mean of support values.
- `support_median` (float | None): Median of support values.
- `bbox_extent_m` (list[float] | None): Bounding box dimensions per axis.
- `bbox_diagonal_m` (float | None): Diagonal length of the bounding box.
- `bbox_volume_m3` (float | None): Volume of the bounding box.
- `nearest_neighbor_median_m` (float | None): Median distance to the nearest neighbor.
- `knn_distance_median_m` (float | None): Median distance to the $k$-th neighbor.
- `knn_distance_p95_m` (float): 95th percentile of $k$-th neighbor distances.
- `knn_outlier_cutoff_m` (float): Threshold distance for outlier detection.
- `knn_outlier_ratio` (float): Fraction of points exceeding the outlier cutoff.
- `connectivity_radius_m` (float): The radius used for connectivity.
- `component_count` (int): Number of connected components.
- `largest_component_ratio` (float): Size of the largest component divided by $N$ [S1, unofficial].

**Data Structures:**
- `cKDTree`: A spatial index for efficient nearest neighbor queries [S1, unofficial].
- `UnionFind`: A standard disjoint-set data structure for tracking connected components [G].

**Steps:**
1. Convert `points` and `support` to `float64` arrays. Let $N$ be the point count [S1, unofficial].
2. If $N = 0$, return a dictionary with `None` for all spatial and support metrics, `0` for `component_count`, and `0.0` for `largest_component_ratio` [S1, unofficial].
3. Compute the bounding box extent: $E = \max(\text{points}) - \min(\text{points})$ along each axis [S1, unofficial].
4. Compute the bounding box diagonal: $D_{\text{diag}} = \|E\|_2$ [S1, unofficial].
5. Compute the bounding box volume: $V_{\text{bbox}} = \prod E_i$ [S1, unofficial].
6. If $N = 1$, return the bounding box metrics, `nearest_neighbor_median=None`, `knn_outlier_ratio=0.0`, `component_count=1`, and `largest_component_ratio=1.0` [S1, unofficial].
7. Determine the number of neighbors $k$: $k = \min(\max(1, \lfloor \text{graph\_neighbors} \rfloor), N - 1)$ [S1, unofficial].
8. Build a kNN tree from `points`. Query the $k+1$ nearest neighbors for each point (including the point itself at index 0) [S1, unofficial]. The first neighbor (index 0) is always the point itself with distance 0.0 [G].
9. Extract the nearest neighbor distances (excluding self): $\text{nearest} = \text{distances}[:, 1]$. Extract the $k$-th neighbor distances: $\text{kth} = \text{distances}[:, -1]$ [S1, unofficial].
10. Compute medians: $m_{nn} = \text{median}(\text{nearest})$, $m_{k} = \text{median}(\text{kth})$ [S1, unofficial].
11. Compute the isolation cutoff: $C_{\text{outlier}} = \text{outlier\_multiplier} \times \max(m_{k}, 1.0 \times 10^{-12})$ [S1, unofficial].
12. Determine the connectivity radius $R_{\text{conn}}$: If $\text{connectivity\_radius} > 0$, set $R_{\text{conn}} = \text{connectivity\_radius}$. Otherwise, set $R_{\text{conn}} = \text{outlier\_multiplier} \times \max(m_{nn}, 1.0 \times 10^{-12})$ [S1, unofficial].
13. Initialize a `UnionFind` structure for $N$ elements [G].
14. Iterate through each point $i$ from $0$ to $N-1$: For each offset $j$ from $1$ to $k$: Let $d = \text{distances}[i, j]$ and $idx = \text{indices}[i, j]$. If $d \le R_{\text{conn}}$, perform `union(i, idx)` [S1, unofficial].
15. Compute component sizes: Initialize a dictionary `component_sizes`. For each point $i$ from $0$ to $N-1$: $root = \text{find}(i)$, `component_sizes[root] += 1` [S1, unofficial].
16. Calculate `component_count` as the number of unique roots [S1, unofficial].
17. Calculate `largest_component_ratio` as $\frac{\max(\text{component\_sizes})}{N}$ [S1, unofficial].
18. Calculate `knn_distance_p95` as the 95th percentile of `kth` [G].
19. Calculate `knn_outlier_ratio` as the fraction of points where $\text{kth}[i] > C_{\text{outlier}}$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.spatial import cKDTree

class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, i):
        if self.parent[i] != i:
            self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            if self.rank[root_i] < self.rank[root_j]:
                self.parent[root_i] = root_j
            elif self.rank[root_i] > self.rank[root_j]:
                self.parent[root_j] = root_i
            else:
                self.parent[root_j] = root_i
                self.rank[root_i] += 1

def intrinsic_point_cloud_metrics(points, support=None, graph_neighbors=8, connectivity_radius=0.0, outlier_multiplier=3.0):
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    
    # Handle empty input
    if n == 0:
        return {
            "point_count": 0,
            "support_mean": None,
            "support_median": None,
            "bbox_extent_m": None,
            "bbox_diagonal_m": None,
            "bbox_volume_m3": None,
            "nearest_neighbor_median_m": None,
            "knn_distance_median_m": None,
            "knn_distance_p95_m": 0.0,
            "knn_outlier_cutoff_m": 0.0,
            "knn_outlier_ratio": 0.0,
            "connectivity_radius_m": 0.0,
            "component_count": 0,
            "largest_component_ratio": 0.0
        }

    # Bounding Box Metrics
    min_pts = np.min(points, axis=0)
    max_pts = np.max(points, axis=0)
    extent = max_pts - min_pts
    diag = float(np.linalg.norm(extent))
    volume = float(np.prod(extent))

    # Support Metrics
    if support is not None:
        sup = np.asarray(support, dtype=np.float64)
        sup_mean = float(np.mean(sup))
        sup_median = float(np.median(sup))
    else:
        sup_mean = None
        sup_median = None

    # Handle single point
    if n == 1:
        return {
            "point_count": 1,
            "support_mean": sup_mean,
            "support_median": sup_median,
            "bbox_extent_m": extent.tolist(),
            "bbox_diagonal_m": diag,
            "bbox_volume_m3": volume,
            "nearest_neighbor_median_m": None,
            "knn_distance_median_m": None,
            "knn_distance_p95_m": 0.0,
            "knn_outlier_cutoff_m": 0.0,
            "knn_outlier_ratio": 0.0,
            "connectivity_radius_m": 0.0,
            "component_count": 1,
            "largest_component_ratio": 1.0
        }

    # kNN Construction
    k = min(max(1, int(graph_neighbors)), n - 1)
    tree = cKDTree(points)
    distances, indices = tree.query(points, k=k + 1, workers=-1)
    
    # Extract distances (skip self at index 0)
    nearest = distances[:, 1]
    kth = distances[:, -1]
    
    # Medians
    median_nearest = float(np.median(nearest))
    median_kth = float(np.median(kth))
    
    # Outlier Cutoff
    isolation_cutoff = float(outlier_multiplier) * max(median_kth, 1.0e-12)
    
    # Connectivity Radius
    if connectivity_radius > 0:
        radius = float(connectivity_radius)
    else:
        radius = float(outlier_multiplier) * max(median_nearest, 1.0e-12)
        
    # Union-Find for Connectivity
    uf = UnionFind(n)
    for i in range(n):
        for j in range(1, k + 1):
            if distances[i, j] <= radius:
                uf.union(i, int(indices[i, j]))
                
    # Component Analysis
    component_sizes = {}
    for i in range(n):
        root = uf.find(i)
        component_sizes[root] = component_sizes.get(root, 0) + 1
        
    component_count = len(component_sizes)
    largest_component_ratio = float(max(component_sizes.values())) / n
    
    # Percentiles and Ratios (computed as standard metrics [G])
    knn_p95 = float(np.percentile(kth, 95))
    outlier_count = np.sum(kth > isolation_cutoff)
    knn_outlier_ratio = float(outlier_count) / n
    
    return {
        "point_count": n,
        "support_mean": sup_mean,
        "support_median": sup_median,
        "bbox_extent_m": extent.tolist(),
        "bbox_diagonal_m": diag,
        "bbox_volume_m3": volume,
        "nearest_neighbor_median_m": median_nearest,
        "knn_distance_median_m": median_kth,
        "knn_distance_p95_m": knn_p95,
        "knn_outlier_cutoff_m": isolation_cutoff,
        "knn_outlier_ratio": knn_outlier_ratio,
        "connectivity_radius_m": radius,
        "component_count": component_count,
        "largest_component_ratio": largest_component_ratio
    }
```

**Edge Cases and Pitfalls:**
- **Precision:** Distances are computed in `float64` to maintain precision during neighbor queries and comparisons [S1, unofficial].
- **Boundaries:** The kNN query returns $k+1$ neighbors including the point itself. The code explicitly skips index 0 when calculating `nearest` and `kth` [S1, unofficial].
- **Degenerate Input:** If $N=0$, all spatial metrics are `None`. If $N=1$, connectivity is trivial (1 component, ratio 1.0) and neighbor metrics are `None` [S1, unofficial].
- **Radius Calculation:** If `connectivity_radius` is not provided (0.0), it defaults to a multiple of the median nearest neighbor distance [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Strengths and Limitations:** Not given in the sources [S1, unofficial].
- **When to use / When not to use:** Not given in the sources [S1, unofficial].

## Background
The method originates from the referenced repository [S1, unofficial].

## Sources
[S1] G-Bob/Masked-ISAR-for-3DGS, https://github.com/G-Bob/Masked-ISAR-for-3DGS, fetched 2026-11-06 (unofficial)
