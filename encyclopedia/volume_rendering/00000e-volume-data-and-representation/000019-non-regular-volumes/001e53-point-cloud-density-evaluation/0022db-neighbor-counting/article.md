# Neighbor Counting
## Overview
Neighbor Counting calculates the number of points within a specified radius for each point in a set [S1, unofficial].

## How it works
**Inputs:**
- A set of $N$ points $P = \{p_1, \dots, p_N\}$ in $\mathbb{R}^3$ [S1, unofficial].
- A distance threshold (radius) $r$ [S1, unofficial].

**Outputs:**
- An array `neighbor_counts` of size $N$, where `neighbor_counts[i]` is the number of neighbors of $p_i$ within distance $r$ [S1, unofficial].

**Data Structures:**
- A spatial index structure, specifically a KDTree, built from the input points $P$ [S1, unofficial].

**Steps:**
1. Build a KDTree from the input points [S1, unofficial].
2. For each point $p_i \in P$:
   a. Query the KDTree for all points within distance $r$ of $p_i$ [S1, unofficial].
   b. Let $N_i$ be the set of returned points.
   c. Calculate the count: $c_i = |N_i| - 1$ to exclude the point $p_i$ itself [S1, unofficial].
   d. Store $c_i$ in `neighbor_counts[i]` [S1, unofficial].

**Parameters:**
- $r$ (distance_threshold): The radius for neighborhood definition. Typical values depend on the scale of the input data; no universal constant is given [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Self-Inclusion:** The query returns the point itself; failing to subtract 1 inflates the count by 1 [S1, unofficial].
- **Precision:** Floating-point precision in distance calculations may affect boundary cases where distance equals $r$ exactly [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class KDTree:
    def __init__(self, points):
        self.points = points  # [G] Standard spatial index construction
    def query_radius(self, point, radius):
        neighbors = []
        r_sq = radius * radius
        for p in self.points:
            dx = p[0] - point[0]
            dy = p[1] - point[1]
            dz = p[2] - point[2]
            if dx*dx + dy*dy + dz*dz <= r_sq:
                neighbors.append(p)
        return neighbors

def neighbor_counting(points, radius):
    # [S1, unofficial] Build a KDTree from the input points
    tree = KDTree(points)
    neighbor_counts = []
    for p in points:
        # [S1, unofficial] Query the number of neighbors within distance_threshold
        neighbors = tree.query_radius(p, radius)
        # [S1, unofficial] Subtract 1 to exclude self
        neighbor_counts.append(len(neighbors) - 1)
    return neighbor_counts
```

## Subtopics

### [Clusterability Check](5598-clusterability-check.md)
Determines if a K-D tree node's grid can be clustered (optimized for rendering) by checking if the combined QEF point count matches the sum of component point counts.

### [KDTree-based Neighbor Counting](6285-kdtree-based-neighbor-counting.md)
Calculates the density of mesh vertices within each voxel by querying neighboring points using a KDTree and normalizing the counts.

### [Predictor Definitions](11644-predictor-definitions.md)
Provides a set of heuristic spatial interpolation methods for estimating the value of a target voxel in a 3D volume using its immediate neighbors. This method is primarily used in adaptive wavelet-based volume compression (specifically RDLS-SS-DWT+Pred) to construct prediction residuals, thereby improving compression efficiency by reducing the entropy of the data. It differs from density estimation methods (like [Parzen Density Estimation](11796-parzen-density-estimation.md) or [DBSCAN](11722-dbscan.md)) by focusing on spatial correlation for signal prediction rather than local point density for data representation or clustering.

### [Grid-based DBSCAN](11706-grid-based-dbscan.md)
Is an optimized variant of the DBSCAN clustering algorithm designed specifically for 2D spaces. It solves the problem that standard DBSCAN implementations often fail to achieve optimal time complexity or produce discrepant results compared to the original algorithm due to the limitations of general index structures like VP-trees and KD-trees. It sets itself apart from its siblings by mapping the dataset to a 2D grid and using graph connectivity to identify clusters, guaranteeing $O(n \log n)$ time complexity for 2D data, whereas [KDTree-based Neighbor Counting](6285-kdtree-based-neighbor-counting.md) relies on tree structures that may not guarantee this complexity or consistency.

### [DBSCAN](11722-dbscan.md)
Is a density-based clustering algorithm that identifies arbitrary-shaped clusters in point cloud data while being robust to noise and data heterogeneity. It solves the problem of grouping spatially dense regions without requiring a pre-specified number of clusters, distinguishing itself from centroid-based methods by its ability to detect non-convex shapes and its explicit classification of outliers as noise.

### [Parzen Density Estimation](11796-parzen-density-estimation.md)
Estimates the probability density function (pdf) of cluster data within a silhouette slice to determine cluster membership for test points, enabling the construction of a 3D pdf cube for surface reconstruction. It differs from sibling methods like KDTree-based Neighbor Counting by using a continuous Gaussian kernel interpolation to define cluster boundaries rather than discrete neighbor counts, allowing for smoother decision boundaries in the context of connecting clusters across quantized marching cubes slices.

### [Octant-based Black Component Counting](20381-octant-based-black-component-counting.md)
Efficiently counts the number of black (foreground) components in the 26-neighborhood $N_{26}(P)$ of a voxel $P$ to determine if $P$ is a simple point for topology-preserving thinning. It differs from direct voxel flooding by aggregating voxels into 8 overlapping octants, using a 256-entry lookup table to reject non-simple points immediately and reducing the subsequent flooding search space from 26 voxels to 8 octants.

### Range Weight
A statistical neighborhood analysis attribute derived from intensity values that describes the neighborhood footprint in a given partial intensity range, acting as a proxy for material characteristics like homogeneity and size [S2, unofficial].
Formula:
$$w_r(\boldsymbol{\Phi}, N) = \frac{|N \cap V_{\boldsymbol{\Phi}}|}{|N|}$$
where $N$ is an arbitrary voxel neighborhood, $V_{\boldsymbol{\Phi}}$ is the set of voxels within range $\boldsymbol{\Phi}$, and $|V|$ is the cardinality of a set $V$ [S2, unofficial].
Usage: Used in forensic visualizations to highlight metal fragments and their neighborhood, and in MR bile duct examination to isolate liver tumors [S2, unofficial].

### Angle Criterion for Neighbor Filtering
Filters the neighborhood $N(c)$ to remove neighbors that would produce inaccurate isopoints due to large angles between edges, ensuring only relevant neighbors are used for interpolation [S3].
Steps:
1. Sort all points in $N(c)$ by distance to $x$ [S3].
2. Delete neighbors where the angle $\beta$ between the edge to that neighbor and the edge to any closer neighbor is less than threshold $\beta < \alpha$ [S3].
Typically $\alpha = \cos^{-1}(\frac{1}{\sqrt{3}})$, consistent with three-dimensional optimal sphere packing [S3].

### Cluster Compactness Metric
Calculates the compactness of clusters based on the Mean Squared Error (MSE) of points relative to their centroid [S4, unofficial].
Steps:
1. Initialize empty dict `compactness`, `total_weighted=0.0`, `total_points=0` [S4, unofficial].
2. Identify valid mask where labels $\ge 0$ [S4, unofficial].
3. If no valid clusters, return empty dict and `float('nan')` [S4, unofficial].
4. Iterate over unique cluster IDs in `valid_mask` [S4, unofficial].
5. Get indices `idx` for the current cluster ID [S4, unofficial].
6. Extract points `pts` from features using `idx`; skip if empty [S4, unofficial].
7. Calculate centroid as mean of `pts` along axis=0 [S4, unofficial].
8. Calculate MSE as mean of sum of squared differences between `pts` and centroid [S4, unofficial].
9. Store MSE in `compactness` dict for `int(cid)` [S4, unofficial].
10. Update `total_weighted` by adding `mse * len(pts)` [S4, unofficial].
11. Update `total_points` by adding `len(pts)` [S4, unofficial].
12. Calculate `avg_compactness` as `total_weighted / total_points` if `total_points > 0`, else `float('nan')` [S4, unofficial].
13. Return `compactness` dict and `avg_compactness` [S4, unofficial].

## Operating characteristics
**Time Complexity:** Not given in the sources. [S1, unofficial]
**Memory Complexity:** Not given in the sources. [S1, unofficial]
**Strengths and Limitations:** Not given in the sources. [S1, unofficial]
**When to Use:** Not given in the sources. [S1, unofficial]
**When Not to Use:** Not given in the sources. [S1, unofficial]

## Background
Origin: Not given in the sources. [S1, unofficial]

## Sources
[S1] wskingdom/DGR, https://github.com/wskingdom/DGR, fetched 2026-10-26 (unofficial)
[S2] Multi-Dimensional Transfer Function Design Using Sorted Histograms, https://doi.org/10.2312/vg/vg06/001-008, fetched 2026-10-26 (unofficial)
[S3] Direct Isosurface Extraction from Scattered Volume Data, https://doi.org/10.2312/vissym/eurovis06/099-106, fetched 2026-10-26
[S4] cilix-ai/gs-embedding, https://github.com/cilix-ai/gs-embedding, fetched 2026-10-27 (unofficial)
