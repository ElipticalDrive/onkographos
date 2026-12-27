# DBSCAN
Also called: Density-Based Spatial Clustering of Applications with Noise

## Overview
DBSCAN is a density-based clustering algorithm that identifies arbitrary-shaped clusters in point cloud data while being robust to noise and data heterogeneity [S1, unofficial]. It solves the problem of grouping spatially dense regions without requiring a pre-specified number of clusters, distinguishing itself from centroid-based methods by its ability to detect non-convex shapes and its explicit classification of outliers as noise [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of points $P$, a search radius $\varepsilon$ (eps), and a minimum point count $minPts$ [S1, unofficial].
- Output: A labeling of each point in $P$ as belonging to a specific cluster ID or as noise [S1, unofficial].

**Data Structures:**
- $P$: The dataset of points [S1, unofficial].
- $labels$: A mutable mapping (array or dictionary) associating each point with a cluster ID (integer) or the string 'NOISE' [G].
- $S$: A list or queue of points to be expanded in the current cluster [S1, unofficial].

**Definitions:**
- **$\varepsilon$-neighborhood ($V_\varepsilon(p)$):** The set of points within distance $\varepsilon$ of point $p$ [S1, unofficial].
- **Core-point:** A point $p$ is a core-point if $|V_\varepsilon(p)| \ge minPts$ [S1, unofficial].
- **Border-point:** A point $p_a$ is a border-point if it is density-reachable from a core-point $p_b$ but $|V_\varepsilon(p_a)| < minPts$ [S1, unofficial].
- **Noise:** Points that are neither core-points nor border-points [S1, unofficial].

**Algorithm Steps:**
1. Initialize $clusterID \leftarrow 0$ [S1, unofficial].
2. Label all points in $P$ as UNCLASSIFIED [S1, unofficial].
3. Iterate through each point $p \in P$ [S1, unofficial].
4. If $p$ is UNCLASSIFIED, call $ExpandCluster(p, \varepsilon, minPts, P, clusterID)$ [S1, unofficial].
5. If $ExpandCluster$ returns true, increment $clusterID \leftarrow clusterID + 1$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dbscan(P, eps, minPts):
    labels = {p: 'UNCLASSIFIED' for p in P}
    clusterID = 0
    for p in P:
        if labels[p] == 'UNCLASSIFIED':
            if expand_cluster(p, eps, minPts, P, clusterID):
                clusterID += 1
    return labels

def expand_cluster(p, eps, minPts, P, clusterID):
    # distance is a standard metric (e.g., Euclidean) [G]
    neighbors = [q for q in P if distance(p, q) <= eps]
    if len(neighbors) < minPts:
        labels[p] = 'NOISE'
        return False
    labels[p] = clusterID
    S = [q for q in neighbors if q != p]
    while S:
        q = S.pop(0)
        if labels[q] == 'UNCLASSIFIED':
            q_neighbors = [r for r in P if distance(q, r) <= eps]
            if len(q_neighbors) >= minPts:
                for r in q_neighbors:
                    if r != q and labels[r] == 'UNCLASSIFIED':
                        S.append(r)
            labels[q] = clusterID
        elif labels[q] == 'NOISE':
            labels[q] = clusterID
    return True
```

**Parameters:**
- $\varepsilon$ (eps): The search radius for range-queries [S1, unofficial].
- $minPts$: The minimum number of points required to form a dense region (core point) [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [Density-based Clustering with Weighted Dissimilarity](17596-density-based-clustering-with-weighted-dissimilarity.md)
A clustering approach using a variation of DBSCAN to identify similar phases or states across different simulation sequences. It uses a weighted dissimilarity measure based on the sum of squared intensity differences and temporal indices. It builds on DBSCAN but modifies the distance metric and neighborhood density calculation to account for the hierarchical structure of simulation data. The distance formula for dimensions $i \ge 2$ is defined as $f(p_a, p_b) = \sqrt{\text{dist}_d(p_a, p_b)^2 - \text{dist}_{i-1}(proj_a, proj_b)^2}$, where $proj$ represents projections in lower dimensions.

### [Semantic-Aware Data Grouping (PG-SAG)](21499-semantic-aware-data-grouping-pg-sag.md)
A pipeline that partitions large-scale 3D scenes into sub-groups based on semantic segmentation of specific objects (e.g., buildings) and geographic proximity, enabling parallel optimization of those regions.

### HDBSCAN
A hierarchical density-based clustering method [S2, unofficial]. It requires the `hdbscan` package and raises an `ImportError` if unavailable [S2, unofficial]. Key parameters include `min_cluster_size` (minimum samples for a cluster), `min_samples` (optional, passed to HDBSCAN), and `eps` (mapped to `cluster_selection_epsilon`) [S2, unofficial]. The algorithm constructs a keyword dictionary from these parameters, instantiates the clusterer, fits it to features, predicts labels, and casts the output to `np.int32` [S2, unofficial].

## Operating characteristics
Time and memory complexity are not given in the sources [S1, unofficial]. Strengths include efficient computation and low sensitivity to data heterogeneity [S1, unofficial]. Limitations and specific usage conditions are not given in the sources [S1, unofficial].

## Background
DBSCAN was proposed by Ester et al. in 1996 [S1, unofficial]. It is applied in volume data exploration to support the definition of multidimensional transfer functions [S1, unofficial].

## Sources
[S1] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)
[S2] cilix-ai/gs-embedding, https://github.com/cilix-ai/gs-embedding, fetched 2026-10-27 (unofficial)
