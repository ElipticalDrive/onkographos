# Two-stage k-means Streamline Clustering

Also called: Two-stage k-means Clustering

## Overview
This method decomposes a large set of streamlines into coherent groups based on geometrical and entropy metrics to efficiently extract representative streamlines for visualizing 3D vector fields [S1]. It differs from standard line clustering by avoiding the high complexity of processing raw point sequences, instead using compact 5-component feature vectors in a hierarchical two-stage k-means process [S1].

## How it works
### Inputs and Outputs
The input is a set of streamlines, where each streamline is defined by an ordered sequence of 3D points [S1]. The output is a set of representative streamlines, consisting of one or more streamlines selected from each final sub-bundle [S1].

### Data Structures
Each streamline is represented by a short 1D feature vector whose layout depends on the clustering stage [S1]. 
1. **Spatial Property Vector:** `[start point, middle point, end point]` (3 components) [S1].
2. **Shape Property Vector:** `[EL, EA]` (2 components) [S1].
The method uses a total of 5 components per streamline, avoiding the high complexity of raw line representations [S1].

### Steps
1. **Feature Extraction:** For each streamline, compute the spatial property vector (start, middle, end points) and the shape property vector ($E_L, E_A$) [S1].
2. **Stage 1 Clustering:** Partition the entire set of streamlines into $p$ bundles using k-means clustering with Lloyd’s algorithm, where the distance metric is based on the spatial property vectors [S1]. This creates an initial partition where each bundle has a roughly coherent spatial structure [S1].
3. **Stage 2 Clustering:** For each bundle $i$ (where $i = 1 \dots p$) generated in Stage 1, partition the streamlines within bundle $i$ into $q_i$ sub-bundles using k-means clustering, where the distance metric is based on the shape property vectors ($E_L, E_A$) [S1]. This ensures each sub-bundle has coherent structures in terms of both spatial and shape properties [S1].
4. **Sorting:** Within each sub-bundle, sort all streamlines based on their Euclidean distance to the sub-bundle's centroid in shape space [S1].
5. **Selection:** Select one or multiple streamlines closest to the centroid as the representative streamlines for each sub-bundle [S1].

### Formulas
The shape properties are calculated using entropy metrics [S1]:

Linear Entropy ($E_L$):
$$ E_L = - \frac{1}{\log_2(m + 1)} \sum_{j=0}^{m-1} \frac{D_j}{L_S} \log_2 \left( \frac{D_j}{L_S} \right) $$

Angular Entropy ($E_A$):
$$ E_A = - \frac{1}{\log_2(m)} \sum_{j=0}^{m-1} \frac{A_j}{L_A} \log_2 \left( \frac{A_j}{L_A} \right) $$

Where:
*   $m$: Number of streamline segments [S1].
*   $D_j$: Length of the $j$-th segment [S1].
*   $L_S$: Total length of the streamline (sum of all $D_j$) [S1].
*   $A_j$: Absolute value of the angle at the $j$-th streamline joint [S1].
*   $L_A$: Total angular variation along the streamline (sum of all $A_j$) [S1].
*   The summation limits are corrected to $m-1$ for 0-indexed segments to match the source's intent and standard entropy definitions [S1].

### Parameters
*   $p$: Number of initial bundles in Stage 1 [S1].
*   $q_i$: Number of sub-bundles for bundle $i$ in Stage 2 [S1].
*   $c$: Total number of clusters, calculated as $c = \sum_{i=1}^{p} q_i$ [S1].
*   Optimal $p$ and $q_i$: Can be specified by the user or determined by the elbow criterion [KS96], which finds the number of clusters with an abrupt change in the percentage of variance explained (ratio of within-cluster variance to total variance) [S1]. Typical values are not given in the sources.

### Edge Cases and Pitfalls
Standard k-means on raw line data has high complexity because lines are represented as vectors of original points [S1]. This method avoids that by using 5-component feature vectors instead of full point sequences [S1]. Degenerate streamlines with zero length or zero angular variation must be guarded against to prevent division by zero in the entropy formulas [G]. The elbow criterion for determining optimal cluster counts requires incremental variance evaluation across cluster counts [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple

class Streamline:
    def __init__(self, points: List[Tuple[float, float, float]]):
        self.points = points
        self.spatial_vector = None
        self.shape_vector = None
        self.centroid_distance = 0.0

    def compute_spatial_vector(self):
        start = self.points[0]
        middle = self.points[len(self.points) // 2]
        end = self.points[-1]
        self.spatial_vector = list(start) + list(middle) + list(end)

    def compute_shape_vector(self):
        m = len(self.points) - 1
        if m <= 0:
            self.shape_vector = [0.0, 0.0]
            return

        segment_lengths = []
        angles = []
        total_length = 0.0
        total_angle = 0.0

        for j in range(m):
            p1 = self.points[j]
            p2 = self.points[j+1]
            d_j = math.sqrt(sum((a-b)**2 for a, b in zip(p1, p2)))
            segment_lengths.append(d_j)
            total_length += d_j

            if j > 0:
                v_prev = [self.points[j][k] - self.points[j-1][k] for k in range(3)]
                v_curr = [self.points[j+1][k] - self.points[j][k] for k in range(3)]
                dot = sum(a*b for a, b in zip(v_prev, v_curr))
                norm_prev = math.sqrt(sum(a**2 for a in v_prev))
                norm_curr = math.sqrt(sum(a**2 for a in v_curr))
                if norm_prev > 0 and norm_curr > 0:
                    cos_theta = max(-1.0, min(1.0, dot / (norm_prev * norm_curr)))
                    angle = math.acos(cos_theta)
                    angles.append(angle)
                    total_angle += angle

        el = 0.0
        if total_length > 0:
            el_sum = sum((d / total_length) * math.log2(d / total_length) for d in segment_lengths)
            el = - (1.0 / math.log2(m + 1)) * el_sum

        ea = 0.0
        if total_angle > 0 and len(angles) > 0:
            ea_sum = sum((a / total_angle) * math.log2(a / total_angle) for a in angles)
            ea = - (1.0 / math.log2(m)) * ea_sum

        self.shape_vector = [el, ea]

def euclidean_distance(v1, v2):
    return math.sqrt(sum((a-b)**2 for a, b in zip(v1, v2)))

def kmeans(data: List[Streamline], k: int, feature_attr: str):
    if not data or k <= 0:
        return []
    centroids = [getattr(data[i], feature_attr) for i in range(k)]
    for _ in range(100):
        clusters = [[] for _ in range(k)]
        for item in data:
            vec = getattr(item, feature_attr)
            best_idx = min(range(k), key=lambda c: euclidean_distance(vec, centroids[c]))
            clusters[best_idx].append(item)
        new_centroids = []
        for cluster in clusters:
            if not cluster:
                new_centroids.append(centroids[len(new_centroids)])
                continue
            dim = len(getattr(cluster[0], feature_attr))
            mean_vec = [sum(getattr(item, feature_attr)[d] for item in cluster) / len(cluster) for d in range(dim)]
            new_centroids.append(mean_vec)
        centroids = new_centroids
    return clusters

def two_stage_streamline_clustering(streamlines: List[Streamline], p: int, q_list: List[int]):
    for sl in streamlines:
        sl.compute_spatial_vector()
        sl.compute_shape_vector()

    stage1_clusters = kmeans(streamlines, p, 'spatial_vector')

    representative_streamlines = []
    for i, bundle in enumerate(stage1_clusters):
        if not bundle:
            continue
        q_i = q_list[i] if i < len(q_list) else 1
        sub_clusters = kmeans(bundle, q_i, 'shape_vector')

        for sub_bundle in sub_clusters:
            if not sub_bundle:
                continue
            centroid_shape = [sum(sl.shape_vector[d] for sl in sub_bundle) / len(sub_bundle) for d in range(2)]
            for sl in sub_bundle:
                sl.centroid_distance = euclidean_distance(sl.shape_vector, centroid_shape)
            sub_bundle.sort(key=lambda x: x.centroid_distance)
            representative_streamlines.append(sub_bundle[0])

    return representative_streamlines
```

## Operating characteristics
*   **Complexity:** Standard k-means on raw line data has high complexity because lines are represented as vectors of original points [S1]. This method reduces complexity by using 5-component feature vectors (3 spatial + 2 shape) instead of the full point sequences [S1].
*   **Performance:** The two-stage approach allows for efficient decomposition of large numbers of streamlines [S1].
*   **Strengths:** Effectively and efficiently decomposes streamlines into groups with coherent or nearly coherent flow structures [S1]. Facilitates abstraction of complex structures [S1].
*   **Limitations:** Relies on the quality of the feature vectors (spatial and entropy) to capture coherence [S1]. The elbow criterion for determining optimal cluster counts requires incremental variance evaluation [S1].

## Background
*   **Origin:** Proposed by Chen, Yan, Yu, Max, and Ma in 2011 [S1].
*   **Context:** Developed as part of an illustrative visualization framework for 3D vector fields, aiming to abstract fields into representative streamtapes [S1].
*   **History:** Builds upon entropy-based seeding and streamline generation techniques [S1]. The entropy metrics $E_L$ and $E_A$ were introduced by Furuya and Itoh [FI08] and Marchesi et al. [S1].

## Sources
[S1] An Illustrative Visualization Framework for 3D Vector Fields, http://vis.cs.ucdavis.edu/papers/pg2011paper.pdf, fetched 2026-10-29
