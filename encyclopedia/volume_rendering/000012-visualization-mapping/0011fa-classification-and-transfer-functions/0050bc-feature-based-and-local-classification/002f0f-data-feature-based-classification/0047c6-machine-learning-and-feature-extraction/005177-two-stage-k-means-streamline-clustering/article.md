# Two-stage k-means Streamline Clustering
Also called: Two-stage k-means Clustering

## Overview
Two-stage k-means Streamline Clustering is a method for abstracting 3D vector fields by decomposing a large set of streamlines into coherent bundles based on geometrical and entropy metrics [S1]. It solves the problem of high computational complexity in standard line clustering by representing each streamline as a short feature vector rather than a vector of original points [S1]. It sets itself apart from sibling methods like [K-means-based hybrid segmentation](7597-k-means-based-hybrid-segmentation.md) by specifically targeting streamline topology using a two-stage hierarchy (spatial then shape) to extract representative streamlines for illustrative rendering [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of generated streamlines from a 3D vector field [S1].
*   **Output:** A set of representative streamlines, one or more per sub-bundle, which depict the essence of the flow field [S1].

**Data Structures:**
Each streamline is represented by a feature vector to avoid the high complexity of clustering raw point vectors [S1].
1.  **Spatial Property Vector:** A vector containing the 3D coordinates of the start, middle, and end points of the streamline [S1].
2.  **Shape Property Vector:** A 2D vector containing Linear Entropy ($E_L$) and Angular Entropy ($E_A$) [S1].

**Parameters:**
*   $p$: Number of initial bundles in Stage 1 [S1].
*   $q_i$: Number of sub-bundles for bundle $i$ in Stage 2 [S1].
*   Total clusters $c = \sum_{i=1}^{p} q_i$ [S1].
*   Optimal $p$ and $q_i$ can be determined by the user or via the elbow criterion [S1].

**Formulas:**
The shape properties are defined as follows [S1]:

$$ E_L = - \frac{1}{\log_2(m + 1)} \sum_{j=0}^{m-1} \frac{D_j}{L_S} \log_2 \left( \frac{D_j}{L_S} \right) $$

$$ E_A = - \frac{1}{\log_2(m)} \sum_{j=0}^{m-1} \frac{A_j}{L_A} \log_2 \left( \frac{A_j}{L_A} \right) $$

Where:
*   $m$: Number of streamline segments [S1].
*   $D_j$: Length of the $j$-th segment [S1].
*   $L_S$: Total length of the streamline (sum of $D_j$ values) [S1].
*   $A_j$: Absolute value of the angle at the $j$-th streamline joint [S1].
*   $L_A$: Total angular variation along the streamline [S1].

**Steps:**
1.  **Stage 1 (Spatial Clustering):** Partition the entire set of streamlines into $p$ bundles using k-means clustering with Lloyd’s algorithm [S1]. The input feature vector for this stage is the spatial property vector [start point, middle point, end point] [S1]. This creates an initial partition where each bundle has a roughly coherent structure in space [S1].
2.  **Stage 2 (Shape Clustering):** For each bundle $i$ generated in Stage 1, further partition it into $q_i$ sub-bundles using k-means clustering [S1]. The input feature vector for this stage is the shape property vector [$E_L, E_A$] [S1]. This ensures each sub-bundle has coherent structures in terms of both spatial and shape properties [S1].
3.  **Sorting:** Within each sub-bundle, sort all streamlines based on their Euclidean distance to the cluster centroid [S1].
4.  **Selection:** Select one or multiple streamlines closest to the centroid as the representative streamlines for each sub-bundle [S1].
5.  **Optimization (Optional):** Determine optimal $p$ and $q_i$ using the elbow criterion [S1]. This involves incrementally increasing the number of clusters and calculating the percentage of variance explained (ratio of within-cluster variance to total variance) to find the number of clusters with an abrupt change in this ratio [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_linear_entropy(segment_lengths):
    m = len(segment_lengths)
    if m == 0:
        return 0.0
    L_S = sum(segment_lengths)
    if L_S == 0:
        return 0.0
    sum_term = 0.0
    for D_j in segment_lengths:
        ratio = D_j / L_S
        if ratio > 0:
            sum_term += ratio * math.log2(ratio)
    denominator = math.log2(m + 1)
    if denominator == 0:
        return 0.0
    return - (1.0 / denominator) * sum_term

def calculate_angular_entropy(joint_angles):
    m = len(joint_angles)
    if m == 0:
        return 0.0
    L_A = sum(joint_angles)
    if L_A == 0:
        return 0.0
    sum_term = 0.0
    for A_j in joint_angles:
        ratio = A_j / L_A
        if ratio > 0:
            sum_term += ratio * math.log2(ratio)
    denominator = math.log2(m)
    if denominator == 0:
        return 0.0
    return - (1.0 / denominator) * sum_term

def get_spatial_vector(streamline):
    points = streamline.points
    start = points[0]
    end = points[-1]
    middle = points[len(points) // 2]
    return start + middle + end

def get_shape_vector(streamline):
    points = streamline.points
    segments = [math.sqrt(sum((a-b)**2 for a,b in zip(points[i], points[i+1]))) for i in range(len(points)-1)]
    angles = []
    for i in range(1, len(points)-1):
        v1 = [a-b for a,b in zip(points[i-1], points[i])]
        v2 = [a-b for a,b in zip(points[i+1], points[i])]
        dot = sum(a*b for a,b in zip(v1, v2))
        mag1 = math.sqrt(sum(a**2 for a in v1))
        mag2 = math.sqrt(sum(a**2 for a in v2))
        if mag1 == 0 or mag2 == 0:
            angles.append(0.0)
        else:
            cos_theta = max(-1.0, min(1.0, dot / (mag1 * mag2)))
            angles.append(math.acos(cos_theta))
    return [calculate_linear_entropy(segments), calculate_angular_entropy(angles)]

def kmeans(data, k, max_iters=100):
    if k > len(data):
        k = len(data)
    centroids = data[:k]
    labels = [0] * len(data)
    for _ in range(max_iters):
        new_labels = []
        for d in data:
            min_dist = float('inf')
            best_cluster = 0
            for i, c in enumerate(centroids):
                dist = sum((a-b)**2 for a,b in zip(d, c))
                if dist < min_dist:
                    min_dist = dist
                    best_cluster = i
            new_labels.append(best_cluster)
        if new_labels == labels:
            break
        labels = new_labels
        new_centroids = []
        for i in range(k):
            cluster_points = [data[j] for j in range(len(data)) if labels[j] == i]
            if not cluster_points:
                new_centroids.append(centroids[i])
            else:
                mean = [sum(p[k] for p in cluster_points) / len(cluster_points) for k in range(len(cluster_points[0]))]
                new_centroids.append(mean)
        centroids = new_centroids
    return labels, centroids

def two_stage_kmeans_streamline_clustering(streamlines, p, q_list):
    spatial_features = [get_spatial_vector(s) for s in streamlines]
    stage1_labels, stage1_centroids = kmeans(spatial_features, p)
    bundles = [[] for _ in range(p)]
    for idx, label in enumerate(stage1_labels):
        bundles[label].append(streamlines[idx])

    representative_streamlines = []

    for i in range(p):
        bundle = bundles[i]
        if not bundle:
            continue
        q_i = q_list[i]
        shape_features = [get_shape_vector(s) for s in bundle]
        stage2_labels, stage2_centroids = kmeans(shape_features, q_i)

        sub_bundles = [[] for _ in range(q_i)]
        for idx, label in enumerate(stage2_labels):
            sub_bundles[label].append(bundle[idx])

        for j in range(q_i):
            sub_bundle = sub_bundles[j]
            if not sub_bundle:
                continue
            centroid = stage2_centroids[j]
            sorted_streamlines = sorted(sub_bundle,
                                        key=lambda s: math.sqrt(sum((a-b)**2 for a,b in zip(get_shape_vector(s), centroid))))
            representative_streamlines.append(sorted_streamlines[0])

    return representative_streamlines
```

**Pitfalls:**
*   Standard k-means on line data has high complexity because lines are represented as vectors of original points [S1]. This method avoids that by using 5-component feature vectors (3 spatial + 2 shape) [S1].
*   The elbow criterion requires careful evaluation of the variance ratio to avoid over-segmentation [S1].

## Operating characteristics
*   **Complexity:** Standard k-means on line data has high complexity because lines are represented as vectors of original points [S1]. This method reduces complexity by using 5-component feature vectors (3 spatial + 2 shape) instead [S1].
*   **Performance:** The method efficiently decomposes a large number of streamlines into different groups [S1].
*   **Strengths:** It ensures each group has a coherent or nearly coherent flow structure, facilitating abstraction of complex structures [S1]. It effectively extracts representative streamlines to depict the essence of flow fields [S1].
*   **Limitations:** It requires the generation of streamlines first (e.g., via entropy-based seeding) [S1]. The quality of clustering depends on the choice of $p$ and $q_i$ [S1].
*   **When to use:** When visualizing 3D vector fields using streamtapes or streamlines and needing to reduce the density of streamlines to show coherent flow patterns [S1].
*   **When not to use:** When the raw point data of streamlines is required for further geometric analysis beyond clustering [S1].

## Background
The method was proposed by C.-K. Chen, S. Yan, H. Yu, N. Max & K.-L. Ma in the paper "An Illustrative Visualization Framework for 3D Vector Fields" [S1]. It addresses the limitations of existing line clustering algorithms that represent lines as vectors of original points, which leads to high complexity [S1]. The method is part of an illustrative visualization framework that uses streamtapes to enhance depth perception and depict vicinity flow characteristics [S1].

## Sources
[S1] An Illustrative Visualization Framework for 3D Vector Fields, http://vis.cs.ucdavis.edu/papers/pg2011paper.pdf, fetched 2026-10-29
