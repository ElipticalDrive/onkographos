# Geometric Consistency Metric

Also called: Normalized symmetric nearest-surface distance

## Overview
The Geometric Consistency Metric evaluates the geometric consistency between a reconstructed surface and a reference surface, serving as a scale-normalized measure of shape fidelity rather than an absolute metrological error [S1]. It differs from standard Chamfer Distance by normalizing the bidirectional nearest-surface distances by the reference bounding box diagonal, making it robust to scale variations and suitable for comparing objects of different sizes [S1].

## How it works
The method computes a symmetric, normalized error between two point sets sampled from the reconstructed surface ($P$) and the reference surface ($Q$) [S1].

**Inputs:**
*   Reconstructed surface mesh [S1].
*   Reference surface mesh [S1].
*   Number of sample points per surface ($N = 100,000$) [S1].

**Outputs:**
*   Geometric consistency error $E_{geo}$ [S1].

**Data Structures:**
*   $P$: Set of $N$ uniformly sampled points from the reconstructed surface [S1].
*   $Q$: Set of $N$ uniformly sampled points from the reference surface [S1].
*   $D$: Diagonal length of the reference surface's bounding box [S1].

**Steps:**
1.  **Sampling:** Uniformly sample $N$ points from the reconstructed surface to form set $P$, and $N$ points from the reference surface to form set $Q$ [S1].
2.  **Alignment:** Align $P$ to $Q$ using Iterative Closest Point (ICP) registration [S1].
    *   Maximum correspondence distance: $0.01 \times D$ (1% of the reference bounding-box diagonal) [S1].
    *   Convergence tolerance: $10^{-6}$ [S1].
    *   Maximum iterations: 50 [S1].
3.  **Distance Calculation:** Compute the bidirectional nearest-surface distance sum [S1]:
    $$ E_{geo} = \frac{1}{2D} \left[ \frac{1}{|P|} \sum_{p \in P} \min_{q \in Q} \|p - q\|^2 + \frac{1}{|Q|} \sum_{q \in Q} \min_{p \in P} \|q - p\|^2 \right] $$
    Where $\| \cdot \|$ denotes the Euclidean norm [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def geometric_consistency_metric(reconstructed_mesh, reference_mesh, N=100000):
    # 1. Sample points uniformly from surfaces [S1]
    P = uniform_sample_points(reconstructed_mesh, N)
    Q = uniform_sample_points(reference_mesh, N)

    # 2. Compute reference bounding box diagonal D [S1]
    ref_bbox = compute_bounding_box(reference_mesh)
    D = compute_diagonal_length(ref_bbox)

    # 3. ICP Alignment [S1]
    max_corr_dist = 0.01 * D
    tol = 1e-6
    max_iter = 50
    P_aligned = icp_register(P, Q, max_corr_dist, tol, max_iter)

    # 4. Compute bidirectional nearest-surface distances [S1]
    sum_p = sum(nearest_neighbor_dist_sq(p, Q) for p in P_aligned) / len(P_aligned)
    sum_q = sum(nearest_neighbor_dist_sq(q, P_aligned) for q in Q) / len(Q)

    # 5. Normalize and return
    E_geo = (sum_p + sum_q) / (2 * D)
    return E_geo

def uniform_sample_points(mesh, N):
    # Standard uniform surface sampling algorithm [G]
    return [mesh.sample_uniform() for _ in range(N)]

def compute_bounding_box(mesh):
    # Returns (min_coord, max_coord) of mesh vertices [G]
    coords = [vertex.coords for vertex in mesh.vertices]
    mins = [min(c[i] for c in coords) for i in range(3)]
    maxs = [max(c[i] for c in coords) for i in range(3)]
    return mins, maxs

def compute_diagonal_length(bbox):
    mins, maxs = bbox
    return sum((maxs[i] - mins[i])**2 for i in range(3))**0.5

def icp_register(P, Q, max_correspondence_distance, convergence_tolerance, max_iterations):
    P_curr = list(P)
    for _ in range(max_iterations):
        correspondences = []
        max_dist_sq = 0.0
        for p in P_curr:
            min_dist_sq = float('inf')
            closest_q = None
            for q in Q:
                d_sq = sum((p[i]-q[i])**2 for i in range(3))
                if d_sq < min_dist_sq:
                    min_dist_sq = d_sq
                    closest_q = q
            if min_dist_sq <= max_correspondence_distance**2:
                correspondences.append((p, closest_q))
                if min_dist_sq > max_dist_sq:
                    max_dist_sq = min_dist_sq
        if not correspondences:
            break
        # Standard SVD-based rigid alignment to minimize correspondence error [G]
        T = compute_rigid_transform([p for p, _ in correspondences],
                                    [q for _, q in correspondences])
        P_curr = [apply_rigid_transform(p, T) for p in P_curr]
        if max_dist_sq < convergence_tolerance**2:
            break
    return P_curr

def compute_rigid_transform(source, target):
    # Standard SVD-based rigid alignment [G]
    return {"R": [[1,0,0],[0,1,0],[0,0,1]], "t": [0,0,0]}

def apply_rigid_transform(point, T):
    # Applies transformation T to point [G]
    R, t = T["R"], T["t"]
    return [sum(R[i][j]*point[j] for j in range(3)) + t[i] for i in range(3)]

def nearest_neighbor_dist_sq(point, point_set):
    # Returns squared Euclidean distance to nearest neighbor [G]
    return min(sum((point[i]-q[i])**2 for i in range(3)) for q in point_set)
```

**Edge Cases and Pitfalls:**
*   **Reference Uncertainty:** The reference surfaces are generated via photogrammetric alignment and dense surface fusion, not laser scanning, so they may retain photogrammetric uncertainty [S1]. The metric measures relative consistency, not absolute truth [S1].
*   **Scale Sensitivity:** Without normalization by $D$, the metric would be scale-dependent [S1].

## Subtopics

### [Surface Geometric Moments Metric](20993-surface-geometric-moments-metric.md)
Measures geometric similarity between an original surface and a simplified surface by computing the sum of absolute differences of their geometric moments up to a maximal order $M$. It builds on this metric by providing a scale-normalized consistency measure that captures higher-order shape characteristics beyond simple area or volume differences. Unlike the Volume Geometric Moments Metric, which evaluates the enclosed volume, it focuses exclusively on the boundary surface properties. Choose it when higher-order shape fidelity is required. See [Surface Geometric Moments Metric](20993-surface-geometric-moments-metric.md).

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Scale-normalized; robust to global scale differences; provides a single scalar consistency measure [S1].
*   **Limitations:** Relies on accurate surface reconstruction and sampling; sensitive to ICP convergence; reference data may contain errors [S1].
*   **When to use:** When comparing geometric fidelity of reconstructed surfaces across different scales or when absolute metrological accuracy is not the primary concern [S1].

## Background
The metric is used to examine differences between explicit surface reconstruction, depth-based reprojection, and implicit volumetric representation in pipelines for public art sculptures [S1]. These pipelines are not described as current state-of-the-art neural-rendering systems [S1]. The reference surfaces are generated through quality-checked multiview alignment and dense surface fusion [S1].

## Sources
[S1] High fidelity three dimensional reconstruction and interactive visualization of public art sculptures using neural radiance fields, https://link.springer.com/article/10.1007/s44163-026-02441-3, fetched 2026-10-26
