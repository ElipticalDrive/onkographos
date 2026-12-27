# Cloud-to-Mesh Accuracy Metrics

Also called: C2M Metrics

## Overview
Cloud-to-Mesh (C2M) Accuracy Metrics quantify the geometric fidelity of a reconstructed point cloud by measuring the Euclidean distance from each point in the cloud to the nearest facet of a ground truth mesh [S1, S2]. The method computes displacements between each point in the compared point cloud and the nearest facet in the reference mesh [S2]. It provides statistical measures of how dispersed the data is in relation to the ground truth mesh [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A reconstructed point cloud $P = \{p_1, p_2, ..., p_n\}$ containing $n$ points, and a reference ground truth mesh $M$ consisting of triangular facets [S2].
*   **Output:** Statistical measures of geometric accuracy: Mean Error ($\bar{x}$), Standard Deviation ($SD$), Mean Absolute Error ($MAE$), and Root Mean Square Error ($RMSE$) [S1, S2].

**Data Structures:**
*   **Point Cloud:** A list or array of $n$ 3D coordinates $(x, y, z)$ [G].
*   **Mesh:** A collection of triangular facets, where each facet is defined by three vertices [S2].

**Algorithm Steps:**
1.  **Distance Calculation:** For each point $p_i$ in the point cloud, compute the closest distance $x_i$ to the reference mesh $M$ [S1].
    *   Project $p_i$ onto the plane of each triangle in $M$ [G].
    *   If the orthogonal projection falls within the triangle boundaries, the distance is the orthogonal (signed) distance to the plane [S2].
    *   If the projection falls outside the triangle, the distance is the Euclidean distance to the nearest edge or vertex of the triangle [S2].
    *   $x_i = \min_{j \in \text{facets}} \text{dist}(p_i, \text{facet}_j)$ [S1, S2].
2.  **Mean Error ($\bar{x}$):** Calculate the arithmetic mean of all distances $x_i$ [S1, S2].
    $$ \bar{x} = \frac{\sum_{i=1}^{n} x_i}{n} $$
3.  **Standard Deviation ($SD$):** Calculate the sample standard deviation of the distances to measure dispersion [S1, S2].
    $$ SD = \sqrt{\frac{\sum_{i=1}^{n} (x_i - \bar{x})^2}{n - 1}} $$
4.  **Mean Absolute Error ($MAE$):** Calculate the mean of the absolute differences between the distances $x_i$ and the mean distance $\bar{x}$ [S1, S2].
    $$ MAE = \frac{\sum_{i=1}^{n} |x_i - \bar{x}|}{n} $$
5.  **Root Mean Square Error ($RMSE$):** Calculate the square root of the mean of the squared differences between the distances $x_i$ and the mean distance $\bar{x}$ [S1, S2].
    $$ RMSE = \sqrt{\frac{\sum_{i=1}^{n} (x_i - \bar{x})^2}{n}} $$

**Parameters:**
*   $n$: The number of points in the compared point cloud [S1, S2].
*   $x_i$: The closest distance between the $i$-th point in the compared point cloud and the nearest facet of the reference mesh [S1, S2].
*   $\bar{x}$: The mean value of the distances [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_c2m_metrics(points, mesh):
    """
    Computes C2M accuracy metrics for a point cloud against a mesh.
    
    Args:
        points: List of n 3D points (vectors).
        mesh: Object containing triangular facets.
        
    Returns:
        dict: Mean, SD, MAE, RMSE.
    """
    n = len(points)
    distances = []
    
    # Step 1: Compute closest distance for each point to the mesh
    for p in points:
        min_dist = float('inf')
        for facet in mesh.facets:
            d = _point_to_triangle_distance(p, facet.v0, facet.v1, facet.v2)
            if d < min_dist:
                min_dist = d
        distances.append(min_dist)
        
    # Step 2: Calculate Mean Error
    mean_dist = sum(distances) / n
    
    # Step 3: Calculate Standard Deviation
    sd = (sum((d - mean_dist)**2 for d in distances) / (n - 1)) ** 0.5
    
    # Step 4: Calculate Mean Absolute Error
    mae = sum(abs(d - mean_dist) for d in distances) / n
    
    # Step 5: Calculate Root Mean Square Error
    rmse = (sum((d - mean_dist)**2 for d in distances) / n) ** 0.5
    
    return {
        "Mean": mean_dist,
        "SD": sd,
        "MAE": mae,
        "RMSE": rmse
    }

def _point_to_triangle_distance(p, v0, v1, v2):
    """
    Computes the Euclidean distance from a point to a triangle.
    Returns the orthogonal distance if projection is inside,
    otherwise the distance to the nearest edge or vertex [G].
    """
    e1 = v1 - v0
    e2 = v2 - v0
    d = p - v0
    a = dot(e1, e1)
    b = dot(e1, e2)
    c = dot(e2, e2)
    d1 = dot(e1, d)
    d2 = dot(e2, d)
    denom = a * c - b * b
    if denom == 0:
        return norm(p - v0)
    u = (b * d2 - c * d1) / denom
    v = (a * d2 - b * d1) / denom
    if u >= 0 and v >= 0 and u + v <= 1:
        return norm(p - (v0 + u * e1 + v * e2))
    # Fallback to nearest edge/vertex logic [G]
    def dist_to_segment(a, b):
        ab = b - a
        t = max(0.0, min(1.0, dot(p - a, ab) / dot(ab, ab)))
        return norm(p - (a + t * ab))
    return min(dist_to_segment(v0, v1), dist_to_segment(v0, v2), dist_to_segment(v1, v2))
```

**Edge Cases and Pitfalls:**
*   **Projection Outside Facet:** The metric must correctly handle points whose orthogonal projection does not fall on any facet [S2]. In such cases, the distance to the nearest edge or vertex must be used, not the distance to the infinite plane [S2].
*   **Signed vs. Unsigned:** The sources mention that distances can be signed (orthogonal distance), but the formulas for Mean, SD, MAE, and RMSE are applied to the magnitude of these displacements [S1, S2].

## Subtopics

### [L1-absolute Error (Accuracy)](12111-l1-absolute-error-accuracy.md)
Quantifies geometric accuracy in implicit field space (SDF values) rather than point-to-mesh Euclidean displacements. Choose when working with implicit representations.

### [ROC Geometry Matching Evaluation](14003-roc-geometry-matching-evaluation.md)
Uses True/False Positive Rates at a distance threshold. Choose when point counts differ significantly or when a binary accuracy/completeness trade-off is needed.

### [Point-Based Geometric Metrics](18546-point-based-geometric-metrics.md)
Full-reference 3D space comparison avoiding surface reconstruction artifacts. Choose when comparing two point clouds directly without mesh conversion.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Intuitive interpretation of geometric error; provides statistical dispersion measures (SD, RMSE) relative to the ground truth mesh [S1, S2].
*   **Limitations:** Not given in the sources [G].
*   **When to use:** Evaluating the geometric accuracy of reconstructed point clouds (e.g., from NeRFs or MVS) against a high-quality ground truth mesh [S1, S2].
*   **When not to use:** Not given in the sources [G].

## Background
Cloud-to-Mesh metrics originated in the context of evaluating 3D reconstruction techniques, particularly Neural Radiance Fields (NeRFs) and Multi-View Stereo (MVS), against Terrestrial Laser Scanning (TLS) ground truth [S1, S2]. The specific statistical measures (Mean, SD, MAE, RMSE) applied to C2M distances are cited from Remondino et al. (2023) [S1]. The method addresses the need for a comparable standard to evaluate the reconstructive geometry of density-based predictions [S1].

## Sources
[S1] GEOMETRIC ACCURACY ANALYSIS BETWEEN NEURAL RADIANCE FIELDS (NERFS) AND TERRESTRIAL LASER SCANNING (TLS), https://doi.org/10.5194/isprs-archives-xlviii-1-w3-2023-153-2023, fetched 2026-10-29
[S2] Vision through Obstacles—3D Geometric Reconstruction and Evaluation of Neural Radiance Fields (NeRFs), https://doi.org/10.3390/rs16071188, fetched 2026-10-30
