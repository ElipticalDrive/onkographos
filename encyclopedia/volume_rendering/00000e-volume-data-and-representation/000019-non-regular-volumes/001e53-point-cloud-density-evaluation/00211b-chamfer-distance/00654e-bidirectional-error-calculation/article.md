# Bidirectional Error Calculation


## Overview
Bidirectional Error Calculation computes a symmetric distance metric between two point clouds by aggregating directed Chamfer distances in both directions [G]. It solves the asymmetry inherent in unidirectional metrics, ensuring that errors in both the source and target sets contribute to the final score [G]. It is distinguished from its siblings by its foundational role as the symmetric aggregation mechanism for Chamfer Distance, whereas [Edge Chamfer Distance](6089-edge-chamfer-distance.md) focuses on specific geometric features, [Pairwise Chamfer Distance via Relative Transform](13046-pairwise-chamfer-distance-via-relative-transform.md) incorporates spatial transformations, and [Chamfer Distance Transform](16562-chamfer-distance-transform.md) and [Vector Distance Transform](16563-vector-distance-transform.md) utilize distance fields for efficiency or vector information [G].

## Shared principles
The core mechanism involves computing two directed Chamfer distances and combining them [G]. For two point sets $\mathbf{P}$ and $\mathbf{Q}$, the directed Chamfer distance from $\mathbf{P}$ to $\mathbf{Q}$ is defined as the mean Euclidean distance from each point in $\mathbf{P}$ to its nearest neighbor in $\mathbf{Q}$:

$$ d(\mathbf{P} \to \mathbf{Q}) = \frac{1}{|\mathbf{P}|} \sum_{\mathbf{p} \in \mathbf{P}} \min_{\mathbf{q} \in \mathbf{Q}} \|\mathbf{p} - \mathbf{q}\|_2 $$

The bidirectional error is typically the sum of the directed distances in both directions:

$$ \text{CD}(\mathbf{P}, \mathbf{Q}) = d(\mathbf{P} \to \mathbf{Q}) + d(\mathbf{Q} \to \mathbf{P}) $$

Some variants, such as those described in [Symmetric Error Calculation](#symmetric-error-calculation), may take the maximum of the two directed errors instead of the sum [S2]. The calculation assumes uniform sampling of the underlying surfaces or structures to ensure statistical validity [S1, unofficial].

## Subtopics

### [Global Chamfer Distance](9349-global-chamfer-distance.md)
Global Chamfer Distance measures the global geometric accuracy of a reconstructed mesh surface by computing the bidirectional Chamfer Distance between uniformly sampled point sets from the reconstruction and the ground truth. It is distinguished from its siblings by evaluating the entire surface geometry rather than specific features (like edges) or relative transforms, serving as a standard metric for absolute reconstruction error. See [Global Chamfer Distance](9349-global-chamfer-distance.md) for implementation details.

### Surface Alignment Metrics
Metrics for validating point cloud surface alignment against ground truth using Chamfer distance [S1, unofficial]. These metrics include Accuracy (Acc.), Completeness (Com.), and their mean (Over.), all computed with Chamfer distance [S1, unofficial].

### Symmetric Error Calculation
Computes a bidirectional error metric by treating both original and distorted contents as references and taking the maximum error [S2]. The steps are:
1. Compute error value with original content as reference and distorted content as target [S2].
2. Compute error value with distorted content as reference and original content as target [S2].
3. Return the maximum of the two computed error values [S2].

### DTU Evaluation Metric
Computes mean bidirectional distance between reconstructed and ground truth point clouds, filtered by max distance and observation mask [S3, unofficial]. The steps are:
1. Filter points within bounding box and observation mask [S3, unofficial].
2. Compute nearest neighbor distances in both directions [S3, unofficial].
3. Filter distances by `max_dist` [S3, unofficial].
4. Compute mean for each direction [S3, unofficial].
5. Average the two means [S3, unofficial].

The calculation is expressed as:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dtu_evaluation_metric(points_d: list, points_s: list, max_dist: float) -> float:
    """
    Computes the DTU evaluation metric between two point sets.
    
    Args:
        points_d: List of (x, y, z) tuples representing distorted/reconstructed points.
        points_s: List of (x, y, z) tuples representing source/ground truth points.
        max_dist: Maximum distance threshold for filtering.
        
    Returns:
        The averaged mean bidirectional distance after filtering.
    """
    # Compute nearest neighbor distances from d to s
    dist_d2s = []
    for p_d in points_d:
        min_sq = float('inf')
        for p_s in points_s:
            dx = p_d[0] - p_s[0]
            dy = p_d[1] - p_s[1]
            dz = p_d[2] - p_s[2]
            dist_sq = dx*dx + dy*dy + dz*dz
            if dist_sq < min_sq:
                min_sq = dist_sq
        dist_d2s.append(min_sq ** 0.5)
    
    # Compute nearest neighbor distances from s to d
    dist_s2d = []
    for p_s in points_s:
        min_sq = float('inf')
        for p_d in points_d:
            dx = p_d[0] - p_s[0]
            dy = p_d[1] - p_s[1]
            dz = p_d[2] - p_s[2]
            dist_sq = dx*dx + dy*dy + dz*dz
            if dist_sq < min_sq:
                min_sq = dist_sq
        dist_s2d.append(min_sq ** 0.5)
    
    # Filter by max_dist and compute means
    filtered_d2s = [d for d in dist_d2s if d < max_dist]
    filtered_s2d = [d for d in dist_s2d if d < max_dist]
    
    mean_d2s = sum(filtered_d2s) / len(filtered_d2s) if filtered_d2s else 0.0
    mean_s2d = sum(filtered_s2d) / len(filtered_s2d) if filtered_s2d else 0.0
    
    return (mean_d2s + mean_s2d) / 2
```
[S3, unofficial]

## Background
The DTU dataset evaluation protocol uses Chamfer distance for surface alignment validation [S1, unofficial]. The symmetric variant, taking the maximum of directed errors, is used in quality assessment methodologies for voxelized point clouds [S2]. The DTU evaluation metric specifically incorporates filtering based on observation masks and maximum distance thresholds to handle sparse and noisy data [S3, unofficial].

## Sources
[S1] VoxelTTO: Voxel-Aligned Feed-Forward 3D Gaussian Splatting with Test-Time Optimization, https://doi.org/10.48550/arxiv.2609.21498, fetched 2026-10-26 (unofficial)
[S2] A novel methodology for quality assessment of voxelized point clouds, https://doi.org/10.1117/12.2322741, fetched 2026-10-30
[S3] zju3dv/PGSR, https://github.com/zju3dv/PGSR, fetched 2026-10-27 (unofficial)
