# Least Squares Plane Fitting for Point Cloud Normals

Also called: Ground Plane Fitting, Local Surface Fitting for Normals, Normal Estimation (Hoppe et al.), Normal estimation for point clouds, Plane Fitting, Point Cloud Normal Estimation via Least Squares

## Overview
This method estimates surface normal vectors for point clouds lacking assigned normals by fitting a plane to local neighborhoods in the least-squares sense [S1, S2]. It enables geometry alignment for downstream tasks such as splatting, quality assessment, and projection-based rendering [S1, S2, S3]. It is distinguished from global fitting methods by its local neighborhood approach, which captures local surface orientation, and from robust fitting methods by its reliance on standard least-squares minimization, which is computationally efficient but sensitive to outliers [S1, S3].

## How it works
**Inputs:** A set of 3D points $P = \{\mathbf{p}_j = (x_j, y_j, z_j)\}_{j=1}^N$ representing a local neighborhood or the entire cloud [S1, S3].
**Outputs:** A unit normal vector $\mathbf{n} = (a, b, c)$ and an offset $d$ for the fitted plane [S3].

**Steps:**
1. **Neighborhood Selection:** For each point of interest, select a local neighborhood of points [S1]. The neighborhood can be defined by a fixed number of nearest neighbors (e.g., 12 points) [S1] or by a radius search (e.g., radius $3r$, where $r$ is the estimated cluster resolution) [S2].
2. **Centroid Calculation:** Compute the centroid $(\bar{x}, \bar{y}, \bar{z})$ of the neighborhood points:
   $$ \bar{x} = \frac{1}{N} \sum_{j=1}^N x_j, \quad \bar{y} = \frac{1}{N} \sum_{j=1}^N y_j, \quad \bar{z} = \frac{1}{N} \sum_{j=1}^N z_j $$
3. **Least-Squares Fitting:** Center the points by subtracting the centroid, compute the $3 \times 3$ covariance matrix of the centered points, and solve the constrained optimization problem by finding the eigenvector corresponding to the smallest eigenvalue of the covariance matrix [G]. This yields the normal vector $(a, b, c)$ that minimizes $\sum_{j=1}^N [a x_j + b y_j + c z_j + d]^2$ subject to $a^2 + b^2 + c^2 = 1$ [S3].
4. **Offset Calculation:** Compute the offset $d$ using the plane equation $ax + by + cz + d = 0$ and the centroid:
   $$ d = -(a\bar{x} + b\bar{y} + c\bar{z}) $$
   This ensures the fitted plane passes through the centroid of the neighborhood [S3].

**Parameters:**
*   **Neighborhood Size:** 12 nearest points [S1].
*   **Search Radius:** $3r$, where $r$ is the estimated cluster resolution [S2].

**Edge Cases and Pitfalls:**
*   **Outliers:** Using only subsets of data may introduce noise and outliers; using all points in the neighborhood improves robustness [S3].
*   **Degenerate Geometry:** If the neighborhood points are collinear or coplanar with insufficient variance in one direction, the covariance matrix may be singular or ill-conditioned, leading to unstable normal estimation [G].
*   **Precision:** Floating-point precision issues may arise in the eigenvalue decomposition for very small or very large point clouds [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def fit_plane_least_squares(points):
    """
    Fits a plane to a set of 3D points using least squares.
    
    Args:
        points: list of tuples (x, y, z) representing the neighborhood.
        
    Returns:
        normal: numpy array of shape (3,) representing the unit normal vector (a, b, c).
        offset: float representing the plane offset d.
    """
    N = len(points)
    if N < 3:
        raise ValueError("At least 3 points are required to fit a plane.")
    
    # Step 2: Calculate centroid
    cx = sum(p[0] for p in points) / N
    cy = sum(p[1] for p in points) / N
    cz = sum(p[2] for p in points) / N
    
    # Step 3: Compute covariance matrix of centered points [G]
    Cxx = sum((p[0] - cx)**2 for p in points)
    Cxy = sum((p[0] - cx) * (p[1] - cy) for p in points)
    Cxz = sum((p[0] - cx) * (p[2] - cz) for p in points)
    Cyy = sum((p[1] - cy)**2 for p in points)
    Cyz = sum((p[1] - cy) * (p[2] - cz) for p in points)
    Czz = sum((p[2] - cz)**2 for p in points)
    
    C = np.array([[Cxx, Cxy, Cxz],
                  [Cxy, Cyy, Cyz],
                  [Cxz, Cyz, Czz]])
    
    # Step 3: Eigenvalue decomposition to find the normal [G]
    eigvals, eigvecs = np.linalg.eigh(C)
    normal = eigvecs[:, 0]  # Eigenvector corresponding to the smallest eigenvalue
    
    # Step 4: Calculate offset
    offset = -(normal[0] * cx + normal[1] * cy + normal[2] * cz)
    
    return normal, offset

def estimate_normals(point_cloud, k=12, radius=None):
    """
    Estimates normals for all points in a point cloud using local neighborhood fitting.
    
    Args:
        point_cloud: list of tuples (x, y, z) containing all 3D coordinates.
        k: number of nearest neighbors to use for each point.
        radius: optional search radius instead of k-nearest.
        
    Returns:
        normals: list of numpy arrays representing the estimated normal vectors.
    """
    M = len(point_cloud)
    normals = []
    
    for i in range(M):
        # Step 1: Find neighbors using brute-force distance calculation [G]
        dists = []
        for j in range(M):
            if i == j:
                continue
            dx = point_cloud[i][0] - point_cloud[j][0]
            dy = point_cloud[i][1] - point_cloud[j][1]
            dz = point_cloud[i][2] - point_cloud[j][2]
            dists.append((math.sqrt(dx*dx + dy*dy + dz*dz), j))
        
        dists.sort(key=lambda x: x[0])
        
        if radius is not None:
            neighbors = [point_cloud[idx] for d, idx in dists if d <= radius]
        else:
            neighbors = [point_cloud[idx] for d, idx in dists[:k]]
        
        # Include the center point itself in the neighborhood
        neighbors.append(point_cloud[i])
        
        # Fit plane to neighbors
        normal, _ = fit_plane_least_squares(neighbors)
        normals.append(normal)
        
    return normals
```

## Subtopics

### [Normal Estimation with KdTree and OMP](12473-normal-estimation-with-kdtree-and-omp.md)
This method estimates surface normal vectors for a point cloud by performing parallel least-squares plane fitting within local neighborhoods defined by a KdTree search structure. It builds on [Least Squares Plane Fitting for Point Cloud Normals](12472-least-squares-plane-fitting-for-point-cloud-normals.md) by parallelizing the neighborhood search and covariance computation steps using OpenMP.

### Normal Consistency Score
This variant metric evaluates the smoothness of a set of normals $\{n\}$ belonging to one superpixel $A$ [S4]. It sets itself apart by quantifying directional consistency rather than fitting geometry [S4]. It calculates a score $\delta$ by counting the proportion of normals that are consistent with the mean normal direction [S4]. Choose this variant when validating normal field quality or detecting textureless regions [S4].
**Steps:**
1. Initialize: `count = 0`, `output = 0`, `nmean = (1/|{n}|) \sum n` [S4].
2. For each normal $n$ in $\{n\}$: if $(n \cdot nmean) / (|n||nmean|) > 0.9$, then `count = count + 1` [S4].
3. Return `output = count / |{n}|` [S4].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Strengths:** Not given in the sources.
*   **Limitations:** Sensitive to outliers and noise, especially when using small neighborhoods or subsets of data [S3]. Requires careful selection of neighborhood size or radius [S1, S2].
*   **When to Use:** When local surface orientation is critical, such as for splatting alignment or local quality metrics [S1, S2].
*   **When Not to Use:** When the point cloud contains significant outliers or noise, or when global plane fitting is required [S3].

## Background
The method originates from the work of Hoppe et al., who proposed best fitting planes in the least-square sense for normal estimation [S1]. It is widely implemented in libraries such as Point Cloud Library (PCL) [S1, S2]. It is used in various applications including quality assessment of voxelized point clouds [S1], stroke-based splatting for point cloud visualization [S2], and ground plane fitting for aerial imagery reconstruction [S3].

## Sources
[S1] A novel methodology for quality assessment of voxelized point clouds, https://doi.org/10.1117/12.2322741, fetched 2026-10-30
[S2] Stroke-based splatting: an efficient multi-resolution point cloud visualization technique, https://doi.org/10.1007/s00371-017-1420-7, fetched 2026-10-26
[S3] BirdNeRF: fast neural reconstruction of large-scale scenes from aerial imagery., https://doi.org/10.1038/s41598-025-21206-z, fetched 2026-10-26
[S4] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
