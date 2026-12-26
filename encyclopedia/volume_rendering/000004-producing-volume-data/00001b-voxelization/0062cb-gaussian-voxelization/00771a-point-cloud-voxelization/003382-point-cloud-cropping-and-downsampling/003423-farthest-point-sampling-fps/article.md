# Farthest Point Sampling (FPS)

Also called: Furthest Point Sampling (FPS), KPConv, Point Cloud Downsampling via Farthest Point Sampling

## Overview
Farthest Point Sampling (FPS) is an algorithm that selects a subset of points from a point cloud such that the selected points are maximally spread out, effectively maximizing the minimum distance between any two selected points [S2, unofficial]. It differs from [Voxel Downsampling Registration](7800-voxel-downsampling-registration.md) by avoiding grid binning, and from [Adaptive Point Cloud Downsampling based on Geometry and Texture Complexity](10729-adaptive-point-cloud-downsampling-based-on-geometry-and-text.md) by ignoring local texture complexity in favor of strict Euclidean spread [G].

## How it works
**Inputs:**
- `points`: An array of shape $(N, 3)$ containing the 3D coordinates of $N$ points in the cloud [S2, unofficial].
- `sample_count`: An integer specifying the target number of points to select [S2, unofficial].

**Outputs:**
- `indices`: An array of shape $(sample\_count)$ containing the indices of the selected points from the original `points` array [S2, unofficial].

**Data Structures:**
- `points_index`: An array of integers $[0, 1, ..., N-1]$ [S2, unofficial].
- `A`: A list or array storing the indices of the selected points [S2, unofficial].
- `B`: A list or array storing the indices of the remaining unselected points [S2, unofficial].
- `min_dis_B2A`: An array of shape $(|B|)$ storing the distance from each point in $B$ to the nearest point currently in $A$ [S2, unofficial].

**Algorithm Steps:**
1. Initialize `points_index` as integers from $0$ to $N-1$ [S2, unofficial].
2. Select one random index from `points_index` as the first element of set $A$ [S2, unofficial].
3. Initialize set $B$ as `points_index` excluding the selected index [S2, unofficial].
4. Compute the distance from each point in $B$ to the single point in $A$ (index $A[0]$) and store these distances in `min_dis_B2A` [S2, unofficial]. The squared Euclidean distance between point $p_i$ and $p_j$ is defined as $d^2(p_i, p_j) = (x_i - x_j)^2 + (y_i - y_j)^2 + (z_i - z_j)^2$ [G].
5. While the size of $A$ is less than `sample_count`:
   a. Find the index in $B$ with the maximum value in `min_dis_B2A`; this is the point in $B$ furthest from the current set $A$ [S2, unofficial].
   b. Add this point's index to $A$ and remove it from $B$ and `min_dis_B2A` [S2, unofficial].
   c. For each remaining point in $B$, compute its distance to the newly added point in $A$ (the last element of $A$) and update the stored distance in `min_dis_B2A` to be the minimum of the old distance and the new distance [S2, unofficial].
6. Return $A$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def distance_point3d_sq(p0, p1):
    """Computes squared Euclidean distance between two 3D points."""
    return (p0[0] - p1[0])**2 + (p0[1] - p1[1])**2 + (p0[2] - p1[2])**2

def furthest_point_sample(points, sample_count):
    """
    Selects sample_count points from points such that they are maximally spread out.
    Args:
        points: numpy array of shape (N, 3)
        sample_count: int, number of points to sample
    Returns:
        indices: numpy array of shape (sample_count,) containing indices of selected points
    """
    N = points.shape[0]
    if sample_count > N:
        sample_count = N
        
    points_index = np.arange(N, dtype=np.int64)
    A = np.array([np.random.choice(points_index)], dtype=np.int64)
    B = np.setdiff1d(points_index, A)
    
    min_dis_B2A = np.array([distance_point3d_sq(points[B[i]], points[A[0]]) for i in range(len(B))])
    
    while len(A) < sample_count:
        longest_points_in_B_index = np.argmax(min_dis_B2A)
        longest_points_index = B[longest_points_in_B_index]
        
        A = np.append(A, longest_points_index)
        B = np.delete(B, longest_points_in_B_index)
        min_dis_B2A = np.delete(min_dis_B2A, longest_points_in_B_index)
        
        p_new = points[longest_points_index]
        for i in range(len(B)):
            dist = distance_point3d_sq(points[B[i]], p_new)
            if dist < min_dis_B2A[i]:
                min_dis_B2A[i] = dist
                    
    return A
```

**Parameters:**
- `sample_count`: The target number of points to select [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Precision Errors:** The distance calculation must correctly account for all three dimensions. A known bug in some implementations calculates $(z_i - z_i)^2$ instead of $(z_i - z_j)^2$, effectively ignoring the Z-axis difference [S2, unofficial].
- **Boundary Conditions:** If `sample_count` is greater than the number of points $N$, the algorithm should return all points or raise an error [G].
- **Degenerate Input:** If the point cloud contains duplicate points, the distance between them is zero, which may affect the "spread" metric but the algorithm remains valid [G].

## Subtopics

### [Farthest Point Sampling Initialization](13863-farthest-point-sampling-initialization.md)
Farthest Point Sampling Initialization is a method for initializing the positions of primitives in a point cloud by iteratively selecting points that are maximally distant from previously selected ones, ensuring uniform spatial coverage. It differs from its parent, Farthest Point Sampling (FPS), by specifically targeting the initialization phase of volumetric primitives (such as Gaussians or Surfels) rather than general convolution weight placement, often coupled with specific scale initialization strategies based on nearest-neighbor distances within the sampled sequence.

## Operating characteristics
- **Time Complexity:** $O(N \cdot K)$, where $N$ is the number of points and $K$ is the `sample_count` [G]. In each iteration, the algorithm scans the remaining points to update distances [S2, unofficial].
- **Memory Complexity:** $O(N)$ to store the distance array `min_dis_B2A` [G].
- **Performance:** The algorithm is computationally intensive for large $N$ due to the repeated distance calculations [G].
- **Strengths:** Guarantees uniform spatial distribution; simple to implement [G].
- **Limitations:** Does not consider local geometric features or density variations; can be slow for very large point clouds without optimization [G].
- **When to use:** When uniform coverage is required, such as in initializing point-based neural networks or downsampling for visualization [G].
- **When not to use:** When preserving local geometric details or density variations is more important than global uniformity [G].

## Background
Farthest Point Sampling is used to extract hierarchical features requiring a downsampling process in point cloud processing [S1]. It is applied in scripts to downsample point clouds to a fixed target count, such as 4096 points, often splitting them into center and edge subsets [S2, unofficial]. The specific implementation details and the noted distance calculation bug originate from a GitHub repository [S2, unofficial].

## Sources
[S1] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S2] jsLi1/Voxelization, https://github.com/jsLi1/Voxelization, fetched 2026-10-27 (unofficial)
