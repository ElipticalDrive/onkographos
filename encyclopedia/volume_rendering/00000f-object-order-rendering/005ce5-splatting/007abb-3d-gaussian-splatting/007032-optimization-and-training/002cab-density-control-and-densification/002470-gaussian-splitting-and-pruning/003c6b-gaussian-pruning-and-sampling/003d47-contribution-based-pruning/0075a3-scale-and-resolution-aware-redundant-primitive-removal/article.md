# Scale- and Resolution-aware Redundant Primitive Removal

Also called: Redundancy-based Culling, Redundant Primitive Removal

## Overview
A method to identify and prune redundant 3D Gaussian primitives during optimization by estimating spatial redundancy based on the scale and resolution of observed details, combined with low-opacity filtering [S1]. Unlike simple aggressive low-opacity filtering, this method estimates spatial redundancy to avoid regions with exorbitantly high numbers of Gaussians that contribute little to the rendered image [S1]. It sets itself apart from siblings like [Opacity Pruning](14627-opacity-pruning.md) and [Size-based Pruning](17737-size-based-pruning.md) by explicitly modeling the relationship between camera resolution, primitive scale, and local density to determine necessity [S1].

## How it works
**Inputs:** A set of 3D Gaussian primitives $\mathcal{G} = \{G_i\}$ with mean positions $\mu_i$, scale/rotation attributes, and opacity $\alpha_i$ [S1]. Camera views with intrinsics, extrinsics, and frustum visibility [S1]. Hyperparameters $k_{nn}=30$ (k-NN neighbors), $k_{std}=1.0$ (threshold multiplier) [S1].

**Outputs:** A pruned subset of primitives $\mathcal{G}' \subset \mathcal{G}$ [S1].

**Data Structures:** A primitive list storing `mean` (vec3), `scale` (vec3), `rotation` (3×3 matrix), and `opacity` (float) [G]. A spatial index or distance computation for k-NN queries [G]. A boolean mask array $I_{i,j}$ tracking sphere-ellipsoid intersections [S1]. An integer array $R_k$ storing propagated redundancy scores [S1].

**Steps:**

1. **Compute Pixel Footprint Radius:** For each Gaussian $G_i$, find the closest camera view $V_{closest}$ in which $G_i$ is visible (inside the camera frustum) [S1]. Calculate the pixel footprint side length $p_{min}$ at the depth of $G_i$ in this view [S1]. The sphere radius $r_i$ for the redundancy test is:
   $$ r_i = p_{min} \frac{\sqrt{3}}{2} $$
   This radius corresponds to half the diagonal of a cube with face area $p_{min}^2$ [S1].

2. **Candidate Selection (k-NN):** For each $G_i$, perform a k-NN search on the set of all primitives using their mean positions $\mu$ [S1]. Retrieve the $k_{nn}$ nearest neighbors (default 30) to limit the number of expensive intersection tests [S1].

3. **Sphere-Ellipsoid Intersection Test:** For each candidate $G_j$ from step 2, test if it intersects the sphere centered at $\mu_i$ with radius $r_i$ [S1]. Represent $G_j$ as an ellipsoid with center $\mu_j$ and axes/orientation defined by its scale and rotation [S1]. Approximate the test by scaling the ellipsoid's axes by $r_i$ and performing an ellipsoid-point intersection test (dot product) between the scaled ellipsoid and the point $\mu_i$ [S1]. Let $I_{i,j}$ be a boolean flag: true if $G_j$ intersects the sphere around $G_i$, false otherwise [S1].

4. **Compute Local Redundancy:** For each $G_i$, count the number of primitives $G_j$ that pass the intersection test ($I_{i,j}$ is true) [S1]. Let this count be $C_i$, yielding the spatial redundancy value for the spherical region centered around $G_i$ [S1].

5. **Propagate Redundancy Scores:** Initialize $R_k = \infty$ for all primitives [S1]. For each $G_i$, iterate through all $G_j$ such that $I_{i,j}$ is true [S1]. Update $R_j = \min(R_j, C_i)$ [S1]. This ensures that if a Gaussian overlaps a region that is not redundantly populated, it retains a low score, reflecting its potential contribution to crucial detail [S1].

6. **Thresholding and Filtering:** Calculate the mean $\mu_R$ and standard deviation $\sigma_R$ of the redundancy scores $R$ for all primitives [S1]. Define an adaptive threshold $T$:
   $$ T = \max(\mu_R + k_{std} \cdot \sigma_R, 3) $$
   Using $k_{std} = 1$, primitives with $R_k > T$ are considered for pruning [S1]. The floor of 3 ensures primitives contributing to regions with very low density are not removed [S1]. Identify the filtered set $\mathcal{P}_{filter} = \{G_k \mid R_k > T\}$ [S1].

7. **Selective Deletion:** Do not delete all primitives in $\mathcal{P}_{filter}$ to avoid excessive culling due to score dependencies [S1]. Delete only 50% of $\mathcal{P}_{filter}$ [S1]. Select primitives to delete based on low opacity $\alpha_k$, as opacity is an objective estimator of visual contribution [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def knn_search(primitive_means, query_idx, k):
    """Returns indices of k nearest neighbors to query_idx using brute-force distance."""
    diffs = primitive_means - primitive_means[query_idx]
    dists = np.sum(diffs ** 2, axis=1)
    dists[query_idx] = np.inf  # Exclude self
    indices = np.argpartition(dists, k)[:k]
    return indices

def scale_and_resolution_aware_pruning(primitives, cameras, k_nn=30, k_std=1.0):
    """
    primitives: List of dicts with keys: 'mean' (vec3), 'scale' (vec3), 
                'rotation' (3x3 mat), 'opacity' (float)
    cameras: List of objects with methods: frustum_contains(pos), 
             world_to_pixel(pos), get_depth_at_pixel(pixel), pixel_size_at_depth(depth)
    """
    n = len(primitives)
    means = np.array([p['mean'] for p in primitives])
    opacities = np.array([p['opacity'] for p in primitives])
    scales = np.array([p['scale'] for p in primitives])
    rotations = np.array([p['rotation'] for p in primitives])

    redundancy_scores = np.full(n, np.inf)
    local_counts = np.zeros(n, dtype=int)
    intersection_mask = [[] for _ in range(n)]

    for i in range(n):
        # Step 1: Find closest view and compute p_min
        p_min = np.inf
        for cam in cameras:
            if cam.frustum_contains(means[i]):
                pixel = cam.world_to_pixel(means[i])
                depth = cam.get_depth_at_pixel(pixel)
                pixel_size = cam.pixel_size_at_depth(depth)
                if pixel_size < p_min:
                    p_min = pixel_size

        if p_min == np.inf:
            continue

        r = p_min * math.sqrt(3) / 2

        # Step 2: k-NN search
        neighbors = knn_search(means, i, k_nn)

        count = 0
        # Step 3: Intersection tests
        for j in neighbors:
            # Approximate sphere-ellipsoid intersection
            diff = means[i] - means[j]
            diff_local = rotations[j].T @ diff
            denom = scales[j] * r
            denom = np.maximum(denom, 1e-6)
            squared_dist = np.sum((diff_local / denom) ** 2)

            if squared_dist <= 1.0:
                count += 1
                intersection_mask[i].append(j)

        local_counts[i] = count

    # Step 5: Propagate scores
    for i in range(n):
        if local_counts[i] == 0:
            continue
        for j in intersection_mask[i]:
            if local_counts[i] < redundancy_scores[j]:
                redundancy_scores[j] = local_counts[i]

    # Step 6: Thresholding
    mean_score = np.mean(redundancy_scores)
    std_score = np.std(redundancy_scores)
    T = max(mean_score + k_std * std_score, 3.0)

    filtered_indices = np.where(redundancy_scores > T)[0]
    if len(filtered_indices) == 0:
        return primitives

    # Step 7: Selective deletion
    filtered_opacities = opacities[filtered_indices]
    sorted_order = np.argsort(filtered_opacities)
    num_to_delete = len(filtered_indices) // 2
    indices_to_delete = filtered_indices[sorted_order[:num_to_delete]]

    keep_mask = np.ones(n, dtype=bool)
    keep_mask[indices_to_delete] = False
    return [p for i, p in enumerate(primitives) if keep_mask[i]]
```

## Operating characteristics
*   **Time Complexity:** Naïve computation is $O(N^2)$ due to pairwise intersection tests, which is prohibitively expensive for millions of Gaussians [S1]. The use of k-NN search reduces the candidate set per primitive to $k_{nn}$ (default 30), making it approximately $O(N \cdot k_{nn})$ for the intersection phase, plus the cost of building the spatial index [S1].
*   **Memory Complexity:** Requires storing neighbor lists and redundancy scores [S1].
*   **Performance:** The method is applied periodically during training (e.g., every 1000 iterations) to reduce memory footprint while maintaining quality [S1].
*   **Strengths:** Effectively reduces memory usage by targeting regions with excessive Gaussian density that do not contribute to visual detail [S1]. It is more robust than simple opacity culling because it considers spatial context [S1].
*   **Limitations:** Computationally expensive if not optimized with k-NN and approximations [S1]. Deleting all filtered primitives can lead to excessive culling; thus, only 50% are removed, which may leave some redundancy [S1].

## Background
Originated in the paper "Reducing the Memory Footprint of 3D Gaussian Splatting" [S1]. The method addresses the issue of adaptive densification in 3D Gaussian Splatting leading to regions with exorbitantly high numbers of Gaussians [S1]. It was developed to provide a memory reduction strategy that preserves visual quality by identifying redundant primitives based on spatial redundancy and resolution awareness [S1].

## Sources
[S1] Reducing the Memory Footprint of 3D Gaussian Splatting, https://doi.org/10.1145/3651282, fetched 2026-10-26
