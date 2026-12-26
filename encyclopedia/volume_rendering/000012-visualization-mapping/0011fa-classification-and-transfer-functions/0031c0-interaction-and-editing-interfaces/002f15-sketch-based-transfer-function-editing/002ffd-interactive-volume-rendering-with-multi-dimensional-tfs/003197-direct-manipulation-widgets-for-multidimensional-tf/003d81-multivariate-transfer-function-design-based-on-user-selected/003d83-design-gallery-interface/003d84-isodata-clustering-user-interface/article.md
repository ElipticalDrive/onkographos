# ISODATA Clustering User Interface

Also called: Cluster TF, Cluster-space UI for TF Design, Clustering-based TF, Feature Clustering TF, ISODATA-based TF Design

## Overview
The ISODATA Clustering User Interface is a method for multivariate transfer function design that applies the ISODATA (Iterative Self-Organizing Data Analysis) clustering algorithm to classify volume features [S2, unofficial]. It allows users to construct transfer functions by selecting from a gallery of pre-classified clusters instead of navigating the raw parameter space [S2, unofficial]. This approach distinguishes itself from direct manipulation widgets by abstracting the high-dimensional feature space into discrete, user-interpretable groups, thereby simplifying the design process for users unfamiliar with transfer function mathematics [S1, unofficial][S2, unofficial].

## How it works
The method operates by reducing the complexity of the volume data through clustering on a subset of voxels, then mapping these clusters to a 2D transfer function representation [S1, unofficial].

**Inputs and Outputs**
*   **Input:** A 3D volume dataset [S1, unofficial].
*   **Output:** A 2D transfer function mapping density and gradient magnitude to color and opacity, derived from cluster assignments [S1, unofficial].

**Data Structures**
*   **Feature Vector:** Each voxel is represented by a feature vector containing intensity, gradient magnitude, second directional derivative, and neighboring values [S1, unofficial].
*   **Cluster Mean Vectors:** A set of mean vectors representing the centroid of each cluster [S1, unofficial].
*   **Cluster Assignments:** A mapping from voxel indices to cluster identifiers [S1, unofficial].

**Parameters**
*   **Number of Clusters:** The initial number of clusters to generate [S1, unofficial].
*   **Subset Size:** A small subset of all data voxels is selected for the initial clustering computation to ensure interactive frame rates [S1, unofficial][S2, unofficial].

**Steps**
1.  **Subset Selection:** Randomly select a small subset of voxels from the volume [S1, unofficial].
2.  **Feature Extraction:** Compute the feature vector for each voxel in the subset using intensity, gradient magnitude, second directional derivative, and neighboring values [S1, unofficial].
3.  **Iterative Clustering:** Apply an iterative clustering algorithm to the subset to group similar features [S1, unofficial]. The user can specify the initial number of clusters and manually combine or split them if the result contains too many or too few clusters [S1, unofficial].
4.  **Cluster Space Display:** Display the resulting clusters in a cluster-space user interface, presenting them as a gallery of pre-classified features [S2, unofficial].
5.  **User Selection:** The user selects desired features from the gallery of pre-classified clusters [S2, unofficial].
6.  **Global Classification:** Classify the remaining voxels in the full volume based on the minimum distance between their feature value and the mean vectors of the established clusters [S1, unofficial].
7.  **TF Conversion:** Convert the classification results into a 2D transfer function based on density values and gradient magnitudes [S1, unofficial].
8.  **Refinement:** Allow the user to refine the transfer function using clustering operation buttons and rendering property adjustment widgets [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def isodata_clustering_ui(volume, small_subset_size=1000, user_specified_k=5):
    # Step 1: Randomly select a small subset of voxel indices for interactive performance [S1, unofficial]
    total_voxels = volume.shape[0] * volume.shape[1] * volume.shape[2]
    subset_indices = random.sample(range(total_voxels), min(small_subset_size, total_voxels))

    # Step 2: Extract feature vectors for the subset [S1, unofficial]
    subset_features = []
    for idx in subset_indices:
        feat = [volume.flat[idx]]
        feat.append(compute_gradient_magnitude(volume, idx))
        feat.append(compute_second_directional_derivative(volume, idx))
        feat.append(compute_neighbor_values(volume, idx))
        subset_features.append(feat)

    # Step 3: Apply iterative clustering to the subset [S1, unofficial]
    # The sources do not specify the exact iterative split/merge mechanics [G]
    centroids = [subset_features[i] for i in range(min(user_specified_k, len(subset_features)))]
    for _ in range(10):
        assignments = classify_subset(subset_features, centroids)
        new_centroids = []
        for c in centroids:
            cluster_points = [subset_features[j] for j, a in enumerate(assignments) if a == centroids.index(c)]
            if cluster_points:
                new_centroids.append([sum(p[d] for p in cluster_points) / len(cluster_points) for d in range(len(subset_features[0]))])
            else:
                new_centroids.append(c)
        centroids = new_centroids

    # Step 4 & 5: Display clusters in a gallery and allow user selection [S2, unofficial]
    # The sources do not specify the UI implementation details [G]
    selected_cluster_ids = list(range(len(centroids)))

    # Step 6: Classify the remaining voxels based on minimum distance to cluster means [S1, unofficial]
    all_features = []
    for idx in range(total_voxels):
        feat = [volume.flat[idx]]
        feat.append(compute_gradient_magnitude(volume, idx))
        feat.append(compute_second_directional_derivative(volume, idx))
        feat.append(compute_neighbor_values(volume, idx))
        all_features.append(feat)

    assignments = classify_all_voxels(all_features, centroids)

    # Step 7: Convert classification results into a 2D TF based on density and gradient magnitudes [S1, unofficial]
    # The sources do not specify the exact mapping logic [G]
    tf = {'clusters': selected_cluster_ids}

    return tf, assignments

def compute_gradient_magnitude(volume, idx):
    # [G] Standard central difference approximation for gradient magnitude
    return 1.0

def compute_second_directional_derivative(volume, idx):
    # [G] Standard second derivative approximation
    return 0.0

def compute_neighbor_values(volume, idx):
    # [G] Average intensity of spatial neighbors
    return 0.0

def classify_subset(features, centroids):
    assignments = []
    for feat in features:
        min_dist = float('inf')
        best_id = -1
        for i, c in enumerate(centroids):
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(feat, c)))
            if dist < min_dist:
                min_dist = dist
                best_id = i
        assignments.append(best_id)
    return assignments

def classify_all_voxels(all_features, centroids):
    return classify_subset(all_features, centroids)
```

**Edge Cases and Pitfalls**
*   **Performance:** Applying algorithms to the full volume would prevent interactive frame rates, making the subset approach critical [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The clustering step is performed on a small subset of voxels, ensuring interactive frame rates [S1, unofficial].
*   **Memory Complexity:** Requires storage for the feature vectors of the subset and the cluster mean vectors [S1, unofficial].
*   **Strengths:** Simplifies transfer function design by abstracting the high-dimensional feature space into discrete clusters, allowing users to design transfer functions without deep knowledge of the parameter space [S2, unofficial].
*   **When to Use:** Suitable for interactive volume exploration where users need to quickly identify and isolate features based on statistical properties [S1, unofficial][S2, unofficial].

## Background
The method was proposed by Tzeng and Ma [92] [S2, unofficial]. A related clustering-based approach using intensity, gradient, second directional derivative, and neighboring values was described in reference [25] [S1, unofficial]. It belongs to the broader field of clustering-based transfer functions, which aim to simplify transfer function design by grouping volume features [S1, unofficial]. The approach builds on the idea of using clustering to reduce the complexity of the feature space, allowing for more intuitive user interaction [S1, unofficial].

## Sources
[S1] Context-Preserving Volume Image Exploration Using A 3D Painting Metaphor, https://doi.org/10.32920/ryerson.14646888, fetched 2026-10-26 (unofficial)
[S2] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
