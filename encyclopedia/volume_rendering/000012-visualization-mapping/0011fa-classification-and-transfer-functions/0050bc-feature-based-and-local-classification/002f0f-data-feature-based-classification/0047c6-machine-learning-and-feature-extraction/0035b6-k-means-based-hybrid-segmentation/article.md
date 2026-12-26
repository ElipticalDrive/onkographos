# K-means-based hybrid segmentation

Also called: hybrid segmentation algorithm

## Overview
An image processing-based approach to enhance ray casting object distinction by assigning object membership information (ID tags) to cubical vertices in the volume, generated via a hybrid segmentation algorithm [S1, unofficial]. It sets itself apart from standard K-means by using a self-organized neural network to initialize cluster centers, thereby avoiding local optima, and employing Fisher discriminant analysis for statistical optimization of the resulting segments [S1, unofficial].

## How it works
**Inputs:** Volume data (represented as RGB color bands or intensity values); map dimensions for the neural network [S1, unofficial].
**Outputs:** Segmented volume with ID tags assigned to vertices; preliminary clusters refined into optimum segments [S1, unofficial].

**Data Structures:**
*   **Neural Map:** A 2D grid of nodes with dimensions `map_width` x `map_length` [S1, unofficial]. Each node holds a weight vector $w_v$ [S1, unofficial].
*   **Input Vector $D(t)$:** A 4-dimensional vector consisting of three color bands (R, G, B) and a Diagonal Busyness Factor (DF) [S1, unofficial].
*   **Cluster Centers:** Weight vectors from the trained neural map, used as seeds for K-means [S1, unofficial].

**Parameters:**
*   `map_width`, `map_length`: Dimensions of the self-organized map [S1, unofficial].
*   `learning_rate_stage1_start`: 0.9 [S1, unofficial].
*   `learning_rate_stage1_end`: 0.1 [S1, unofficial].
*   `learning_rate_stage2`: 0.01 [S1, unofficial].
*   `neighborhood_size_start`: Half of the map size (e.g., `max(map_width, map_length) / 2`) [S1, unofficial].
*   `neighborhood_size_end`: 1 [S1, unofficial].
*   `dimensions`: Limited to 3 color bands and 1 DF (total 4 dimensions) during K-means clustering [S1, unofficial].

**Steps:**

1.  **Optional Pre-processing:** If the input volume exhibits low quality (noise or intensity imbalance), apply high pass/low pass filters and histogram equalization to improve feature resolution [S1, unofficial].
2.  **Neural Map Initialization:**
    *   Calculate total nodes: $N = \text{map\_width} \times \text{map\_length}$ [S1, unofficial].
    *   Find the minimum ($V_{min}$) and maximum ($V_{max}$) values across all RGB channels in the input data [S1, unofficial].
    *   Calculate the interval: $I = (V_{max} - V_{min}) / (N - 1)$ [S1, unofficial].
    *   Initialize the first node weight to $V_{min}$ [S1, unofficial].
    *   Traverse the map nodes, setting each subsequent node's weight to $w_{prev} + I$, initializing nodes by traversing from the minimum to maximum RGB values in the input data using the calculated interval [S1, unofficial].
3.  **Training Stage 1 (Coarse Adjustment):**
    *   Randomly select pixels from the input volume [S1, unofficial].
    *   Find the Best Matching Unit (BMU) $u$ for the input vector $D(t)$ based on Euclidean distance to weight vectors $w_v$ [S1, unofficial].
    *   Adjust the BMU and its neighborhood using the update rule:
        $$w_v(s+1) = w_v(s) + \theta(u,v,s) \theta(s) (D(t) - w_v(s))$$
        Where:
        *   $w_v(s)$ is the weight vector of neuron $v$ at step $s$ [S1, unofficial].
        *   $\theta(s)$ is the monotonically decreasing learning coefficient, starting at 0.9 and reducing to 0.1 [S1, unofficial].
        *   $\theta(u,v,s)$ is the neighborhood function based on the lattice distance between the BMU $u$ and neuron $v$ [S1, unofficial].
        *   $D(t)$ is the input vector [S1, unofficial].
    *   The neighborhood size starts at half the map size and reduces to 1 [S1, unofficial].
    *   Feature vectors are normalized from $[0, 255]$ to $[-1, 1]$ for calculation [S1, unofficial].
4.  **Training Stage 2 (Refinement):**
    *   Stabilize feature vectors [S1, unofficial].
    *   Use a fixed learning rate of 0.01 [S1, unofficial].
    *   Set neighborhood size to 1 (only the BMU is adjusted) [S1, unofficial].
5.  **K-means Clustering (Phase 1.3):**
    *   Use the final weight vectors from the neural map as initial cluster centers (seeds) for K-means. This prevents random initialization and local optima [S1, unofficial].
    *   Limit the feature dimensions to the three color bands and the Diagonal Busyness Factor (DF) [S1, unofficial].
    *   The DF is calculated to probe texture around each pixel:
        $$DF = \sum_{i=1}^{4} |C - x_i|$$
        Where $C$ is the center pixel value and $x_i$ are the four diagonal neighbors (top-left, top-right, bottom-left, bottom-right) [S1, unofficial].
    *   Perform a few rounds of K-means to produce preliminary elementary clusters. A cluster is considered homogeneous if its center has the minimum mean squared error to its assigned points compared to other centers [S1, unofficial].
6.  **Statistical Optimization:**
    *   Apply Fisher discriminant ratio to convert preliminary groups into optimum segments representative of inherent color and formation characteristics [S1, unofficial].
7.  **Edge Detection and Recombination:**
    *   Use edge detection to exempt important boundary/pattern information from irrelevant recombination [S1, unofficial].
    *   Apply recombination and an epsilon tolerance factor for spatial tuning to finalize the segmentation [S1, unofficial].
8.  **Assignment:**
    *   Assign object membership information (ID tags) to cubical vertices in the volume based on the final segments [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def kmeans_hybrid_segmentation(volume, map_width, map_length, num_training_epochs=10, num_refinement_epochs=5):
    # Phase 1.1: Optional Pre-processing
    # If volume has noise/imbalance:
    # volume = apply_histogram_equalization(volume)
    # volume = apply_filters(volume, type='high_pass')

    # Phase 1.2: Neural Map Initialization
    num_nodes = map_width * map_length
    min_val = min(volume.flatten())
    max_val = max(volume.flatten())
    interval = (max_val - min_val) / (num_nodes - 1)

    # Initialize weights linearly from min to max as per source pseudo-code
    weights = [min_val + i * interval for i in range(num_nodes)]

    # Phase 1.2: Training Stage 1
    learning_rate = 0.9
    neighborhood_size = max(map_width, map_length) / 2

    for epoch in range(num_training_epochs):
        # Randomly select pixels
        samples = [volume.flatten()[i] for i in random.sample(range(len(volume.flatten())), num_nodes)]

        for sample in samples:
            # Normalize sample to [-1, 1]
            sample_norm = 2.0 * (sample - min_val) / (max_val - min_val) - 1.0

            # Find BMU
            bmu_idx = min(range(num_nodes), key=lambda v: (sample_norm - weights[v])**2)

            # Adjust weights
            for v_idx in range(num_nodes):
                # Calculate lattice distance for neighborhood function theta(u,v,s)
                u_row, u_col = divmod(bmu_idx, map_width)
                v_row, v_col = divmod(v_idx, map_width)
                lattice_dist = abs(u_row - v_row) + abs(u_col - v_col)

                # Neighborhood function theta(u,v,s) is 1 if within neighborhood_size, else 0
                theta_uv = 1.0 if lattice_dist <= neighborhood_size else 0.0

                # Update weight: w_v(s+1) = w_v(s) + theta(u,v,s) * theta(s) * (D(t) - w_v(s))
                weights[v_idx] = weights[v_idx] + theta_uv * learning_rate * (sample_norm - weights[v_idx])

        # Decay parameters linearly
        learning_rate = max(0.1, 0.9 - epoch * (0.8 / num_training_epochs))
        neighborhood_size = max(1, max(map_width, map_length)/2 - epoch * (max(map_width, map_length)/2 - 1) / num_training_epochs)

    # Phase 1.2: Training Stage 2 (Refinement)
    learning_rate = 0.01
    neighborhood_size = 1

    for epoch in range(num_refinement_epochs):
        samples = [volume.flatten()[i] for i in random.sample(range(len(volume.flatten())), num_nodes)]
        for sample in samples:
            sample_norm = 2.0 * (sample - min_val) / (max_val - min_val) - 1.0
            bmu_idx = min(range(num_nodes), key=lambda v: (sample_norm - weights[v])**2)

            # Only adjust BMU
            weights[bmu_idx] = weights[bmu_idx] + learning_rate * (sample_norm - weights[bmu_idx])

    # Phase 1.3: K-means Clustering
    # Prepare 4D features: R, G, B, DF
    features = []
    for voxel in volume:
        r, g, b = voxel
        # Calculate DF for texture: DF = sum(|C - x_i|) for 4 diagonal neighbors
        # Assuming 2D slice context for DF calculation as per source description.
        df = calculate_diagonal_busyness(voxel, volume)
        features.append([r, g, b, df])

    # Use neural map weights as seeds for K-means.
    # Note: Source weights are 1D scalars, but K-means expects 4D vectors.
    # Implementation detail: Replicate 1D weight to 4D vector [G].
    initial_centers = [[w, w, w, w] for w in weights]

    clusters = kmeans(features, k=num_nodes, initial_centers=initial_centers, rounds=3)

    # Statistical Optimization: Fisher discriminant ratio to convert preliminary groups into optimum segments [S1, unofficial].
    # The sources do not give the exact algorithm for this step.
    optimized_segments = clusters

    # Edge Detection and Recombination: Use edge detection to exempt important boundary/pattern information from irrelevant recombination, apply recombination and epsilon tolerance factor for spatial tuning [S1, unofficial].
    # The sources do not give the exact algorithm for this step.
    final_segments = optimized_segments

    # Assign object membership information (ID tags) to cubical vertices in the volume [S1, unofficial].
    # The sources do not give the exact algorithm for assigning ID tags.
    volume_tags = final_segments

    return volume_tags

def calculate_diagonal_busyness(center_val, volume):
    # Assuming center is at (x,y,z)
    # Get 4 diagonal neighbors in 2D projection or 3D context?
    # Source says "top left, top right, bottom left, bottom right" implying 2D slice or projection.
    # We assume a 2D slice context for DF calculation as per source description.
    x, y, z = center_val.coords
    neighbors = [
        volume.get(x-1, y-1, z),
        volume.get(x+1, y-1, z),
        volume.get(x-1, y+1, z),
        volume.get(x+1, y+1, z)
    ]
    return sum(abs(center_val.val - n.val) for n in neighbors if n is not None)

def kmeans(data, k, initial_centers, rounds):
    centers = [list(c) for c in initial_centers]
    for _ in range(rounds):
        assignments = []
        for d in data:
            best_c = min(range(k), key=lambda c: sum((d[dim] - centers[c][dim])**2 for dim in range(len(d))))
            assignments.append(best_c)
        new_centers = []
        for i in range(k):
            cluster_points = [data[j] for j in range(len(data)) if assignments[j] == i]
            if cluster_points:
                new_centers.append([sum(p[dim] for p in cluster_points) / len(cluster_points) for dim in range(len(data[0]))])
            else:
                new_centers.append(centers[i])
        centers = new_centers
    return assignments
```

## Subtopics

### K-means segmentation
An iterative clustering method used to partition voxels into subsets of neighboring values by minimizing within-cluster variance, primarily to remove background and noise from a tomogram [S2]. It is a post-processing procedure using point-based segmentation to separate the object of interest from background and noise [S2]. It is used in THz tomography post-processing [S2]. A pitfall is that if the sample features a larger variety of material attenuations, a small number of subsets may fail to capture all material types; setting a large number of subsets is recommended in such cases [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Avoids local optima common in random K-means initialization by using self-organized maps; incorporates texture information (DF) for better segmentation of surfaces; computationally efficient compared to deep learning methods [S1, unofficial][S2].
*   **Limitations:** Requires careful tuning of map size and learning rates; sensitive to pre-processing quality; the 4D feature space (RGB+DF) may not capture all volumetric complexities [S1, unofficial].
*   **When to use:** When object distinction in ray casting is poor due to similar color/intensity values and noise; when texture information is relevant to object boundaries [S1, unofficial].
*   **When not to use:** When the volume has very high-dimensional features not reducible to RGB+DF; when real-time performance is critical and pre-computation is not feasible [S1, unofficial].

## Background
Originated in the work of Azimzadeh & Pourgholi (2020), published in the *Journal of AI and Data Mining* [S1, unofficial]. The method was proposed to enhance ray casting technique object distinction by modifying the ray casting architecture to accommodate object membership information [S1, unofficial]. The method combines a self-organized neural network (SOM) for cluster center initialization with K-means clustering [S1, unofficial]. The K-means component references standard iterative clustering methods [S2].

## Sources
[S1] Segmentation Assisted Object Distinction for Direct Volume Rendering, https://doi.org/10.22044/jadm.2019.7207.1854, fetched 2026-10-29 (unofficial)
[S2] Skeletonization and 3D rendering with real time terahertz tomography, https://doi.org/10.1364/OPTCON.486227, fetched 2026-10-26
