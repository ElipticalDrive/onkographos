# K-means-based hybrid segmentation

Also called: hybrid segmentation

## Overview
This method enhances ray casting object distinction by assigning object membership information (ID tags) to cubical vertices in the volume, generated via a hybrid segmentation algorithm that combines neural network initialization with K-means clustering [S1, unofficial]. It sets itself apart from standard K-means by using a Self-Organizing Map (SOM) to provide rational initial cluster centers, thereby avoiding local optima, and by incorporating texture features (Diagonal Busyness Factor) and Fisher discriminant analysis for refinement [S1, unofficial]. Unlike [AdaBoost Look Up Table (LUT) Classification](12547-adaboost-look-up-table-lut-classification.md) which relies on supervised boosting, this approach is unsupervised and image-processing oriented [S1, unofficial].

## How it works
**Inputs:** 3D volume data (voxels with RGB color bands or grayscale); optional pre-processing filters [S1, unofficial].
**Outputs:** A classification map assigning an ID tag (cluster label) to each voxel, which drives binary transfer functions for color and opacity [S1, unofficial].

**Data Structures:**
*   **Neural Map:** A 2D grid of nodes with dimensions `map_width` $\times$ `map_length` [S1, unofficial]. Each node $v$ holds a weight vector $w_v$ (initially 3D for RGB, later extended) [S1, unofficial].
*   **Feature Vector:** For the K-means phase, each voxel is represented by a 4D vector: $[R, G, B, DF]$, where $DF$ is the Diagonal Busyness Factor [S1, unofficial].

**Steps:**

1.  **Pre-processing (Optional):** If the input volume has low quality (noise or intensity imbalance), apply high-pass/low-pass filters and histogram equalization to improve feature resolution [S1, unofficial].
2.  **Neural Map Initialization:**
    *   Calculate total nodes: $N_{nodes} = \text{map\_width} \times \text{map\_length}$ [S1, unofficial].
    *   Find global minimum ($V_{min}$) and maximum ($V_{max}$) RGB values across the volume [S1, unofficial].
    *   Calculate interval: $I = (V_{max} - V_{min}) / (N_{nodes} - 1)$ [S1, unofficial].
    *   Initialize nodes by traversing from $V_{min}$ to $V_{max}$ using interval $I$ [S1, unofficial]. The weight vectors are normalized from $[0, 255]$ to $[-1, 1]$ [S1, unofficial].
3.  **SOM Training (Phase 1.2):**
    *   Randomly select pixels from the volume [S1, unofficial].
    *   Find the Best Matching Unit (BMU) $u$ for input vector $D(t)$ based on Euclidean distance [S1, unofficial].
    *   Adjust the BMU and its neighborhood weights using the update rule:
        $$w_v(s+1) = w_v(s) + \theta(u,v,s)\alpha(s)(D(t) - w_v(s))$$
        where:
        *   $w_v(s)$ is the weight vector of neuron $v$ at step $s$ [S1, unofficial].
        *   $\alpha(s)$ is a monotonically decreasing learning coefficient [S1, unofficial].
        *   $D(t)$ is the input vector [S1, unofficial].
        *   $\theta(u,v,s)$ is the neighborhood function based on lattice distance between BMU $u$ and neuron $v$ [S1, unofficial].
    *   **Stage 1 Parameters:** Learning rate $\alpha(s)$ reduces from 0.9 to 0.1 [S1, unofficial]. Neighborhood size reduces from half the map size to 1 [S1, unofficial].
    *   **Stage 2 (Refinement):** Learning rate stabilizes at 0.01 [S1, unofficial]. Neighborhood size remains 1 (only BMU adjusted) [S1, unofficial].
4.  **K-means Clustering (Phase 1.3):**
    *   Use the final node weights from the SOM as initial cluster centers for K-means [S1, unofficial].
    *   Limit dimensions to 3 color bands and the Diagonal Busyness Factor (DF) [S1, unofficial].
    *   Perform a few rounds of K-means to produce preliminary elementary clusters [S1, unofficial]. The DF probes texture around each voxel, calculated as:
        $$DF = \sum_{i=1}^{4} |C - x_i|$$
        where $C$ is the center voxel intensity and $x_i$ are the intensities of the four diagonal neighbors [S1, unofficial].
5.  **Statistical Optimization:**
    *   Apply Fisher discriminant ratio to convert preliminary groups into optimum segments representative of inherent color and formation characteristics [S1, unofficial].
    *   Use edge detection to exempt important boundary/pattern information from irrelevant recombination [S1, unofficial].
    *   Apply recombination and an epsilon tolerance factor for spatial tuning [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def k_means_hybrid_segmentation(volume, map_width, map_length, num_kmeans_rounds):
    # Phase 1.1: Pre-processing (Optional)
    # Apply high_pass_filter, low_pass_filter, histogram_equalization if needed
    data = volume

    # Phase 1.2: Neural Map Initialization
    num_nodes = map_width * map_length
    min_val = min(data.flatten())
    max_val = max(data.flatten())
    interval = (max_val - min_val) / (num_nodes - 1)

    # Initialize weights normalized to [-1, 1]
    weights = []
    current_val = min_val
    for i in range(num_nodes):
        norm_val = 2 * (current_val - min_val) / (max_val - min_val) - 1
        weights.append([norm_val, norm_val, norm_val])
        current_val += interval

    # SOM Training
    learning_rate_stage1 = 0.9
    learning_rate_stage2 = 0.01
    neighborhood_size = map_width / 2

    # Stage 1
    for sample in data.flatten():
        bmu_idx = find_bmu(sample, weights)
        for v in range(num_nodes):
            if lattice_distance(bmu_idx, v, map_width) <= neighborhood_size:
                weights[v] = weights[v] + learning_rate_stage1 * neighborhood_func(bmu_idx, v, map_width) * (sample - weights[v])
        learning_rate_stage1 *= 0.9
        if neighborhood_size > 1:
            neighborhood_size /= 2

    # Stage 2
    neighborhood_size = 1
    for sample in data.flatten():
        bmu_idx = find_bmu(sample, weights)
        weights[bmu_idx] = weights[bmu_idx] + learning_rate_stage2 * (sample - weights[bmu_idx])

    # Phase 1.3: K-means Clustering
    df_values = compute_diagonal_busyness(data)

    features = []
    for v in data.flatten():
        features.append([v[0], v[1], v[2], df_values[v]])

    centers = som_weights_to_kmeans_centers(weights, min_val, max_val)

    for _ in range(num_kmeans_rounds):
        labels = assign_clusters(features, centers)
        centers = update_centers(features, labels)

    # Statistical Optimization
    # Apply Fisher discriminant ratio to refine clusters
    # Apply edge detection and recombination with epsilon tolerance
    final_labels = optimize_clusters(labels, data)

    return final_labels

def find_bmu(sample, weights):
    min_dist = float('inf')
    bmu = 0
    for i, w in enumerate(weights):
        dist = sum((s - w)**2 for s, w in zip(sample, w))
        if dist < min_dist:
            min_dist = dist
            bmu = i
    return bmu

def lattice_distance(idx1, idx2, width):
    r1, c1 = divmod(idx1, width)
    r2, c2 = divmod(idx2, width)
    return abs(r1 - r2) + abs(c1 - c2)

def neighborhood_func(bmu_idx, v_idx, width):
    dist = lattice_distance(bmu_idx, v_idx, width)
    return 1.0 if dist <= 1 else 0.0

def compute_diagonal_busyness(data):
    # Sources do not give exact implementation for texture calculation [G]
    return {v: 0.0 for v in data.flatten()}

def som_weights_to_kmeans_centers(weights, min_val, max_val):
    centers = []
    for w in weights:
        denorm = [(val + 1) * (max_val - min_val) / 2 + min_val for val in w]
        centers.append(denorm)
    return centers

def assign_clusters(features, centers):
    labels = []
    for f in features:
        min_dist = float('inf')
        label = 0
        for i, c in enumerate(centers):
            dist = sum((fi - ci)**2 for fi, ci in zip(f, c))
            if dist < min_dist:
                min_dist = dist
                label = i
        labels.append(label)
    return labels

def update_centers(features, labels):
    num_centers = len(set(labels))
    centers = [[0.0, 0.0, 0.0, 0.0] for _ in range(num_centers)]
    counts = [0] * num_centers
    for f, l in zip(features, labels):
        centers[l] = [c + f for c, f in zip(centers[l], f)]
        counts[l] += 1
    for i in range(num_centers):
        if counts[i] > 0:
            centers[i] = [c / counts[i] for c in centers[i]]
    return centers

def optimize_clusters(labels, data):
    # Sources do not give exact implementation for Fisher/edge detection/recombination steps [G]
    return labels
```

## Subtopics

### K-means segmentation
An iterative clustering method used to partition voxels into subsets of neighboring values by minimizing within-cluster variance, primarily to remove background and noise from a tomogram [S2]. It is a post-processing procedure using point-based segmentation to separate the object of interest from background and noise [S2]. It is used in THz tomography post-processing [S2]. A pitfall is that if the sample features a larger variety of material attenuations, a small number of subsets may fail to capture all material types; setting a large number of subsets is recommended in such cases [S2].

## Operating characteristics
*   **Time Complexity:** The method involves SOM training (iterative over samples) and K-means (iterative over voxels). The complexity is dominated by the number of SOM nodes, training samples, and K-means iterations [S1, unofficial].
*   **Memory Complexity:** Requires storage for the neural map weights ($O(N_{nodes} \times D)$) and the volume data [S1, unofficial].
*   **Strengths:** Avoids local optima common in random K-means initialization by using SOM [S1, unofficial]. Incorporates texture (DF) for better boundary distinction [S1, unofficial].
*   **Limitations:** Requires careful tuning of map size and learning rates [S1, unofficial].
*   **When to use:** When object distinction in ray casting is poor due to similar intensities but different textures or spatial distributions, and when unsupervised initialization is preferred over random seeding [S1, unofficial].

## Background
The method was proposed by Azimzadeh & Pourgholi in 2020 to enhance ray casting object distinction by assigning object membership information (ID tags) to cubical vertices [S1, unofficial]. It builds on the principles of Self-Organizing Maps (SOM) for initialization and K-means for clustering. The K-means component cites Hartigan & Wong (1979) and MacQueen (1967) [S2].

## Sources
[S1] Segmentation Assisted Object Distinction for Direct Volume Rendering, https://doi.org/10.22044/jadm.2019.7207.1854, fetched 2026-10-29 (unofficial)
[S2] Skeletonization and 3D rendering with real time terahertz tomography, https://doi.org/10.1364/OPTCON.486227, fetched 2026-10-26
