# World Space Clustering

Also called: Single linkage merging

## Overview
World Space Clustering is a preprocessing step in 3D Gaussian Splatting that groups sampling pixels into clusters based on their geometric proximity in world space [S1, unofficial]. It solves the problem of redundant or noisy Gaussian primitives by clustering sampling pixels to remove foreground or background pixels that do not contribute to the primary surface representation [S1, unofficial].

## How it works
**Inputs and Outputs:** The method takes a set of 2D sampling pixels, each associated with a 3D Gaussian kernel [S1, unofficial]. For each pixel, the algorithm obtains the corresponding world-space coordinate covered by the Gaussian kernel [S1, unofficial]. The output is a set of disjoint clusters of pixel indices [G]. Gaussians with opacity below 0.005 or covering fewer than 25 pixels are pruned prior to clustering [S1, unofficial].

**Data Structures:** 
* **Point Set:** A list of 3D world-space coordinates $\mathbf{p}_k$ for each pixel $k$ covered by a Gaussian [G].
* **Clusters:** A dictionary mapping cluster IDs to sets of pixel indices [G]. Initially, each pixel forms its own cluster [G].

**Numbered Steps:**
1. **Pruning:** Remove any Gaussian primitives with opacity $\alpha < 0.005$ or those covering fewer than 25 pixels [S1, unofficial].
2. **Coordinate Extraction:** For each remaining Gaussian, compute the world-space coordinates $\mathbf{p}_k$ for all pixels $k$ covered by the 2D Gaussian kernel [S1, unofficial].
3. **Distance Calculation:** Compute $\delta_d$, the world-space distance between two adjacent pixels at the depth of the central pixel of the Gaussian kernel [S1, unofficial].
4. **Initialization:** Set the termination threshold $T = 5 \cdot \delta_d$ [S1, unofficial]. Initialize each pixel coordinate as a separate cluster [G].
5. **Iterative Merging (Single Linkage):** Find the pair of distinct clusters $(C_a, C_b)$ with the minimum distance between any two points from distinct clusters [S1, unofficial]. If $d(C_a, C_b) < 5 \cdot \delta_d$, merge $C_a$ and $C_b$ into a single cluster [S1, unofficial]. Repeat until only one cluster remains or no pair of clusters has a distance less than $5 \cdot \delta_d$ [S1, unofficial].
6. **Failure Handling:** If the process fails to produce a valid clustering, update $T \leftarrow 1.5 \cdot T$ and repeat steps 5–6 [S1, unofficial].

**Formulas:**
* Single linkage distance: $d(C_a, C_b) = \min_{\mathbf{p}_i \in C_a, \mathbf{p}_j \in C_b} \| \mathbf{p}_i - \mathbf{p}_j \|$ [S1, unofficial].
* Termination threshold: $T = 5 \cdot \delta_d$, where $\delta_d$ is the world-space distance between two adjacent pixels at the depth of the Gaussian kernel’s central pixel [S1, unofficial].

**Parameters:**
* **Initial Threshold Multiplier:** 5 (threshold is $5 \cdot \delta_d$) [S1, unofficial].
* **Failure Multiplier:** 1.5 (used if clustering fails) [S1, unofficial].
* **Opacity Pruning Threshold:** 0.005 (Gaussians with opacity below this are pruned) [S1, unofficial].
* **Pixel Coverage Threshold:** 25 pixels (Gaussians covering fewer than this are pruned) [S1, unofficial].

**Edge Cases and Pitfalls:** Precision issues may arise from inaccurate depth estimation when computing $\delta_d$ [S1, unofficial]. Degenerate input (e.g., no valid Gaussians or missing central pixel depth) requires an early exit guard [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def world_space_clustering(gaussians, camera_intrinsics, pixel_size):
    # Step 1: Pruning
    valid_gaussians = [g for g in gaussians if g.opacity >= 0.005 and g.pixel_count >= 25]

    # Step 2: Coordinate Extraction
    points = []
    central_depth = None
    for g in valid_gaussians:
        for k in g.covered_pixels:
            coord = g.world_coordinate(k)
            points.append((k, coord))
            if k == g.central_pixel_id:
                central_depth = coord.z

    if not points or central_depth is None:
        return {}

    # Step 3: Distance Calculation
    # Sources do not specify camera intrinsics; standard pinhole projection used [G].
    fx = camera_intrinsics['fx']
    delta_d = central_depth * (1.0 / fx) * pixel_size

    # Step 4: Initialization
    threshold = 5.0 * delta_d
    clusters = {p[0]: {p[0]} for p in points}
    point_map = {p[0]: p[1] for p in points}

    # Step 5: Iterative Merging (Single Linkage)
    def run_single_linkage(clusters, point_map, threshold):
        while len(clusters) > 1:
            min_dist = float('inf')
            merge_pair = None
            cluster_ids = list(clusters.keys())
            for i in range(len(cluster_ids)):
                for j in range(i + 1, len(cluster_ids)):
                    c1, c2 = cluster_ids[i], cluster_ids[j]
                    dist = min(
                        ((point_map[p1].x - point_map[p2].x)**2 + 
                         (point_map[p1].y - point_map[p2].y)**2 + 
                         (point_map[p1].z - point_map[p2].z)**2)**0.5
                        for p1 in clusters[c1]
                        for p2 in clusters[c2]
                    )
                    if dist < min_dist:
                        min_dist = dist
                        merge_pair = (c1, c2)
            if merge_pair is None or min_dist >= threshold:
                break
            c1, c2 = merge_pair
            clusters[c1].update(clusters[c2])
            del clusters[c2]
        return clusters

    clusters = run_single_linkage(clusters, point_map, threshold)

    # Step 6: Failure Handling
    # If clustering fails (e.g., insufficient merging occurs), repeat with increased threshold [S1, unofficial].
    if len(clusters) > 1:
        threshold *= 1.5
        clusters = run_single_linkage(clusters, point_map, threshold)

    return clusters
```

## Subtopics

### Coarse-Level Color-Based Segmentation
A variant that groups 3D Gaussians based on approximate view-independent colors rather than pure spatial proximity [S2]. It serves as a coarse-level decomposition of the scene, aligning with transfer-function-based classification [S2].
*   **Definition:** Groups Gaussians by color similarity in RGB space [S2].
*   **Steps:**
    1.  Approximate view-independent color $\tilde{c}$ for each Gaussian by averaging view-dependent colors $c_d$ across sampled directions $D$:
        $$ \tilde{c} \approx \frac{1}{\|D\|} \sum_{d \in D} c_d $$
    2.  Apply a clustering algorithm (e.g., k-means) to group Gaussians based on $\tilde{c}$ using Euclidean distance in RGB space [S2].
    3.  **Outlier Removal:** For each Gaussian, search for neighbors within a small-radius sphere. Remove the Gaussian if the neighbor count falls below a predefined threshold [S2].
*   **When to choose:** When a coarse-level scene decomposition aligned with transfer-function classification is needed [S2].

## Operating characteristics
*   **Time Complexity:** Depends on the number of pixels $N$ and the clustering algorithm [G]. Single linkage merging can be $O(N^2)$ or $O(N \log N)$ with efficient data structures (e.g., KD-trees) for nearest-neighbor searches [G].
*   **Memory Complexity:** $O(N)$ to store point coordinates and cluster assignments [G].
*   **Strengths:** Effective at removing noise and redundant background/foreground pixels [S1, unofficial]. Computationally lightweight compared to full optimization [G].
*   **Limitations:** Relies on accurate depth estimation for $\delta_d$ [S1, unofficial].
*   **When to use:** As a preprocessing step before projecting Gaussians into world space [S1, unofficial].
*   **When not:** When fine-grained structural separation is required for components sharing similar colors [S2].

## Background
Originating from the need to optimize 3D Gaussian Splatting representations, this method adapts single linkage merging (Sibson 1973) to the context of Gaussian primitives [S1, unofficial]. It is used in frameworks like Augmented Radiance Field to enhance Gaussian Splatting by reducing redundancy [S1, unofficial]. The color-based variant is used in VolSegGS for volumetric scene segmentation [S2].

## Sources
[S1] Augmented Radiance Field: A General Framework for Enhanced Gaussian Splatting, https://doi.org/10.48550/arXiv.2602.19916, fetched 2026-10-30 (unofficial)
[S2] VolSegGS: Segmentation and Tracking in Dynamic Volumetric Scenes via Deformable 3D Gaussians, https://doi.org/10.1109/tvcg.2025.3642516, fetched 2026-10-26
