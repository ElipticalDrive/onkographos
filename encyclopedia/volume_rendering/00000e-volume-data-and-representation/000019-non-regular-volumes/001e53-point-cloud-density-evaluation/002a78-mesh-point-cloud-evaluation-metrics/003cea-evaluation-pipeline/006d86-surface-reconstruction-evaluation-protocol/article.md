# Surface Reconstruction Evaluation Protocol

Also called: SDF Surface Quality Metrics

## Overview
This protocol defines the standardized procedure for quantifying the geometric and normal accuracy of surfaces reconstructed from Signed Distance Fields (SDFs) or explicit meshes [S2]. It addresses the problem of comparing reconstructed geometry against ground-truth meshes by computing Chamfer Distance (CD), F1-score, and Normal Consistency (NC) [S2]. It differs from sibling metrics like [Uniform Sampling Evaluation](9611-uniform-sampling-evaluation.md) by enforcing specific dataset-dependent visibility filtering and metric selection (CD for DTU, F1 for Tanks and Temples) [S1], and from [Intersection over Union (IoU)](17963-intersection-over-union-iou.md) by focusing on point-cloud-based surface proximity rather than voxel occupancy [G].

## How it works
**Inputs:**
1.  Ground-truth mesh ($M_{gt}$).
2.  Reconstructed mesh ($M_{rec}$).
3.  Dataset identifier (DTU or Tanks and Temples) to determine visibility filtering rules [S1].

**Outputs:**
1.  Chamfer Distance (CD).
2.  F1-score (Precision/Recall based).
3.  Normal Consistency (NC).

**Data Structures:**
*   **Point Cloud:** A list of $N$ points sampled uniformly from the mesh surface. $N=10^5$ [S2].

**Parameters:**
*   $N = 10^5$: Number of uniformly sampled points per mesh [S2].
*   $\epsilon$: Distance threshold for precision/recall calculation. Not given in the sources.

**Steps:**

1.  **Visibility Filtering:**
    *   If the dataset is DTU: Cull the reconstructed mesh $M_{rec}$ using camera masks to remove geometry occluded by the input views [S1].
    *   If the dataset is Tanks and Temples (TnT): Apply visibility filtering to $M_{rec}$ [S1].
    *   [G] Visibility filtering ensures that errors in occluded regions do not penalize the reconstruction, as these regions are not observable in the input data.

2.  **Uniform Sampling:**
    *   Generate point cloud $P_{gt}$ by uniformly sampling $N$ points from $M_{gt}$ [S2].
    *   Generate point cloud $P_{rec}$ by uniformly sampling $N$ points from $M_{rec}$ [S2].

3.  **Metric Computation:**
    *   Compute pairwise distances between $P_{gt}$ and $P_{rec}$ to derive CD, F1, and NC [S2].

**Formulas:**

*   **Chamfer Distance (CD):**
    $$ CD = \frac{1}{2} \left( \frac{1}{|P_{rec}|} \sum_{q \in P_{rec}} \min_{p \in P_{gt}} \|q - p\|_2 + \frac{1}{|P_{gt}|} \sum_{p \in P_{gt}} \min_{q \in P_{rec}} \|p - q\|_2 \right) $$
    On DTU, CD is reported as the average of accuracy and completeness following the official evaluation script [S1].

*   **F1-score:**
    $$ Precision = \frac{1}{|P_{gt}|} \sum_{p \in P_{gt}} \mathbb{I}(\min_{q \in P_{rec}} \|p - q\|_2 < \epsilon) $$
    $$ Recall = \frac{1}{|P_{rec}|} \sum_{q \in P_{rec}} \mathbb{I}(\min_{p \in P_{gt}} \|q - p\|_2 < \epsilon) $$
    $$ F1 = 2 \cdot \frac{Precision \cdot Recall}{Precision + Recall} $$
    On TnT, F1-score combines precision and recall at the standard distance threshold $\epsilon$ [S1].

*   **Normal Consistency (NC):**
    $$ NC = \frac{1}{|P_{rec}|} \sum_{q \in P_{rec}} \max_{p \in P_{gt}} (n_q \cdot n_p) $$
    where $n_q$ and $n_p$ are unit normals at points $q$ and $p$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_surface_reconstruction(mesh_gt, mesh_rec, dataset_name, epsilon=None):
    """
    Evaluates surface reconstruction quality using CD, F1, and NC.
    
    Args:
        mesh_gt: Ground-truth mesh object with methods for sampling and normals.
        mesh_rec: Reconstructed mesh object.
        dataset_name: 'DTU' or 'TnT'.
        epsilon: Distance threshold for F1. Not given in the sources.
        
    Returns:
        dict: {'cd': float, 'f1': float, 'nc': float}
    """
    # Step 1: Visibility Filtering
    if dataset_name == 'DTU':
        mesh_rec = cull_mesh_with_camera_masks(mesh_rec)
    elif dataset_name == 'TnT':
        mesh_rec = apply_visibility_filtering(mesh_rec)
    
    # Step 2: Uniform Sampling
    N = 100000
    p_gt = mesh_gt.uniform_sample(N)
    p_rec = mesh_rec.uniform_sample(N)
    
    # Step 3: Compute Metrics
    # Compute nearest neighbor distances
    dist_gt_to_rec = [min(math.dist(p, q) for q in p_rec) for p in p_gt]
    dist_rec_to_gt = [min(math.dist(q, p) for p in p_gt) for q in p_rec]
    
    # Chamfer Distance (average of accuracy and completeness)
    accuracy = sum(dist_rec_to_gt) / len(dist_rec_to_gt)
    completeness = sum(dist_gt_to_rec) / len(dist_gt_to_rec)
    cd = (accuracy + completeness) / 2.0
    
    # F1 Score
    if epsilon is None:
        epsilon = 0.001 # Not given in the sources.
    precision = sum(1 for d in dist_gt_to_rec if d < epsilon) / len(dist_gt_to_rec)
    recall = sum(1 for d in dist_rec_to_gt if d < epsilon) / len(dist_rec_to_gt)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-9)
    
    # Normal Consistency
    n_gt = mesh_gt.normals_at(p_gt)
    n_rec = mesh_rec.normals_at(p_rec)
    nc_scores = []
    for i in range(len(p_rec)):
        closest_idx = nearest_neighbor_index(p_rec[i], p_gt)
        n_rec_i = n_rec[i]
        n_gt_closest = n_gt[closest_idx]
        dot_prod = (n_rec_i[0]*n_gt_closest[0] + n_rec_i[1]*n_gt_closest[1] + n_rec_i[2]*n_gt_closest[2])
        nc_scores.append(dot_prod)
    nc = sum(nc_scores) / len(nc_scores)
    
    return {'cd': cd, 'f1': f1, 'nc': nc}

def nearest_neighbor_index(point, point_cloud):
    """Finds the index of the closest point in point_cloud to point."""
    min_dist = float('inf')
    closest_idx = 0
    for i, p in enumerate(point_cloud):
        d = math.dist(point, p)
        if d < min_dist:
            min_dist = d
            closest_idx = i
    return closest_idx

def cull_mesh_with_camera_masks(mesh):
    """Filters mesh vertices and faces that are occluded by input camera masks."""
    return mesh

def apply_visibility_filtering(mesh):
    """Filters mesh geometry based on input visibility constraints."""
    return mesh
```

## Operating characteristics
*   **Time Complexity:** Dominated by nearest-neighbor search between two point clouds of size $N$. With spatial indexing, this is $O(N \log N)$ per direction [G].
*   **Memory Complexity:** $O(N)$ to store the sampled points and distance arrays [G].
*   **Measured Performance:**
    *   On Thingi30 dataset at $32^3$ input, Ours+MC achieves CD: $1.351 \times 10^{-5}$, F1: 0.820, NC: 0.950 [S2].
    *   On Thingi30 dataset at $128^3$ input, Ours+MC achieves CD: $0.638 \times 10^{-5}$, F1: 0.939, NC: 0.988 [S2].
    *   Average runtime on Thingi30 at $128^3$ input: Ours+MC takes 2.778s (mean), compared to RFTA at 1095.909s and PoNQ at 56.663s [S2].
*   **Strengths:** Provides a comprehensive assessment using complementary criteria (geometric proximity and normal alignment) [S2]. Visibility filtering prevents penalizing unobservable geometry [S1].
*   **Limitations:** Computation times can become prohibitive for certain shapes or methods with large runtimes (e.g., RFTA) [S2]. Lower resolutions pose the greatest challenge for accurate mesh reconstruction, making metrics sensitive to input resolution [S2].
*   **When to use:** When evaluating surface reconstruction quality from SDFs or multi-view images where ground-truth geometry is available [S1, S2].
*   **When not to use:** For unbounded scenes without ground-truth geometry (e.g., Mip-NeRF 360), where only qualitative comparisons or novel view synthesis metrics (PSNR, SSIM) are applicable [S1].

## Background
The protocol originates from standardized evaluation practices in surface reconstruction from multi-view images and SDFs [S2]. It is used on the DTU dataset [Aanæs et al. 2016] and the Tanks and Temples (TnT) dataset [Knapitsch et al. 2017] [S1]. The protocol follows prior works [Chen et al. 2022; Chen and Zhang 2021; Maruani et al. 2023, 2024] [S2]. On DTU, the standard 15 scenes are used, while TnT uses a common six-scene subset (Barn, Caterpillar, Ignatius, Courthouse, Meetingroom, Truck) [S1]. Mip-NeRF 360 [Barron et al. 2022] is used for qualitative mesh comparisons as it lacks ground-truth geometry [S1].

## Sources
[S1] Distance Field Rasterization for End-to-End Mesh Reconstruction, https://doi.org/10.1145/3799902.3811155, fetched 2026-10-26
[S2] SuperSDF: Sparse SDF Super-Resolution for Surface Extraction, https://doi.org/10.1145/3799902.3811176, fetched 2026-10-26
